"""检索管理器

协调稠密检索、稀疏检索和 Rerank,提供统一的检索接口
"""

import asyncio
import math
import re
import time
import weakref
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

from astrbot import logger
from astrbot.core.db.vec_db.base import Result
from astrbot.core.knowledge_base.kb_db_sqlite import KBSQLiteDatabase
from astrbot.core.knowledge_base.retrieval.rank_fusion import FusedResult, RankFusion
from astrbot.core.knowledge_base.retrieval.sparse_retriever import (
    SparseResult,
    SparseRetriever,
)
from astrbot.core.provider.provider import RerankProvider

from ..kb_helper import KBHelper

if TYPE_CHECKING:
    from astrbot.core.db.vec_db.faiss_impl import FaissVecDB

RERANK_AUTH_BILLING_STATUS_CODES = frozenset({401, 402, 403})
DEFAULT_RERANK_AUTH_COOLDOWN_SECONDS = 300.0
DEFAULT_RERANK_AUTH_MAX_COOLDOWN_SECONDS = 1800.0

_HTTP_STATUS_TEXT_RE = re.compile(
    r"\b(?:HTTP\s*|status[_\s]*code[:=\s]*)(401|402|403)\b",
    re.IGNORECASE,
)


@dataclass
class RetrievalAttempt:
    """A single search's optional monotonic deadline and partial-result reasons."""

    deadline: float | None = None
    min_score: float = 0.0
    failures: dict[str, str] = field(default_factory=dict)

    def failed(self, stage: str, reason: str) -> None:
        """Report a degraded search without logging queries or response bodies.

        Args:
            stage: Affected search stage.
            reason: A short machine-readable outcome.
        """
        self.failures[stage] = reason
        logger.warning(
            "Knowledge retrieval incomplete (stage=%s reason=%s)", stage, reason
        )


@dataclass
class _RerankCooldownState:
    open_until: float
    cooldown_seconds: float
    status_code: int
    provider_ref: weakref.ReferenceType[object] | None
    provider_ref_id: int

    def matches_provider(self, provider: object) -> bool:
        """Check whether this cooldown state belongs to the given provider instance.

        Args:
            provider: Rerank provider instance to compare against.

        Returns:
            True if the cooldown state tracks the same provider instance.
        """
        if self.provider_ref is not None:
            return self.provider_ref() is provider
        return self.provider_ref_id == id(provider)


def _extract_http_status(exc: BaseException) -> int | None:
    """Extract an HTTP status code from an exception or its cause/context chain.

    Args:
        exc: Exception raised by a rerank provider call.

    Returns:
        The extracted HTTP status code (100-599), or None if unavailable.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        for attr in ("status", "status_code"):
            raw = getattr(current, attr, None)
            if isinstance(raw, int) and not isinstance(raw, bool) and 100 <= raw <= 599:
                return raw
        response = getattr(current, "response", None)
        if response is not None:
            for attr in ("status_code", "status"):
                raw = getattr(response, attr, None)
                if (
                    isinstance(raw, int)
                    and not isinstance(raw, bool)
                    and 100 <= raw <= 599
                ):
                    return raw
        match = _HTTP_STATUS_TEXT_RE.search(str(current))
        if match:
            return int(match.group(1))
        current = current.__cause__ or current.__context__
    return None


def _resolve_rerank_provider_id(
    rerank_provider: RerankProvider, explicit_id: str | None = None
) -> str:
    """Resolve a stable identifier for a rerank provider instance.

    Args:
        rerank_provider: Rerank provider instance.
        explicit_id: Optional configured provider ID from the knowledge base.

    Returns:
        A string identifier used as the cooldown key.
    """
    if explicit_id:
        return str(explicit_id)
    meta_fn = getattr(rerank_provider, "meta", None)
    if callable(meta_fn):
        try:
            meta = meta_fn()
            meta_id = getattr(meta, "id", None)
            if meta_id:
                return str(meta_id)
        except Exception:
            pass
    provider_config = getattr(rerank_provider, "provider_config", None)
    if isinstance(provider_config, dict) and provider_config.get("id"):
        return str(provider_config["id"])
    return f"{type(rerank_provider).__name__}@{id(rerank_provider)}"


@dataclass
class RetrievalResult:
    """检索结果"""

    chunk_id: str
    doc_id: str
    doc_name: str
    kb_id: str
    kb_name: str
    content: str
    score: float
    metadata: dict


class RetrievalManager:
    """检索管理器

    职责:
    - 协调稠密检索、稀疏检索和 Rerank
    - 结果融合和排序
    """

    def __init__(
        self,
        sparse_retriever: SparseRetriever,
        rank_fusion: RankFusion,
        kb_db: KBSQLiteDatabase,
        *,
        rerank_auth_cooldown_seconds: float = DEFAULT_RERANK_AUTH_COOLDOWN_SECONDS,
        rerank_auth_max_cooldown_seconds: float = DEFAULT_RERANK_AUTH_MAX_COOLDOWN_SECONDS,
    ) -> None:
        """初始化检索管理器

        Args:
            vec_db_factory: 向量数据库工厂
            sparse_retriever: 稀疏检索器
            rank_fusion: 结果融合器
            kb_db: 知识库数据库实例
            rerank_auth_cooldown_seconds: Initial cooldown in seconds when rerank returns HTTP 401/402/403.
            rerank_auth_max_cooldown_seconds: Maximum cooldown in seconds for consecutive auth/billing failures.

        """
        self.sparse_retriever = sparse_retriever
        self.rank_fusion = rank_fusion
        self.kb_db = kb_db
        self._rerank_auth_cooldown_seconds = max(
            1.0, float(rerank_auth_cooldown_seconds)
        )
        self._rerank_auth_max_cooldown_seconds = max(
            self._rerank_auth_cooldown_seconds,
            float(rerank_auth_max_cooldown_seconds),
        )
        self._rerank_cooldowns: dict[str, _RerankCooldownState] = {}

    def _is_rerank_in_cooldown(
        self, provider_id: str, rerank_provider: RerankProvider, now: float
    ) -> float:
        """Return remaining cooldown seconds (>0) if the provider circuit is open.

        Args:
            provider_id: Resolved rerank provider identifier.
            rerank_provider: Active rerank provider instance.
            now: Current monotonic timestamp in seconds.

        Returns:
            Remaining cooldown seconds, or 0.0 if the provider is not in cooldown.
        """
        state = self._rerank_cooldowns.get(provider_id)
        if state is None:
            return 0.0
        # If the provider instance was reloaded (e.g., API key updated in WebUI),
        # reset the circuit immediately so fixed credentials take effect right away.
        if not state.matches_provider(rerank_provider):
            self._rerank_cooldowns.pop(provider_id, None)
            return 0.0
        remaining = state.open_until - now
        if remaining > 0:
            return remaining
        return 0.0

    def _record_rerank_auth_failure(
        self,
        provider_id: str,
        rerank_provider: RerankProvider,
        status_code: int,
        now: float,
    ) -> float:
        """Open or extend the recoverable cooldown circuit for auth/billing HTTP errors.

        Args:
            provider_id: Resolved rerank provider identifier.
            rerank_provider: Failing rerank provider instance.
            status_code: HTTP 401, 402, or 403 status code returned by the provider.
            now: Current monotonic timestamp in seconds.

        Returns:
            The applied cooldown duration in seconds.
        """
        prev = self._rerank_cooldowns.get(provider_id)
        if prev is not None and prev.matches_provider(rerank_provider):
            cooldown = min(
                self._rerank_auth_max_cooldown_seconds,
                prev.cooldown_seconds * 2.0,
            )
        else:
            cooldown = self._rerank_auth_cooldown_seconds
        try:
            provider_ref: weakref.ReferenceType[object] | None = weakref.ref(
                rerank_provider
            )
        except TypeError:
            provider_ref = None
        self._rerank_cooldowns[provider_id] = _RerankCooldownState(
            open_until=now + cooldown,
            cooldown_seconds=cooldown,
            status_code=status_code,
            provider_ref=provider_ref,
            provider_ref_id=id(rerank_provider),
        )
        return cooldown

    def _record_rerank_success(self, provider_id: str) -> None:
        """Clear cooldown state when a rerank provider succeeds again.

        Args:
            provider_id: Resolved rerank provider identifier.
        """
        if self._rerank_cooldowns.pop(provider_id, None) is not None:
            logger.info("Rerank provider recovered after cooldown probe.")

    async def _candidates(
        self,
        query: str,
        kb_ids: list[str],
        kb_options: dict,
        attempt: RetrievalAttempt,
    ) -> tuple[list[Result], list[SparseResult]]:
        """Retrieve both signals together and drain all children before returning."""
        dense: list[Result] = []
        sparse: list[SparseResult] = []

        async def keywords() -> None:
            try:
                sparse.extend(
                    await self.sparse_retriever.retrieve(
                        query=query, kb_ids=kb_ids, kb_options=kb_options
                    )
                )
            except Exception as exc:
                attempt.failed("keyword", type(exc).__name__)

        loop = asyncio.get_running_loop()
        started = loop.time()
        async with asyncio.TaskGroup() as group:
            tasks = {
                group.create_task(
                    self._dense_retrieve(query, kb_ids, kb_options, dense, attempt)
                ): "semantic",
                group.create_task(keywords()): "keyword",
            }
            if attempt.deadline is not None:
                # Never abandon the only chance of finding an eligible result.
                # Keyword ranks have no calibrated semantic relevance score.
                _, pending = await asyncio.wait(
                    tasks, timeout=max(0.0, attempt.deadline - loop.time())
                )
                while pending and not (
                    (attempt.min_score == 0 and any(r.score > 0 for r in sparse))
                    or any(
                        r.similarity > 0 and r.similarity >= attempt.min_score
                        for r in dense
                    )
                ):
                    _, pending = await asyncio.wait(
                        pending, return_when=asyncio.FIRST_COMPLETED
                    )
                for task in pending:
                    task.cancel()
                    attempt.failed(tasks[task], "deadline")

        dense.sort(key=lambda result: result.similarity, reverse=True)
        logger.debug(
            "Knowledge search completed (bases=%d semantic=%d keyword=%d elapsed_ms=%.1f)",
            len(kb_ids),
            len(dense),
            len(sparse),
            (loop.time() - started) * 1000,
        )
        return dense, sparse

    async def retrieve(
        self,
        query: str,
        kb_ids: list[str],
        kb_id_helper_map: dict[str, KBHelper],
        top_k_fusion: int = 20,
        top_m_final: int = 5,
        dense_weight: float | None = None,
        *,
        attempt: RetrievalAttempt | None = None,
    ) -> list[RetrievalResult]:
        """Run hybrid search with optional deadline-aware fallbacks.

        Args:
            query: Search text.
            kb_ids: Authorized knowledge bases in source order.
            kb_id_helper_map: Active stores for this search.
            top_k_fusion: Maximum candidates to rerank.
            top_m_final: Maximum final results.
            attempt: Shared budget and partial-result diagnostics for this search.

        Returns:
            Ranked passages with source metadata.
        """
        attempt = attempt or RetrievalAttempt()
        if not kb_ids:
            return []

        kb_options: dict = {}
        new_kb_ids = []
        for kb_id in kb_ids:
            kb_helper = kb_id_helper_map.get(kb_id)
            if kb_helper:
                kb = kb_helper.kb
                kb_options[kb_id] = {
                    "top_k_dense": kb.top_k_dense or 50,
                    "top_k_sparse": kb.top_k_sparse or 50,
                    "top_m_final": kb.top_m_final or 5,
                    "vec_db": kb_helper.vec_db,
                    "kb_helper": kb_helper,
                    "rerank_provider_id": kb.rerank_provider_id,
                }
                new_kb_ids.append(kb_id)
            else:
                attempt.failed("source", "unavailable")

        kb_ids = new_kb_ids

        dense_results, sparse_results = await self._candidates(
            query, kb_ids, kb_options, attempt
        )
        fused_results = await self.rank_fusion.fuse(
            dense_results=dense_results,
            sparse_results=sparse_results,
            top_k=top_k_fusion,
            dense_weight=dense_weight,
        )
        if not fused_results:
            return []

        retrieval_results = await self._authorized_results(
            fused_results, set(kb_ids), attempt
        )
        if not retrieval_results:
            return []

        # A positive relevance floor cannot be satisfied by BM25 alone. In
        # this case reranking may still be required before any result is usable.
        deadline = attempt.deadline
        if attempt.min_score and not any(
            (row.metadata["relevance_score"] or 0) >= attempt.min_score
            for row in retrieval_results
        ):
            deadline = None
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            if any(option["rerank_provider_id"] for option in kb_options.values()):
                attempt.failed("rerank", "deadline")
            return retrieval_results[:top_m_final]

        try:
            async with asyncio.timeout_at(deadline):
                return await self._rerank_or_fuse(
                    query, kb_ids, kb_options, retrieval_results, top_m_final, attempt
                )
        except TimeoutError:
            attempt.failed("rerank", "deadline")
            return retrieval_results[:top_m_final]

    async def _authorized_results(
        self,
        fused_results: list[FusedResult],
        allowed: set[str],
        attempt: RetrievalAttempt,
    ) -> list[RetrievalResult]:
        """Retain each authorized source, including ties with exactly matching text."""
        doc_ids = {
            source.doc_id
            for result in fused_results
            for source in (result, *result.additional_sources)
        }
        metadata_map = await self.kb_db.get_documents_with_metadata_batch(doc_ids)

        def source_metadata(source: FusedResult) -> dict | None:
            record = metadata_map.get(source.doc_id)
            if (
                record
                and source.kb_id in allowed
                and record["document"].kb_id == source.kb_id
                and record["knowledge_base"].kb_id == source.kb_id
            ):
                return record
            attempt.failures["source"] = "stale"
            return None

        retrieval_results = []
        for result in fused_results:
            valid = [
                (item, record)
                for item in (result, *result.additional_sources)
                if (record := source_metadata(item)) is not None
            ]
            if not valid:
                continue
            (fr, metadata_dict), *others = valid
            additional = [
                {
                    "kb_id": item.kb_id,
                    "doc_id": item.doc_id,
                    "chunk_id": item.chunk_id,
                    "chunk_index": item.chunk_index,
                    "kb_name": record["knowledge_base"].kb_name,
                    "doc_name": record["document"].doc_name,
                    "score": item.score,
                }
                for item, record in others
            ]
            retrieval_results.append(
                RetrievalResult(
                    chunk_id=fr.chunk_id,
                    doc_id=fr.doc_id,
                    doc_name=metadata_dict["document"].doc_name,
                    kb_id=fr.kb_id,
                    kb_name=metadata_dict["knowledge_base"].kb_name,
                    content=fr.content,
                    score=fr.score,
                    metadata={
                        "chunk_index": fr.chunk_index,
                        "char_count": len(fr.content),
                        "relevance_score": fr.dense_similarity,
                        **({"additional_sources": additional} if additional else {}),
                    },
                ),
            )

        return retrieval_results

    async def _rerank_or_fuse(
        self,
        query: str,
        kb_ids: list[str],
        kb_options: dict,
        results: list[RetrievalResult],
        top_k: int,
        attempt: RetrievalAttempt,
    ) -> list[RetrievalResult]:
        """Use the first live reranker, preserving fusion on provider failure."""
        for kb_id in kb_ids:
            option = kb_options[kb_id]
            try:
                provider = await option["kb_helper"].get_rp()
            except Exception as exc:
                attempt.failed("rerank", type(exc).__name__)
                continue
            if provider is None:
                continue

            provider_id = _resolve_rerank_provider_id(
                provider, option["rerank_provider_id"]
            )
            if self._is_rerank_in_cooldown(provider_id, provider, time.monotonic()):
                attempt.failures["rerank"] = "cooldown"
                break
            try:
                ranked = await self._rerank(query, results, top_k, provider)
            except Exception as exc:
                status = _extract_http_status(exc)
                if status in RERANK_AUTH_BILLING_STATUS_CODES:
                    self._record_rerank_auth_failure(
                        provider_id, provider, status, time.monotonic()
                    )
                attempt.failed(
                    "rerank", f"HTTP {status}" if status else type(exc).__name__
                )
                break
            self._record_rerank_success(provider_id)
            return ranked
        return results[:top_k]

    async def _dense_retrieve(
        self,
        query: str,
        kb_ids: list[str],
        kb_options: dict,
        all_results: list[Result],
        attempt: RetrievalAttempt,
    ) -> None:
        """Append completed bases in order so cancelling a slow tail keeps earlier hits."""
        for kb_id in kb_ids:
            if kb_id not in kb_options:
                continue
            try:
                vec_db: FaissVecDB = kb_options[kb_id]["vec_db"]
                dense_k = int(kb_options[kb_id]["top_k_dense"])
                # Resolve the embedding provider by ID on every retrieval.
                # Vector stores cache the instance they were built with, so a
                # provider reload would otherwise keep encoding queries with the
                # terminated instance and its pre-reload endpoint and key.
                embedding_provider = await kb_options[kb_id]["kb_helper"].get_ep()
                vec_results = await vec_db.retrieve(
                    query=query,
                    k=dense_k,
                    fetch_k=dense_k * 2,
                    rerank=False,  # 稠密检索阶段不进行 rerank
                    metadata_filters={"kb_id": kb_id},
                    embedding_provider=embedding_provider,
                )

                all_results.extend(vec_results)
            except Exception as exc:
                attempt.failed("semantic", type(exc).__name__)

    async def _rerank(
        self,
        query: str,
        results: list[RetrievalResult],
        top_k: int,
        rerank_provider: RerankProvider,
    ) -> list[RetrievalResult]:
        """Rerank 重排序

        Args:
            query: 查询文本
            results: 检索结果列表
            top_k: 返回结果数量

        Returns:
            List[RetrievalResult]: 重排序后的结果列表

        """
        if not results:
            return []

        # 准备文档列表
        docs = [r.content for r in results]

        # 调用 Rerank Provider
        rerank_results = await rerank_provider.rerank(
            query=query,
            documents=docs,
        )

        # Validate before replacing scores so a malformed reply cannot corrupt
        # the original fused fallback or assign scores to the wrong document.
        reranked: list[RetrievalResult] = []
        seen: set[int] = set()
        for result in rerank_results:
            idx, score = result.index, result.relevance_score
            if (
                type(idx) is not int
                or not 0 <= idx < len(results)
                or idx in seen
                or isinstance(score, bool)
                or not math.isfinite(score)
            ):
                raise ValueError("Invalid rerank result")
            seen.add(idx)
            row = results[idx]
            reranked.append(
                replace(
                    row,
                    score=score,
                    metadata={**row.metadata, "relevance_score": score},
                )
            )
        if not reranked:
            raise ValueError("Empty rerank result")
        reranked.sort(key=lambda result: result.score, reverse=True)
        return reranked[:top_k]
