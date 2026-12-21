import asyncio
import math
import weakref

from pydantic import Field
from pydantic.dataclasses import dataclass

from astrbot.api import logger
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.tool import FunctionTool, ToolExecResult
from astrbot.core.astr_agent_runtime.context import AstrAgentContext
from astrbot.core.knowledge_base.evidence import KnowledgeEvidence
from astrbot.core.knowledge_base.kb_helper import KBHelper
from astrbot.core.knowledge_base.query import format_context, relevance_score
from astrbot.core.knowledge_base.retrieval.manager import RetrievalAttempt
from astrbot.core.star.context import Context

# Leave time for local fusion and source validation after optional work stops.
_AUTOMATIC_SEARCH_SECONDS = 3.0
_AUTOMATIC_SEARCH_MIN_SECONDS = 1.0
_AUTOMATIC_SEARCH_MAX_SECONDS = 30.0
_SOURCE_LOOKUP_RESERVE = 0.2


class _TurnQueryCache:
    """Turn-scoped cache deduplicating identical complete KB queries."""

    __slots__ = ("completed", "in_flight")

    def __init__(self) -> None:
        self.completed: dict[tuple[tuple, str, float, int, int], str | None] = {}
        self.in_flight: dict[tuple[tuple, str, float, int, int], asyncio.Event] = {}


_TURN_QUERY_CACHES: weakref.WeakKeyDictionary[KnowledgeEvidence, _TurnQueryCache] = (
    weakref.WeakKeyDictionary()
)


def normalize_kb_auto_timeout_seconds(value: object) -> float:
    """Return a finite automatic KB timeout clamped to [1.0, 30.0] seconds.

    Args:
        value: Configured ``kb_auto_timeout_seconds`` value.

    Returns:
        Timeout in seconds, defaulting to ``3.0`` for missing or invalid inputs.
    """
    if value is None or isinstance(value, bool):
        return _AUTOMATIC_SEARCH_SECONDS
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return _AUTOMATIC_SEARCH_SECONDS
    if not isinstance(value, (int, float, str)):
        return _AUTOMATIC_SEARCH_SECONDS
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        return _AUTOMATIC_SEARCH_SECONDS
    if not math.isfinite(parsed):
        return _AUTOMATIC_SEARCH_SECONDS
    return max(
        _AUTOMATIC_SEARCH_MIN_SECONDS,
        min(_AUTOMATIC_SEARCH_MAX_SECONDS, parsed),
    )


def _normalize_dedup_query(query: str) -> str:
    return " ".join(query.split()).casefold()


def _get_turn_cache(evidence: KnowledgeEvidence | None) -> _TurnQueryCache | None:
    if evidence is None:
        return None
    try:
        cache = _TURN_QUERY_CACHES.get(evidence)
        if cache is None:
            cache = _TurnQueryCache()
            _TURN_QUERY_CACHES[evidence] = cache
        return cache
    except TypeError:
        return None


def _is_evidence_stopped(evidence: KnowledgeEvidence | None) -> bool:
    event = getattr(evidence, "_event", None)
    is_stopped = getattr(event, "is_stopped", None)
    return bool(callable(is_stopped) and is_stopped())


def check_all_kb(kb_list: list[KBHelper | None]) -> bool:
    """检查是否所有的知识库都为空

    Args:
        kb_list: 知识库实例列表，可能包含 None（未找到的知识库）

    Returns:
        bool: True 表示所有知识库都为空或未找到
    """
    # 检查是否有未找到的知识库（None）
    none_count = sum(1 for kb in kb_list if kb is None)
    if none_count > 0:
        logger.warning(
            f"[知识库] {none_count}/{len(kb_list)} 个知识库未找到或未加载，"
            "请检查配置中的知识库名称或 ID 是否正确"
        )

    # 检查是否所有非 None 的知识库都为空
    return not any(
        kb and (kb.kb.doc_count != 0 or kb.kb.chunk_count != 0) for kb in kb_list
    )


async def retrieve_knowledge_base(
    query: str,
    umo: str,
    context: Context,
    *,
    min_score: float | None = None,
    evidence: KnowledgeEvidence | None = None,
    automatic: bool = False,
    auto_timeout_seconds: float | None = None,
) -> str | None:
    """Retrieve knowledge base context for the given query.

    Args:
        query: Clean retrieval query string.
        umo: Unified message origin identifying session KB configuration.
        context: Host context providing the KB manager and session config.
        min_score: Optional relevance score floor. Defaults to the session
            ``kb_min_score`` setting (0.0 disables filtering).
        evidence: Optional per-turn knowledge index owned by this agent.
        automatic: Limit optional work during automatic chat enrichment only.
        auto_timeout_seconds: Optional timeout override (in seconds) for
            automatic retrieval. Defaults to the session
            ``kb_auto_timeout_seconds`` setting (3.0s, clamped to 1.0–30.0s).

    Returns:
        Formatted knowledge-base context string, or None when no results match.
    """
    kb_mgr = context.kb_manager
    config = context.get_config(umo=umo)

    kb_names = config.get("kb_names", [])
    top_k = config.get("kb_final_top_k", 5)

    top_k_fusion = config.get("kb_fusion_top_k", 20)
    dense_weight = config.get("kb_dense_weight", 0.9)
    if not kb_names:
        return None
    scope = evidence.scope() if evidence is not None else None

    threshold = relevance_score(
        config.get("kb_min_score") if min_score is None else min_score
    )
    timeout_seconds = normalize_kb_auto_timeout_seconds(
        config.get("kb_auto_timeout_seconds")
        if auto_timeout_seconds is None
        else auto_timeout_seconds
    )

    turn_cache = _get_turn_cache(evidence) if scope is not None else None
    cache_key: tuple[tuple, str, float, int, int, float | None] | None = None
    in_flight_event: asyncio.Event | None = None
    if turn_cache is not None and scope is not None:
        cache_key = (
            scope,
            _normalize_dedup_query(query),
            threshold,
            top_k,
            top_k_fusion,
            dense_weight,
        )
        while True:
            if cache_key in turn_cache.completed:
                if not _is_evidence_stopped(evidence):
                    logger.debug(
                        "[KB] Reusing same-turn retrieval result for identical query."
                    )
                    return turn_cache.completed[cache_key]
                break
            pending = turn_cache.in_flight.get(cache_key)
            if pending is None:
                in_flight_event = asyncio.Event()
                turn_cache.in_flight[cache_key] = in_flight_event
                break
            await pending.wait()

    try:
        # A slow connection must not hold the whole chat session when no eligible
        # fallback exists. Explicit tool calls keep their provider's own timeout.
        budget = asyncio.timeout(timeout_seconds if automatic else None)
        deadline = budget.when()
        attempt = RetrievalAttempt(
            deadline=deadline - _SOURCE_LOOKUP_RESERVE
            if deadline is not None
            else None,
            min_score=threshold,
        )
        try:
            async with budget:
                all_kbs = [await kb_mgr.get_kb_by_name(kb) for kb in kb_names]
                if all(kb is None or getattr(kb, "init_error", None) for kb in all_kbs):
                    return "Knowledge sources unavailable. No conclusion can be drawn from this search."
                if check_all_kb(all_kbs):
                    logger.debug(
                        "All configured knowledge bases are empty; skipping retrieval."
                    )
                    return None
                logger.debug(
                    "[KB] Starting retrieval across %d knowledge bases (top_k=%s, min_score=%s)",
                    len(kb_names),
                    top_k,
                    threshold,
                )
                kb_context = await kb_mgr.retrieve(
                    query=query,
                    kb_names=kb_names,
                    top_k_fusion=top_k_fusion,
                    top_m_final=top_k,
                    dense_weight=dense_weight,
                    attempt=attempt,
                )
        except TimeoutError:
            if not budget.expired():
                raise
            attempt.failed("automatic", "deadline")
            kb_context = None
        notice = ""
        if attempt.failures:
            stages = ", ".join(sorted(attempt.failures))
            notice = (
                f"Knowledge search incomplete ({stages}). "
                "Missing results do not establish that a fact is absent."
            )
        if not kb_context:
            if (
                turn_cache is not None
                and cache_key is not None
                and not attempt.failures
                and not _is_evidence_stopped(evidence)
                and (evidence is None or evidence.scope() == scope)
            ):
                turn_cache.completed[cache_key] = None
            return notice or None

        results = kb_context.get("results", [])
        if threshold > 0:
            # Normalized within-batch scores overstate isolated weak matches.
            results = [
                item
                for item in results
                if isinstance(item, dict)
                and relevance_score(item.get("relevance_score", item.get("score")))
                >= threshold
            ]
            if not results:
                if (
                    turn_cache is not None
                    and cache_key is not None
                    and not attempt.failures
                    and not _is_evidence_stopped(evidence)
                    and (evidence is None or evidence.scope() == scope)
                ):
                    turn_cache.completed[cache_key] = None
                return notice or None
            text = format_context(results)
        else:
            text = kb_context.get("context_text") or None
        if not text:
            if (
                turn_cache is not None
                and cache_key is not None
                and not attempt.failures
                and not _is_evidence_stopped(evidence)
                and (evidence is None or evidence.scope() == scope)
            ):
                turn_cache.completed[cache_key] = None
            return notice or None
        if notice:
            text = f"{text}\n{notice}"
        if evidence is not None and scope is not None:
            evidence.remember(scope, text, results, notice=notice)
        if (
            turn_cache is not None
            and cache_key is not None
            and not attempt.failures
            and not _is_evidence_stopped(evidence)
        ):
            turn_cache.completed[cache_key] = text
        return text
    finally:
        if (
            turn_cache is not None
            and cache_key is not None
            and in_flight_event is not None
        ):
            if turn_cache.in_flight.get(cache_key) is in_flight_event:
                turn_cache.in_flight.pop(cache_key, None)
            in_flight_event.set()


@dataclass
class KnowledgeBaseQueryTool(FunctionTool[AstrAgentContext]):
    name: str = "astr_kb_search"
    description: str = (
        "Use existing evidence first. Search the knowledge base with a concise "
        "question about a specific missing fact. When the evidence is sufficient, "
        "answer directly and acknowledge any remaining uncertainty."
    )
    parameters: dict = Field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A concise keyword query for the knowledge base.",
                },
            },
            "required": ["query"],
        }
    )

    async def call(
        self, context: ContextWrapper[AstrAgentContext], **kwargs
    ) -> ToolExecResult:
        query = kwargs.get("query", "")
        if not isinstance(query, str) or not query.strip():
            return "error: Query parameter is empty."
        result = await retrieve_knowledge_base(
            query=query,
            umo=context.context.event.unified_msg_origin,
            context=context.context.context,
            min_score=0.0,
            evidence=getattr(context.context, "knowledge_evidence", None),
        )
        if not result:
            return "No relevant knowledge found."
        return result


__all__ = [
    "KnowledgeBaseQueryTool",
    "check_all_kb",
    "normalize_kb_auto_timeout_seconds",
    "retrieve_knowledge_base",
]
