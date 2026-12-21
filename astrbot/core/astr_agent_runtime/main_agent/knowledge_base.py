"""Knowledge-base retrieval and agentic query capability."""

from astrbot.core import logger
from astrbot.core.agent.message import TextPart
from astrbot.core.agent.tool import ToolSet
from astrbot.core.astr_agent_runtime.tools.knowledge_base_tools import (
    KnowledgeBaseQueryTool,
    retrieve_knowledge_base,
)
from astrbot.core.knowledge_base.evidence import KB_RESULTS_HEADER, KnowledgeEvidence
from astrbot.core.knowledge_base.query import extract_retrieval_query
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.provider.entities import ProviderRequest
from astrbot.core.star.context import Context

from .config import MainAgentBuildConfig


async def apply_knowledge_base(
    event: AstrMessageEvent,
    req: ProviderRequest,
    plugin_context: Context,
    config: MainAgentBuildConfig,
    *,
    add_tool: bool = True,
    fallback_query: str | None = None,
    evidence: KnowledgeEvidence | None = None,
) -> bool:
    """Apply configured knowledge-base retrieval and/or agentic query tool.

    Supports three effective modes resolved from ``config.effective_kb_mode``:
    - ``auto``: automatic retrieval injection before the turn.
    - ``agentic``: mount the ``astr_kb_search`` tool without automatic injection.
    - ``hybrid``: mount ``astr_kb_search`` and automatically inject hits passing
      ``config.kb_min_score``.

    Args:
        event: Event identifying the session's knowledge bases.
        req: Request receiving a query tool or temporary retrieved context.
        plugin_context: Knowledge-base services.
        config: Knowledge-base mode and score threshold for this build.
        add_tool: Whether to attach the agentic query tool when enabled by mode.
        evidence: Native turn's optional index for repeated passages.
        fallback_query: Optional pre-extracted clean query used when
            ``req.retrieval_query`` is None, preventing ``prompt_prefix`` from
            leaking into pre-hook retrieval on empty/placeholder turns.

    Returns:
        True if automatic retrieval was executed for this request, False
        otherwise.
    """
    mode = config.effective_kb_mode
    if add_tool and mode in ("agentic", "hybrid"):
        if req.func_tool is None:
            req.func_tool = ToolSet()
        kb_tool = KnowledgeBaseQueryTool()
        if req.func_tool.get_tool(kb_tool.name) is None:
            req.func_tool.add_tool(kb_tool)

    if mode == "agentic":
        return False

    if getattr(req, "_kb_retrieved", False):
        return True

    if req.retrieval_query is not None:
        query = extract_retrieval_query(req.retrieval_query)
    elif fallback_query is not None:
        query = extract_retrieval_query(fallback_query)
    else:
        query = extract_retrieval_query(
            req.prompt,
            req.extra_user_content_parts,
            prompt_prefix=config.provider_settings.get("prompt_prefix"),
        )
    if not query:
        return False

    try:
        kb_result = await retrieve_knowledge_base(
            query=query,
            umo=event.unified_msg_origin,
            context=plugin_context,
            min_score=config.kb_min_score,
            evidence=evidence,
            automatic=True,
            auto_timeout_seconds=config.kb_auto_timeout_seconds,
        )
        req._kb_retrieved = True
        if kb_result:
            req.extra_user_content_parts.append(
                TextPart(
                    text=f"{KB_RESULTS_HEADER}\n{kb_result}",
                ).mark_as_temp()
            )
        return True
    except Exception as exc:  # noqa: BLE001
        req._kb_retrieved = True
        logger.warning("Knowledge retrieval failed (%s)", type(exc).__name__)
        return True
