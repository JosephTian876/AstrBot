import asyncio
import copy
import inspect
import json
import math
import time
import typing as T
import uuid
from collections.abc import Awaitable, Callable
from contextlib import aclosing, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import override

from mcp.types import (
    BlobResourceContents,
    CallToolResult,
    EmbeddedResource,
    ImageContent,
    TextContent,
    TextResourceContents,
)
from tenacity import (
    AsyncRetrying,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from astrbot import logger
from astrbot.core.agent.cas_store import (
    CAS_EXEMPT_TOOL_NAMES,
    CAS_TOOL_OUTPUT_PREVIEW_MAX_TOKENS,
    CAS_TOOL_OUTPUT_TOKEN_THRESHOLD,
    TOOL_OUTPUT_REF_PREFIX,
    format_tool_output_cas_handle,
    get_cas_store,
)
from astrbot.core.agent.deferred_tools import (
    DEFAULT_DEFERRED_PINNED_LIMIT,
    DEFERRED_TOOL_INVOKE_NAME,
    DEFERRED_TOOL_SEARCH_NAME,
    DeferredToolSession,
)
from astrbot.core.agent.event_stream import AgentEventStream
from astrbot.core.agent.message import (
    ImageURLPart,
    TextPart,
    ThinkPart,
    dump_messages,
)
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.agent.tool_image_cache import CachedImage, tool_image_cache
from astrbot.core.agent_output_content import content_from_chain
from astrbot.core.exceptions import ConversationPersistenceError, EmptyModelOutputError
from astrbot.core.provider.entities import (
    LLMResponse,
    ProviderRequest,
    ToolCallsResult,
)
from astrbot.core.provider.health import (
    ProviderHealthTracker,
    default_provider_health_tracker,
)
from astrbot.core.provider.modalities import (
    log_context_sanitize_stats,
    sanitize_contexts_by_modalities,
)
from astrbot.core.provider.provider import Provider
from astrbot.core.provider.request_context import (
    RequestAttribution,
    RequestBudget,
    current_request,
)
from astrbot.core.utils.async_generator import iterate_in_task
from astrbot.core.utils.event_id import new_event_id

from ..context.compressor import ContextCompressor, LLMSummaryCompressor
from ..context.config import ContextConfig
from ..context.manager import ContextManager
from ..context.token_counter import EstimateTokenCounter, TokenCounter
from ..events import (
    JsonObject,
    MessageCompleted,
    ReasoningDelta,
    RequestFinished,
    RequestStarted,
    RunnerEventPayload,
    RuntimeErrorInfo,
    RuntimeTokenUsage,
    TextDelta,
    ToolFinished,
    ToolProgress,
    ToolRejected,
    ToolStarted,
    TurnStatus,
)
from ..hooks import BaseAgentRunHooks
from ..message import (
    AssistantMessageSegment,
    ContentPart,
    Message,
    ToolCallMessageSegment,
    load_messages,
)
from ..output import OutputComponent, PlainOutput, ReasoningOutput
from ..response import AgentResponse, AgentStats
from ..run_context import ContextWrapper, TContext
from ..tool_executor import BaseFunctionToolExecutor
from .base import AgentState, BaseAgentRunner


@dataclass(slots=True)
class _HandleFunctionToolsResult:
    kind: T.Literal["tool_call_result_blocks", "image_parts"]
    tool_call_result_blocks: list[ToolCallMessageSegment] | None = None
    image_parts: list[ContentPart] | None = None

    @classmethod
    def from_tool_call_result_blocks(
        cls, blocks: list[ToolCallMessageSegment]
    ) -> "_HandleFunctionToolsResult":
        return cls(kind="tool_call_result_blocks", tool_call_result_blocks=blocks)

    @classmethod
    def from_image_parts(
        cls, image_parts: list[ContentPart]
    ) -> "_HandleFunctionToolsResult":
        return cls(kind="image_parts", image_parts=image_parts)


@dataclass(slots=True)
class FollowUpTicket:
    seq: int
    text: str
    temp_text: str | None = None
    """Temporary reminder text appended beside the follow-up; it stays visible
    for the current run but is excluded from restored long-term history."""
    message_id: str | None = None
    committing: bool = False
    consumed: bool = False
    resolved: asyncio.Event = field(default_factory=asyncio.Event)


class _ToolExecutionInterrupted(Exception):
    """Raised when a running tool call is interrupted by a stop request."""


class _ModelInterruptedBySteering(Exception):
    """Restart generation within the current step using queued steering input."""


class _ContextOverflowRetry(Exception):
    """Trigger one emergency compaction pass after an upstream context-limit error."""


_CONTEXT_OVERFLOW_MARKERS: tuple[str, ...] = (
    "input token count exceeds",
    "exceeds the maximum number of tokens",
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "token limit exceeded",
    "too many tokens",
    "request too large",
)


def _is_context_overflow_error(
    exc: BaseException | None = None,
    message: str | None = None,
) -> bool:
    """Return True when an exception or provider error indicates context overflow.

    Args:
        exc: Optional exception raised by the provider SDK.
        message: Optional error message string (e.g. from ``LLMResponse.completion_text``).

    Returns:
        True when the status code (if present) is 400/413 and the error text
        matches a known context-window overflow indicator.
    """
    status_code = getattr(exc, "status_code", None)
    if status_code is None:
        status_code = getattr(exc, "code", None)
    if isinstance(status_code, int) and status_code not in (400, 413):
        return False
    text = (message if message is not None else str(exc or "")).lower()
    if not text:
        return False
    return any(marker in text for marker in _CONTEXT_OVERFLOW_MARKERS)


class _OperationTimeoutError(TimeoutError):
    """Internal sentinel raised when ``_await_or_stop`` exceeds its deadline."""


ToolExecutorResultT = T.TypeVar("ToolExecutorResultT")
AwaitableResultT = T.TypeVar("AwaitableResultT")


class ToolLoopAgentRunner(BaseAgentRunner[TContext]):
    TOOL_RESULT_MAX_ESTIMATED_TOKENS = CAS_TOOL_OUTPUT_TOKEN_THRESHOLD
    TOOL_RESULT_PREVIEW_MAX_ESTIMATED_TOKENS = CAS_TOOL_OUTPUT_PREVIEW_MAX_TOKENS
    TOOL_RESULT_IMAGES_MAX_CONTEXT_BYTES = 2 * 1024 * 1024
    EMPTY_OUTPUT_RETRY_ATTEMPTS = 3
    EMPTY_OUTPUT_RETRY_WAIT_MIN_S = 1
    EMPTY_OUTPUT_RETRY_WAIT_MAX_S = 4
    DEFAULT_STREAM_FIRST_CHUNK_TIMEOUT_S = 90.0
    DEFAULT_STREAM_STALL_TIMEOUT_S = 60.0
    SUSPECT_USAGE_WARN_INTERVAL_S = 300.0
    SUSPECT_USAGE_WARN_CACHE_MAX = 256
    _suspect_usage_warn_at: T.ClassVar[dict[tuple[str, str], float]] = {}
    USER_INTERRUPTION_REQUEST = "Stop output."
    USER_INTERRUPTION_MESSAGE = "Output stopped."
    MAX_STEPS_REACHED_PROMPT = (
        "[SYSTEM NOTICE: Agent step budget exhausted] "
        "Remaining steps: 0. Stop using tools; summarize results and unfinished work. "
        "If unfinished, tell the user they can simply ask you to continue with a fresh "
        "step budget. Optionally, they can raise the tool-call round limit in "
        "AstrBot WebUI to allow longer runs."
    )
    SKILLS_LIKE_REQUERY_INSTRUCTION_TEMPLATE = (
        "You have decided to call tool(s): {tool_names}. Now call the tool(s) "
        "with required arguments using the tool schema, and follow the existing "
        "tool-use rules."
    )
    SKILLS_LIKE_REQUERY_REPAIR_INSTRUCTION = (
        "This is the second-stage tool execution step. "
        "You must do exactly one of the following: "
        "1. Call one of the selected tools using the provided tool schema. "
        "2. If calling a tool is no longer possible or appropriate, reply to the user "
        "with a brief explanation of why. "
        "Do not return an empty response. "
        "Do not ignore the selected tools without explanation."
    )
    REPEATED_TOOL_NOTICE_L1_THRESHOLD = 3
    REPEATED_TOOL_NOTICE_L2_THRESHOLD = 4
    REPEATED_TOOL_NOTICE_L3_THRESHOLD = 5
    TOOL_CIRCUIT_BREAKER_THRESHOLD = 2
    TOOL_CIRCUIT_BREAKER_NOTICE_TEMPLATE = (
        "\n\n[Tool circuit breaker] '{tool_name}' failed/rejected repeatedly "
        "in this turn; do not call it again and answer directly with available "
        "information."
    )
    _TOOL_FAILURE_STATUS_VALUES = frozenset(
        {"error", "failed", "failure", "rejected", "denied", "blocked", "exhausted"}
    )
    _TOOL_SUCCESS_STATUS_VALUES = frozenset(
        {"ok", "success", "succeeded", "completed", "accepted"}
    )
    MALFORMED_TOOL_NAME_PLACEHOLDER = "__malformed_tool_name__"
    REPEATED_TOOL_NOTICE_L1_TEMPLATE = (
        "\n\n[SYSTEM NOTICE] By the way, you have executed the same tool "
        "`{tool_name}` with the same arguments {streak} times consecutively. "
        "Double-check whether another tool, different arguments, or a summary would "
        "move the task forward better."
    )
    REPEATED_TOOL_NOTICE_L2_TEMPLATE = (
        "\n\n[SYSTEM NOTICE] Important: you have executed the same tool "
        "`{tool_name}` with the same arguments {streak} times consecutively. "
        "Unless this repetition is clearly necessary, stop repeating the same action "
        "and either switch tools, refine parameters, or summarize what is still "
        "missing."
    )
    REPEATED_TOOL_NOTICE_L3_TEMPLATE = (
        "\n\n[SYSTEM NOTICE] Important: you have executed the same tool "
        "`{tool_name}` with the same arguments {streak} times consecutively. "
        "Repetition is now very high. Continue only if each call is clearly producing "
        "new information. Otherwise, change strategy, adjust arguments, or explain "
        "the limitation to the user."
    )
    TOOL_RESULT_OVERFLOW_NOTICE_TEMPLATE = (
        "Truncated tool output preview shown above. "
        "The tool output was too large to include directly and was written to "
        "`{overflow_path}`. Use {read_tool_hint} to inspect it. "
        "Use a narrower window when reading large files."
    )
    STEERING_ADJUSTMENT_REMINDER = (
        "\n<system_reminder>\n"
        "This is a steer for the current turn. If it changes your plan, "
        "first explain the adjustment in 1–2 sentences of user-visible text, "
        "then continue.\n"
        "</system_reminder>"
    )
    _FLOATED_TEMP_CONTEXT_OPEN = (
        '<active_turn_context_carryover kind="tool_continuation" new_user_message="false">\n'
        "[System Note: Same-turn context carryover — NOT a new user message or a new @mention. "
        "The user has NOT spoken again after your tool call. "
        "The temporary scene/speaker metadata below belongs to the turn-opening user message above; "
        "continue answering that original request with the tool results.]\n"
    )
    _FLOATED_TEMP_CONTEXT_OPEN_WITH_STEERING = (
        '<active_turn_context_carryover kind="tool_continuation_with_steering">\n'
        "[System Note: Same-turn context carryover — the temporary scene/speaker metadata below "
        "belongs to the turn-opening user message above, not to the user's new steering follow-up "
        "in this message. Address the steering follow-up while retaining that turn-opening context.]\n"
    )
    _FLOATED_TEMP_CONTEXT_CLOSE = "\n</active_turn_context_carryover>"
    _UNSET_OUTBOUND_TOOL: T.Final[object] = object()
    _attempt_provider: Provider | None = None
    _provider_health_tracker: ProviderHealthTracker = default_provider_health_tracker
    _last_outbound_contexts: list[Message] | list[dict[str, T.Any]] | None = None
    _last_outbound_func_tool: T.Any = _UNSET_OUTBOUND_TOOL
    _last_outbound_system_prompt: str | None = None
    _last_outbound_local_est: int | None = None

    async def _complete_with_assistant_response(self, llm_resp: LLMResponse) -> None:
        """Record a plain reply and continue if accepted steering is still pending.

        Args:
            llm_resp: Assistant response without tool calls.
        """
        self.final_llm_resp = llm_resp
        self.stats.end_time = time.time()

        try:
            await self.agent_hooks.on_llm_response(self.run_context, llm_resp)
        except Exception as e:
            logger.error(f"Error in on_llm_response hook: {e}", exc_info=True)

        parts = []
        if llm_resp.reasoning_content or llm_resp.reasoning_signature:
            parts.append(
                ThinkPart(
                    think=llm_resp.reasoning_content or "",
                    encrypted=llm_resp.reasoning_signature,
                )
            )
        history_text = (
            llm_resp.result_chain.get_plain_text(with_other_comps_mark=True)
            if llm_resp.result_chain
            else llm_resp.completion_text
        )
        if history_text:
            parts.append(TextPart(text=history_text))
        if len(parts) == 0:
            event = getattr(getattr(self.run_context, "context", None), "event", None)
            if not bool(getattr(event, "_has_send_oper", False)):
                logger.warning(
                    "LLM returned empty assistant message with no tool calls."
                )
                await self._append_context_messages(
                    [Message(role="assistant", content=parts)], record_response=True
                )
        else:
            await self._append_context_messages(
                [Message(role="assistant", content=parts)], record_response=True
            )

        if self._is_stop_requested():
            await self._finalize_aborted_step()
            return
        if self._pending_follow_ups and self.run_context.run_end_reason != "max_steps":
            # A plain reply is also a safe boundary for accepted user input.
            await self._append_pending_follow_ups()
            self.final_llm_resp = None
            return

        self._transition_state(AgentState.DONE)
        self._resolve_unconsumed_follow_ups()

    async def _finish_run(self) -> None:
        """Notify execution exit once, including failure and cancellation paths."""
        if self._done_hook_called:
            return
        await self._flush_pending_response()
        self._done_hook_called = True
        if self._aborted:
            self.run_context.run_end_reason = "cancelled"
        elif self.state == AgentState.ERROR:
            self.run_context.run_end_reason = "error"
            if self.final_llm_resp:
                self.run_context.run_error = self.final_llm_resp.completion_text
        elif self.run_context.run_end_reason is None:
            if self.done():
                self.run_context.run_end_reason = "completed"
            else:
                self.run_context.run_end_reason = "cancelled"
        if not self.done():
            self._transition_state(
                AgentState.ERROR
                if self.run_context.run_end_reason == "error"
                else AgentState.DONE
            )
        self.stats.end_time = time.time()
        self._resolve_unconsumed_follow_ups()
        try:
            await self.agent_hooks.on_agent_done(self.run_context, self.final_llm_resp)
        except Exception as e:
            logger.error("Agent completion hook failed (%s)", type(e).__name__)

    @override
    async def reset(
        self,
        provider: Provider,
        request: ProviderRequest,
        run_context: ContextWrapper[TContext],
        tool_executor: BaseFunctionToolExecutor[TContext],
        agent_hooks: BaseAgentRunHooks[TContext],
        streaming: bool = False,
        # enforce max turns, will discard older turns when exceeded BEFORE compression
        # -1 means no limit
        enforce_max_turns: int = -1,
        # llm compressor
        llm_compress_instruction: str | None = None,
        llm_compress_keep_recent_ratio: float = 0.15,
        llm_compress_provider: Provider | None = None,
        # truncate by turns compressor
        truncate_turns: int = 1,
        # customize
        custom_token_counter: TokenCounter | None = None,
        custom_compressor: ContextCompressor | None = None,
        tool_schema_mode: str | None = "full",
        fallback_providers: list[Provider] | None = None,
        request_max_retries: int | None = None,
        tool_result_overflow_dir: str | None = None,
        read_tool: FunctionTool | None = None,
        max_context_tokens: int | None = None,
        conversation_event_sink: Callable[[AgentResponse], Awaitable[bool]]
        | None = None,
        project_context: Callable[[list], list] | None = None,
        **kwargs: T.Any,
    ) -> None:
        self._events = AgentEventStream[RunnerEventPayload | AgentResponse]()
        self._message_id = str(uuid.uuid4())
        self.req = request
        self._conversation_event_sink = conversation_event_sink
        self._project_context = project_context
        self._pending_assistant_event: AgentResponse | None = None
        self._context_initialized = False
        self.streaming = streaming
        self.enforce_max_turns = enforce_max_turns
        self.llm_compress_instruction = llm_compress_instruction
        self.llm_compress_keep_recent_ratio = llm_compress_keep_recent_ratio
        self.llm_compress_provider = llm_compress_provider
        self.truncate_turns = truncate_turns
        self.custom_token_counter = custom_token_counter
        self.custom_compressor = custom_compressor
        self.request_max_retries = request_max_retries
        self.tool_result_overflow_dir = tool_result_overflow_dir
        self.read_tool = read_tool
        self._tool_result_token_counter = EstimateTokenCounter()
        self.provider = provider
        self._configured_provider = provider
        self._attempt_budget: RequestBudget | None = None
        self._attempt_provider = None
        self.fallback_providers: list[Provider] = []
        seen_provider_ids: set[str] = {str(provider.provider_config.get("id", ""))}
        for fallback_provider in fallback_providers or []:
            fallback_id = str(fallback_provider.provider_config.get("id", ""))
            if fallback_provider is provider:
                continue
            if fallback_id and fallback_id in seen_provider_ids:
                continue
            self.fallback_providers.append(fallback_provider)
            if fallback_id:
                seen_provider_ids.add(fallback_id)
        self.tool_schema_mode = tool_schema_mode
        self._light_tool_set: ToolSet | None = None
        self._tool_projection_key: tuple | None = None
        self._deferred_pinned_tools = kwargs.get("deferred_pinned_tools")
        self._deferred_pinned_limit = int(
            kwargs.get("deferred_pinned_limit", DEFAULT_DEFERRED_PINNED_LIMIT)
        )
        self._deferred_tool_session: DeferredToolSession | None = None
        self._tool_consecutive_failures: dict[str, int] = {}
        self._tripped_tools: set[str] = set()
        self._last_reported_input_tokens: int | None = None
        self._last_effective_input_tokens: int | None = None
        self._last_outbound_local_est: int | None = None
        self._last_outbound_contexts: list[Message] | list[dict[str, T.Any]] | None = (
            None
        )
        self._last_outbound_func_tool: T.Any = self._UNSET_OUTBOUND_TOOL
        self._last_outbound_system_prompt: str | None = None
        self._pending_appended_tokens: int = 0
        self._cached_tool_overhead_key: str | None = None
        self._cached_tool_overhead_tokens: int = 0
        self.request_context_manager_config = ContextConfig(
            # <=0 disables token-based guarding.
            max_context_tokens=(
                max_context_tokens
                if max_context_tokens is not None
                else provider.provider_config.get("max_context_tokens", 0)
            ),
            # Enforce max turns before token-based guarding.
            enforce_max_turns=self.enforce_max_turns,
            truncate_turns=self.truncate_turns,
            llm_compress_instruction=self.llm_compress_instruction,
            llm_compress_keep_recent_ratio=self.llm_compress_keep_recent_ratio,
            llm_compress_provider=self.llm_compress_provider,
            custom_token_counter=self.custom_token_counter,
            custom_compressor=self.custom_compressor,
            request_event_emitter=conversation_event_sink,
            llm_compress_func_tool=(
                self._func_tool_for_provider()
                if (
                    self.llm_compress_provider is None
                    or self.llm_compress_provider is self.provider
                )
                else None
            ),
        )
        self.request_context_manager = ContextManager(
            self.request_context_manager_config
        )
        self.final_llm_resp = None
        self._state = AgentState.IDLE
        self.tool_executor = tool_executor
        self.agent_hooks = agent_hooks
        self.run_context = run_context
        self.run_context.run_end_reason = None
        self.run_context.run_error = None
        self.run_context.tools = request.func_tool
        self._done_hook_called = False
        self._aborted = False
        self._abort_signal = asyncio.Event()
        self._pending_follow_ups: list[FollowUpTicket] = []
        self._steering_signal = asyncio.Event()
        self._follow_up_seq = 0
        self._last_tool_name: str | None = None
        self._last_tool_args: dict[str, T.Any] | None = None
        self._same_tool_streak = 0
        self._step_budget_max: int | None = None
        self._step_budget_used = 0
        self._step_budget_notified: set[int] = set()

        # Strip stale per-turn temporary content parts from restored historical
        # contexts while preserving whole-message temporary entries (such as
        # persona begin_dialogs) and the current turn's extra content parts.
        messages: list[Message] = []
        for historical in load_messages(request.contexts or []):
            if isinstance(historical.content, list) and any(
                getattr(part, "_no_save", False) for part in historical.content
            ):
                kept_parts = [
                    part
                    for part in historical.content
                    if not getattr(part, "_no_save", False)
                ]
                if not kept_parts:
                    continue
                historical = historical.model_copy(update={"content": kept_parts})
            messages.append(historical)
        if (
            request.prompt is not None
            or request.image_urls
            or request.audio_urls
            or request.extra_user_content_parts
        ):
            m = await self._assemble_request_context_for_provider(request)
            messages.append(Message.model_validate(m))
        if request.system_prompt:
            messages.insert(
                0,
                Message(role="system", content=request.system_prompt),
            )
        self.run_context.messages = messages

        self.stats = AgentStats()
        self.stats.start_time = time.time()

    def _read_tool_hint(self) -> str:
        if self.read_tool is not None:
            return f"`{self.read_tool.name}`"
        return "the available file-read tool"

    async def _assemble_request_context_for_provider(
        self,
        request: ProviderRequest,
    ) -> dict[str, T.Any]:
        modalities = self.provider.provider_config.get("modalities", None)
        if not modalities:  # Unconfigured (None or empty list) defaults to support all modalities for backward compatibility
            return await request.assemble_context()

        supports_image = "image" in modalities
        supports_audio = "audio" in modalities
        if supports_image and supports_audio:
            return await request.assemble_context()

        adjusted_request = replace(
            request,
            image_urls=request.image_urls if supports_image else [],
            audio_urls=request.audio_urls if supports_audio else [],
        )
        context = await adjusted_request.assemble_context()
        content = context.get("content")
        if isinstance(content, str):
            content_blocks: list[dict[str, T.Any]] = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            content_blocks = content
        else:
            content_blocks = []

        if not supports_image:
            for _ in request.image_urls:
                content_blocks.append({"type": "text", "text": "[Image]"})
        if not supports_audio:
            for _ in request.audio_urls:
                content_blocks.append({"type": "text", "text": "[Audio]"})

        return {"role": "user", "content": content_blocks}

    async def _write_tool_result_overflow_file(
        self,
        *,
        tool_call_id: str,
        content: str,
    ) -> str:
        if self.tool_result_overflow_dir is None:
            raise ValueError("tool_result_overflow_dir is not configured")

        overflow_dir = Path(self.tool_result_overflow_dir).resolve(strict=False)
        safe_tool_call_id = (
            "".join(
                ch if ch.isalnum() or ch in {"-", "_", "."} else "_"
                for ch in tool_call_id
            ).strip("._")
            or "tool_call"
        )
        file_name = f"{safe_tool_call_id}_{uuid.uuid4().hex[:8]}.txt"
        overflow_path = overflow_dir / file_name

        def _run() -> str:
            overflow_dir.mkdir(parents=True, exist_ok=True)
            overflow_path.write_text(content, encoding="utf-8")
            return str(overflow_path)

        return await asyncio.to_thread(_run)

    async def _materialize_large_tool_result(
        self,
        *,
        tool_call_id: str,
        content: str,
        tool_name: str | None = None,
    ) -> str:
        if tool_name in CAS_EXEMPT_TOOL_NAMES or content.startswith(
            TOOL_OUTPUT_REF_PREFIX
        ):
            return content

        estimated_tokens = self._tool_result_token_counter.count_tokens(
            [Message(role="tool", content=content, tool_call_id=tool_call_id)]
        )
        if estimated_tokens <= self.TOOL_RESULT_MAX_ESTIMATED_TOKENS:
            return content

        if self.tool_result_overflow_dir is None or self.read_tool is None:
            try:
                ref = await asyncio.to_thread(
                    get_cas_store().put_tool_output,
                    content,
                    estimated_tokens=estimated_tokens,
                )
                if self.req is not None:
                    from astrbot.core.astr_agent_runtime.tools.cas_tools import (
                        ReadToolOutputTool,
                    )

                    if self.req.func_tool is None:
                        self.req.func_tool = ToolSet()
                    if self.req.func_tool.get_tool("read_tool_output") is None:
                        self.req.func_tool.add_tool(ReadToolOutputTool())
                return format_tool_output_cas_handle(content, ref)
            except Exception as exc:
                logger.warning(
                    "Failed to spill oversized tool result to CAS (%s)",
                    type(exc).__name__,
                )
                return content

        preview = self._truncate_tool_result_preview(content, tool_call_id=tool_call_id)
        try:
            overflow_path = await self._write_tool_result_overflow_file(
                tool_call_id=tool_call_id,
                content=content,
            )
        except Exception as exc:
            logger.warning(
                "Failed to spill oversized tool result (%s)",
                type(exc).__name__,
            )
            error_notice = (
                "Tool output exceeded the inline result limit "
                f"({estimated_tokens} estimated tokens > "
                f"{self.TOOL_RESULT_MAX_ESTIMATED_TOKENS}) and could not be written "
                f"to `{self.tool_result_overflow_dir}`: {exc}"
            )
            if not preview:
                return error_notice
            return f"{preview}\n\n{error_notice}"

        notice = self.TOOL_RESULT_OVERFLOW_NOTICE_TEMPLATE.format(
            overflow_path=overflow_path,
            read_tool_hint=self._read_tool_hint(),
        )
        if not preview:
            return notice
        return f"{preview}\n\n{notice}"

    def _truncate_tool_result_preview(
        self,
        content: str,
        *,
        tool_call_id: str,
    ) -> str:
        preview = content
        while preview:
            estimated_tokens = self._tool_result_token_counter.count_tokens(
                [Message(role="tool", content=preview, tool_call_id=tool_call_id)]
            )
            if estimated_tokens <= self.TOOL_RESULT_PREVIEW_MAX_ESTIMATED_TOKENS:
                return preview
            next_len = len(preview) // 2
            if next_len <= 0:
                break
            preview = preview[:next_len]
        return preview

    @staticmethod
    def _parse_optional_timeout(raw: object) -> tuple[bool, float | None]:
        """Parse an optional timeout config value.

        Returns ``(is_configured, timeout_seconds)``. Non-positive finite values
        explicitly disable the watchdog ``(True, None)``; unset/invalid values
        return ``(False, None)``.
        """
        if raw is None or isinstance(raw, bool):
            return False, None
        if isinstance(raw, str) and not raw.strip():
            return False, None
        try:
            value = float(raw)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return False, None
        if not math.isfinite(value):
            return False, None
        if value <= 0:
            return True, None
        return True, value

    def _resolve_stream_chunk_timeouts(
        self,
        provider: Provider,
    ) -> tuple[float | None, float | None]:
        """Resolve ``(first_chunk_timeout, inter_chunk_stall_timeout)`` in seconds."""
        cfg = getattr(provider, "provider_config", None)
        cfg_dict = cfg if isinstance(cfg, dict) else {}

        raw_provider_timeout = getattr(provider, "timeout", None)
        if raw_provider_timeout is None:
            raw_provider_timeout = cfg_dict.get("timeout")
        _, provider_timeout = self._parse_optional_timeout(raw_provider_timeout)

        has_first, first_timeout = self._parse_optional_timeout(
            cfg_dict.get("stream_first_chunk_timeout")
        )
        if not has_first:
            first_timeout = (
                min(provider_timeout, self.DEFAULT_STREAM_FIRST_CHUNK_TIMEOUT_S)
                if provider_timeout is not None
                else self.DEFAULT_STREAM_FIRST_CHUNK_TIMEOUT_S
            )

        has_stall, stall_timeout = self._parse_optional_timeout(
            cfg_dict.get("stream_stall_timeout")
        )
        if not has_stall:
            stall_timeout = (
                min(provider_timeout, self.DEFAULT_STREAM_STALL_TIMEOUT_S)
                if provider_timeout is not None
                else self.DEFAULT_STREAM_STALL_TIMEOUT_S
            )

        return first_timeout, stall_timeout

    async def _await_or_stop(
        self,
        awaitable: T.Awaitable[AwaitableResultT],
        *,
        interrupt_for_steering: bool = False,
        timeout: float | None = None,
    ) -> AwaitableResultT | None:
        """Await work until completion, stop, timeout, or an allowed steer.

        Args:
            awaitable: Operation to execute.
            interrupt_for_steering: Allow pending input to preempt model generation.
            timeout: Optional positive wall-clock deadline in seconds.

        Returns:
            The operation result, or None when user cancellation wins the race.

        Raises:
            _ModelInterruptedBySteering: If steering preempts the operation.
            _OperationTimeoutError: If ``timeout`` expires before completion.
            asyncio.CancelledError: If the outer Agent task is cancelled.
            Exception: Any exception raised by the awaited operation.
        """
        operation_task = asyncio.ensure_future(awaitable)
        abort_task = asyncio.create_task(self._abort_signal.wait())
        steering_task = (
            asyncio.create_task(self._steering_signal.wait())
            if interrupt_for_steering
            else None
        )
        waiters = {abort_task}
        if steering_task is not None:
            waiters.add(steering_task)
        deadline = (
            time.monotonic() + timeout if timeout is not None and timeout > 0 else None
        )
        try:
            while True:
                remaining = (
                    max(0.0, deadline - time.monotonic())
                    if deadline is not None
                    else None
                )
                done, _ = await asyncio.wait(
                    {operation_task, *waiters},
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if self._is_stop_requested():
                    operation_task.cancel()
                    await asyncio.gather(operation_task, return_exceptions=True)
                    return None
                if interrupt_for_steering and self._steering_signal.is_set():
                    operation_task.cancel()
                    await asyncio.gather(operation_task, return_exceptions=True)
                    raise _ModelInterruptedBySteering
                if operation_task.done():
                    return operation_task.result()
                if not done and deadline is not None:
                    operation_task.cancel()
                    await asyncio.gather(operation_task, return_exceptions=True)
                    raise _OperationTimeoutError(
                        f"Operation timed out after {timeout:g}s"
                    )
                # A pending steer woke steering_task but was discarded before preemption.
                if steering_task is not None and steering_task.done():
                    waiters.discard(steering_task)
                    steering_task = asyncio.create_task(self._steering_signal.wait())
                    waiters.add(steering_task)
                if abort_task.done() and not self._is_stop_requested():
                    waiters.discard(abort_task)
                    abort_task = asyncio.create_task(self._abort_signal.wait())
                    waiters.add(abort_task)
        except asyncio.CancelledError:
            if not operation_task.done():
                operation_task.cancel()
            await asyncio.gather(operation_task, return_exceptions=True)
            raise
        finally:
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)

    @property
    def active_provider(self) -> Provider:
        """The provider handling this attempt, including before its first chunk."""
        return self._resolve_active_provider()

    def _resolve_active_provider(self, provider: Provider | None = None) -> Provider:
        if provider is not None:
            return provider
        attempt_provider = getattr(self, "_attempt_provider", None)
        return attempt_provider if attempt_provider is not None else self.provider

    @staticmethod
    def _accepts_provider_kwarg(
        fn: Callable[..., T.Any], default_func: Callable[..., T.Any]
    ) -> bool:
        if getattr(fn, "__func__", None) is default_func:
            return True
        try:
            sig = inspect.signature(fn, follow_wrapped=False)
        except (TypeError, ValueError):
            return False
        for param in sig.parameters.values():
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                return True
            if param.name == "provider" and param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                return True
        return False

    async def _recorded_responses(
        self,
        payload: dict[str, T.Any],
        *,
        contexts: list[Message] | list[dict[str, T.Any]],
        streaming: bool,
        provider: Provider | None = None,
    ) -> T.AsyncGenerator[LLMResponse, None]:
        """Pair one provider invocation, including re-query and fallback attempts.

        Args:
            payload: Native provider arguments, never placed in public events.
            contexts: Working messages before provider modality conversion.
            streaming: Whether this call produces chunks.
            provider: Explicit provider for this attempt (defaults to ``self.provider``).

        Yields:
            Provider replies for normal model processing and hooks.
        """
        active_provider = self._resolve_active_provider(provider)
        request_id = new_event_id()
        attribution = RequestAttribution(
            provider_id=active_provider.provider_config.get("id") or "default",
            model=payload.get("model") or active_provider.get_model(),
            request_id=request_id,
            candidate_tools=len(self.req.func_tool) if self.req.func_tool else 0,
            budget=self._attempt_budget or RequestBudget(),
        )

        async def receive(
            operation: Awaitable[LLMResponse],
            *,
            timeout: float | None = None,
        ) -> LLMResponse | None:
            # The provider task inherits this context, while consumers and hooks
            # run outside it and may issue independent calls of their own.
            token = current_request.set(attribution)
            try:
                response = await self._await_or_stop(
                    operation,
                    interrupt_for_steering=True,
                    timeout=timeout,
                )
            finally:
                current_request.reset(token)
            if response is not None:
                response.request_id = attribution.request_id
                response.attempt_id = attribution.attempt_id
                response.provider_id = attribution.provider_id
                response.provider_model = attribution.model
                response.candidate_tools = attribution.candidate_tools
                response.sent_tools = attribution.sent_tools
            return response

        await self._flush_pending_response()
        visible = self._project_context(contexts) if self._project_context else contexts
        sanitized_input = self._float_temporary_parts_to_tail(visible)
        prev_attempt_provider = getattr(self, "_attempt_provider", None)
        self._attempt_provider = active_provider
        try:
            payload["contexts"] = (
                self._sanitize_contexts_for_provider(
                    sanitized_input,
                    provider=active_provider,
                )
                if self._accepts_provider_kwarg(
                    self._sanitize_contexts_for_provider,
                    ToolLoopAgentRunner._sanitize_contexts_for_provider,
                )
                else self._sanitize_contexts_for_provider(sanitized_input)
            )
        finally:
            self._attempt_provider = prev_attempt_provider
        self._last_outbound_contexts = payload["contexts"]
        self._last_outbound_func_tool = payload.get("func_tool")
        raw_sys = payload.get("system_prompt")
        self._last_outbound_system_prompt = (
            raw_sys if isinstance(raw_sys, str) and raw_sys else None
        )
        if self._events.active:
            if completed := self._finish_message():
                await self._events.emit(completed)
        self._message_id = str(uuid.uuid4())
        self._message_parts.clear()
        self._message_indices.clear()
        self._message_content = None
        self._message_closed = False
        self._message_status = TurnStatus.COMPLETED
        started = time.monotonic()
        status = TurnStatus.FAILED
        final = None
        partial_usage = None
        error = None
        settled = False

        async def settle() -> None:
            nonlocal settled
            if settled:
                return
            settled = True
            self._message_status = status
            usage = (
                final.usage
                if final is not None and final.usage is not None
                else partial_usage
            )
            reported_error = error
            if final is not None and final.role == "err":
                reported_error = RuntimeErrorInfo(
                    code="provider_error", message=final.completion_text
                )
            if self._conversation_event_sink is not None:
                parts = []
                if final is not None:
                    self._sanitize_malformed_tool_calls(final)
                    if final.reasoning_content or final.reasoning_signature:
                        parts.append(
                            ThinkPart(
                                think=final.reasoning_content or "",
                                encrypted=final.reasoning_signature,
                            )
                        )
                    if final.completion_text:
                        parts.append(TextPart(text=final.completion_text))
                else:
                    parts = [
                        ThinkPart(think=part.text or "")
                        if isinstance(part, ReasoningOutput)
                        else TextPart(text=part.text or "")
                        for part in self._message_parts
                    ]
                message = AssistantMessageSegment(
                    content=parts or None,
                    tool_calls=final.to_openai_tool_calls_model() if final else [],
                )
                data = {
                    "message": message.model_dump(),
                    "status": status.value,
                    "provider_id": attribution.provider_id,
                    "model": attribution.model,
                }
                if usage is not None:
                    data["usage"] = {
                        "input_tokens": usage.input,
                        "cached_input_tokens": usage.input_cached,
                        "output_tokens": usage.output,
                    }
                if reported_error is not None:
                    data["error"] = {
                        "code": reported_error.code,
                        "message": reported_error.message,
                    }
                self._pending_assistant_event = AgentResponse(
                    "message.appended", data, request_id
                )
                if status != TurnStatus.COMPLETED:
                    await self._flush_pending_response()
            if self._events.active:
                await self._events.emit(
                    RequestFinished(
                        request_id=request_id,
                        status=status,
                        usage=RuntimeTokenUsage(
                            input_tokens=usage.input,
                            output_tokens=usage.output,
                            cached_input_tokens=usage.input_cached,
                        )
                        if usage is not None
                        else None,
                        error=reported_error,
                        duration_ms=(time.monotonic() - started) * 1000,
                    )
                )

        try:
            raw_effective_streaming = (
                active_provider.should_use_streaming(streaming)
                if hasattr(active_provider, "should_use_streaming")
                else streaming
            )
            effective_streaming = (
                raw_effective_streaming
                if isinstance(raw_effective_streaming, bool)
                else streaming
            )
            if self._events.active:
                await self._events.emit(
                    RequestStarted(
                        request_id=request_id,
                        provider_id=attribution.provider_id,
                        model=attribution.model,
                        streaming=effective_streaming,
                    )
                )
            if self._is_stop_requested():
                status = TurnStatus.CANCELLED
                return
            if self._steering_signal.is_set():
                raise _ModelInterruptedBySteering
            if effective_streaming:
                first_chunk_timeout, stall_timeout = (
                    self._resolve_stream_chunk_timeouts(active_provider)
                )
                received_chunk = False
                stream = iterate_in_task(active_provider.text_chat_stream(**payload))
                try:
                    while True:
                        chunk_timeout = (
                            stall_timeout if received_chunk else first_chunk_timeout
                        )
                        try:
                            response = await receive(
                                anext(stream), timeout=chunk_timeout
                            )
                        except StopAsyncIteration:
                            break
                        except _OperationTimeoutError as exc:
                            phase = "next chunk" if received_chunk else "first chunk"
                            logger.warning(
                                "Model stream timed out waiting for %s after %gs "
                                "(provider=%s, model=%s)",
                                phase,
                                chunk_timeout,
                                attribution.provider_id,
                                attribution.model,
                            )
                            raise TimeoutError(
                                f"Model stream timed out waiting for {phase} after "
                                f"{chunk_timeout:g}s"
                            ) from exc
                        if response is None:
                            status = TurnStatus.CANCELLED
                            break
                        received_chunk = True
                        if response.usage is not None:
                            partial_usage = response.usage
                        if not response.is_chunk:
                            final = response
                            status = (
                                TurnStatus.FAILED
                                if response.role == "err"
                                else TurnStatus.COMPLETED
                            )
                            await settle()
                        yield response
                finally:
                    await self._close_executor(stream)
            else:
                response = await receive(active_provider.text_chat(**payload))
                if response is not None:
                    final = response
                    status = (
                        TurnStatus.FAILED
                        if response.role == "err"
                        else TurnStatus.COMPLETED
                    )
                    await settle()
                    yield response
                else:
                    status = TurnStatus.CANCELLED
        except (asyncio.CancelledError, GeneratorExit, _ModelInterruptedBySteering):
            if not settled:
                status = TurnStatus.CANCELLED
            raise
        except Exception as exc:
            error = RuntimeErrorInfo(code=type(exc).__name__, message=str(exc))
            raise
        finally:
            await settle()

    def _model_arguments(
        self,
        active_provider: Provider,
        func_tool: ToolSet | None,
        *,
        include_model: bool = True,
    ) -> dict[str, T.Any]:
        """Keep the route, model and session aligned for every request and tool re-query."""
        payload: dict[str, T.Any] = {
            "func_tool": func_tool,
            "session_id": self.req.session_id,
            "conversation_id": (
                self.req.conversation.cid if self.req.conversation else None
            ),
            "extra_user_content_parts": self.req.extra_user_content_parts,  # list[ContentPart]
            "abort_signal": self._abort_signal,
            "request_max_retries": self.request_max_retries,
        }
        if getattr(active_provider, "_accepts_prompt_cache_persona_id", False):
            persona_id = None
            ctx_obj = getattr(self.run_context, "context", None)
            event_obj = getattr(ctx_obj, "event", None)
            if event_obj is not None and hasattr(event_obj, "get_extra"):
                persona_id = event_obj.get_extra("_trace_persona_id")
            if not persona_id and self.req.conversation is not None:
                persona_id = getattr(self.req.conversation, "persona_id", None)
            if isinstance(persona_id, str) and persona_id:
                payload["persona_id"] = persona_id
        if include_model and active_provider is self._configured_provider:
            # A successful fallback may own later steps of this same turn.
            payload["model"] = self.req.model
        return payload

    async def _iter_llm_responses(
        self,
        *,
        include_model: bool = True,
        provider: Provider | None = None,
    ) -> T.AsyncGenerator[LLMResponse, None]:
        """Yields chunks *and* a final LLMResponse."""
        active_provider = self._resolve_active_provider(provider)
        prev_attempt_provider = getattr(self, "_attempt_provider", None)
        self._attempt_provider = active_provider
        try:
            func_tool = (
                self._func_tool_for_provider(provider=active_provider)
                if self._accepts_provider_kwarg(
                    self._func_tool_for_provider,
                    ToolLoopAgentRunner._func_tool_for_provider,
                )
                else self._func_tool_for_provider()
            )
            payload = self._model_arguments(
                active_provider, func_tool, include_model=include_model
            )
            recorded_kwargs: dict[str, T.Any] = {
                "contexts": self.run_context.messages,
                "streaming": self.streaming,
            }
            if self._accepts_provider_kwarg(
                self._recorded_responses,
                ToolLoopAgentRunner._recorded_responses,
            ):
                recorded_kwargs["provider"] = active_provider
            async with aclosing(
                self._recorded_responses(payload, **recorded_kwargs)
            ) as responses:
                async for response in responses:
                    yield response
        finally:
            self._attempt_provider = prev_attempt_provider

    def _deduplicate_provider_candidates(self) -> list[Provider]:
        """Build an order-preserving deduplicated provider fallback chain."""
        candidates: list[Provider] = []
        seen_ids: set[str] = set()
        seen_objs: set[int] = set()
        for candidate in (self.provider, *self.fallback_providers):
            if candidate is None:
                continue
            raw_id = candidate.provider_config.get("id")
            candidate_key = raw_id.strip() if isinstance(raw_id, str) else ""
            if candidate_key:
                if candidate_key in seen_ids:
                    continue
                seen_ids.add(candidate_key)
            else:
                obj_id = id(candidate)
                if obj_id in seen_objs:
                    continue
                seen_objs.add(obj_id)
            candidates.append(candidate)
        return candidates

    async def _iter_llm_responses_with_fallback(
        self,
        *,
        allow_overflow_retry: bool = False,
    ) -> T.AsyncGenerator[LLMResponse, None]:
        """Wrap _iter_llm_responses with provider fallback handling."""
        if not self.run_context.messages:
            logger.warning(
                "Skipping LLM request because no messages remain after agent/request "
                "hooks and context processing."
            )
            yield LLMResponse(
                role="err",
                completion_text="No messages remain for the LLM request.",
            )
            return

        initial_provider = self.provider
        event = getattr(self.run_context.context, "event", None)

        def delivery_started() -> bool:
            return bool(getattr(event, "_has_send_oper", False)) or any(
                attempt.state in {"unknown", "cancelled", "returned"}
                for attempt in getattr(event, "delivery_attempts", ())
            )

        if self._is_stop_requested():
            return
        candidates = self._deduplicate_provider_candidates()
        health_tracker = self._provider_health_tracker
        candidates, probed_provider_ids = health_tracker.demote_cooled_down(candidates)
        total_candidates = len(candidates)
        last_exception: Exception | None = None
        last_err_response: LLMResponse | None = None
        prev_candidate_id = (
            candidates[0].provider_config.get("id", "<unknown>")
            if candidates
            else "<unknown>"
        )

        async def wait_before_retry(delay: float) -> None:
            if (
                budget.deadline is not None
                and time.monotonic() + delay >= budget.deadline
            ):
                raise TimeoutError("Provider request deadline reached")
            await self._await_or_stop(asyncio.sleep(delay), interrupt_for_steering=True)

        for idx, candidate in enumerate(candidates):
            if self._is_stop_requested():
                return
            candidate_id = candidate.provider_config.get("id", "<unknown>")
            is_last_candidate = idx == total_candidates - 1
            if idx > 0:
                logger.warning(
                    "Switched from %s to fallback chat provider: %s",
                    prev_candidate_id,
                    candidate_id,
                )
            prev_candidate_id = candidate_id
            candidate_emitted_stream = False
            recorded_success = False
            probe_settled = False
            budget = RequestBudget()
            try:
                retrying = AsyncRetrying(
                    sleep=wait_before_retry,
                    retry=retry_if_exception_type(EmptyModelOutputError),
                    stop=stop_after_attempt(self.EMPTY_OUTPUT_RETRY_ATTEMPTS),
                    wait=wait_exponential(
                        multiplier=1,
                        min=self.EMPTY_OUTPUT_RETRY_WAIT_MIN_S,
                        max=self.EMPTY_OUTPUT_RETRY_WAIT_MAX_S,
                    ),
                    reraise=True,
                )

                async for attempt in retrying:
                    if self._is_stop_requested():
                        return
                    with attempt:
                        try:
                            prev_attempt_provider = getattr(
                                self, "_attempt_provider", None
                            )
                            self._attempt_provider = candidate
                            self._attempt_budget = budget
                            try:
                                iter_kwargs: dict[str, T.Any] = {
                                    "include_model": idx == 0
                                }
                                if self._accepts_provider_kwarg(
                                    self._iter_llm_responses,
                                    ToolLoopAgentRunner._iter_llm_responses,
                                ):
                                    iter_kwargs["provider"] = candidate
                                async with aclosing(
                                    self._iter_llm_responses(**iter_kwargs)
                                ) as responses:
                                    async for resp in responses:
                                        if resp.is_chunk:
                                            self.provider = candidate
                                            # A reasoning-only delta can still be followed
                                            # by a clean failover before visible output.
                                            candidate_emitted_stream |= bool(
                                                resp.completion_text
                                                or (
                                                    resp.result_chain
                                                    and resp.result_chain.chain
                                                )
                                                or resp.tools_call_name
                                            )
                                            if (
                                                candidate_emitted_stream
                                                and not recorded_success
                                            ):
                                                health_tracker.record_success(candidate)
                                                recorded_success = True
                                                probe_settled = True
                                            yield resp
                                            continue

                                        if resp.role == "err" and not (
                                            candidate_emitted_stream
                                            or delivery_started()
                                        ):
                                            if (
                                                allow_overflow_retry
                                                and _is_context_overflow_error(
                                                    message=resp.completion_text
                                                )
                                            ):
                                                logger.warning(
                                                    "Chat Model %s returned context-overflow error; "
                                                    "triggering emergency compaction retry.",
                                                    candidate_id,
                                                )
                                                raise _ContextOverflowRetry(
                                                    resp.completion_text or ""
                                                )
                                            if not is_last_candidate:
                                                last_err_response = resp
                                                logger.warning(
                                                    "Chat Model %s returns error response, trying fallback to next provider.",
                                                    candidate_id,
                                                )
                                                break

                                        if resp.role != "err":
                                            self.provider = candidate
                                            if not recorded_success:
                                                health_tracker.record_success(candidate)
                                                recorded_success = True
                                                probe_settled = True
                                        self._sanitize_malformed_tool_calls(resp)
                                        yield resp
                                        return

                                if candidate_emitted_stream:
                                    raise RuntimeError(
                                        "Stream ended without a final response"
                                    )
                            finally:
                                self._attempt_provider = prev_attempt_provider
                                self._attempt_budget = None
                        except EmptyModelOutputError as exc:
                            if bool(getattr(event, "_has_send_oper", False)):
                                logger.info(
                                    "Chat Model %s returned empty output after a direct send operation; completing turn without retry.",
                                    candidate_id,
                                )
                                yield LLMResponse(role="assistant", completion_text="")
                                return
                            if candidate_emitted_stream or delivery_started():
                                # Do not pass a replayable empty-output error to Tenacity.
                                raise RuntimeError(
                                    "Output interrupted after delivery began"
                                ) from exc
                            if budget.exhausted:
                                raise RuntimeError(
                                    "Provider request retry budget exhausted"
                                ) from exc
                            logger.warning(
                                "Chat Model %s returned empty output on attempt %s/%s.",
                                candidate_id,
                                attempt.retry_state.attempt_number,
                                self.EMPTY_OUTPUT_RETRY_ATTEMPTS,
                            )
                            raise
                    if self._is_stop_requested():
                        return
            except (_ModelInterruptedBySteering, _ContextOverflowRetry):
                self.provider = initial_provider
                raise
            except ConversationPersistenceError:
                raise
            except Exception as exc:  # noqa: BLE001
                if candidate_emitted_stream or delivery_started():
                    logger.warning(
                        "Model stream interrupted after output began (provider=%s, error=%s)",
                        candidate_id,
                        type(exc).__name__,
                    )
                    yield LLMResponse(
                        role="err", completion_text="Model response interrupted."
                    )
                    return
                if allow_overflow_retry and _is_context_overflow_error(exc):
                    self.provider = candidates[0]
                    logger.warning(
                        "Chat Model %s raised context-overflow error (%s); "
                        "triggering emergency compaction retry.",
                        candidate_id,
                        type(exc).__name__,
                    )
                    raise _ContextOverflowRetry(str(exc)) from exc
                if health_tracker.record_failure(candidate, exc) > 0:
                    probe_settled = True
                last_exception = exc
                logger.warning(
                    "Chat model request failed (provider=%s, error=%s)",
                    candidate_id,
                    type(exc).__name__,
                )
                continue
            finally:
                if not probe_settled and id(candidate) in probed_provider_ids:
                    health_tracker.release_probe(candidate)

        if last_err_response:
            yield last_err_response
            return
        if last_exception:
            yield LLMResponse(
                role="err",
                completion_text=f"All chat models failed ({type(last_exception).__name__}).",
            )
            return
        yield LLMResponse(
            role="err",
            completion_text="All available chat models are unavailable.",
        )

    @classmethod
    def _is_turn_opening_user_message(cls, item: T.Any) -> bool:
        """Return True for a persisted user message that opens a turn."""
        if isinstance(item, Message):
            return (
                item.role == "user"
                and not item._turn_continuation
                and not item._no_save
            )
        if isinstance(item, dict):
            return (
                item.get("role") == "user"
                and not item.get("_turn_continuation")
                and not item.get("_no_save")
            )
        return False

    @classmethod
    def _should_float_temp_part(cls, part: T.Any) -> bool:
        """Return False for one-shot transient reminders that expire once consumed."""
        if isinstance(part, ContentPart):
            if getattr(part, "_float_in_tool_loop", True) is False:
                return False
            if (
                isinstance(part, TextPart)
                and part.text == cls.STEERING_ADJUSTMENT_REMINDER
            ):
                return False
            return True
        if isinstance(part, dict):
            if part.get("_float_in_tool_loop") is False:
                return False
            if (
                part.get("type") == "text"
                and part.get("text") == cls.STEERING_ADJUSTMENT_REMINDER
            ):
                return False
            return True
        return True

    @classmethod
    def _is_steering_follow_up_message(cls, item: T.Any) -> bool:
        """Return True when a tail user message carries a new user steering follow-up."""
        if isinstance(item, Message):
            if item.role != "user" or item._no_save:
                return False
            content = item.content
            is_continuation = bool(item._turn_continuation)
        elif isinstance(item, dict):
            if item.get("role") != "user" or item.get("_no_save"):
                return False
            content = item.get("content")
            is_continuation = bool(item.get("_turn_continuation"))
        else:
            return False

        max_steps_text = cls.MAX_STEPS_REACHED_PROMPT.strip()
        if isinstance(content, str):
            stripped = content.strip()
            if not stripped:
                return False
            if cls.STEERING_ADJUSTMENT_REMINDER in content:
                return True
            return (
                is_continuation
                and stripped != max_steps_text
                and not stripped.startswith("[Image from tool ")
            )

        if not isinstance(content, list):
            return False

        has_user_follow_up_text = False
        for part in content:
            if isinstance(part, TextPart):
                if part.text == cls.STEERING_ADJUSTMENT_REMINDER:
                    return True
                if not getattr(part, "_no_save", False):
                    stripped = part.text.strip()
                    if (
                        stripped
                        and stripped != max_steps_text
                        and not stripped.startswith("[Image from tool ")
                    ):
                        has_user_follow_up_text = True
            elif isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text")
                if isinstance(text, str):
                    if text == cls.STEERING_ADJUSTMENT_REMINDER:
                        return True
                    if not part.get("_no_save"):
                        stripped = text.strip()
                        if (
                            stripped
                            and stripped != max_steps_text
                            and not stripped.startswith("[Image from tool ")
                        ):
                            has_user_follow_up_text = True

        return is_continuation and has_user_follow_up_text

    @classmethod
    def _wrap_floated_parts(
        cls,
        floated_parts: list[T.Any],
        *,
        as_dicts: bool,
        has_steering_follow_up: bool = False,
    ) -> list[T.Any]:
        """Wrap floated temporary parts in a paired same-turn carryover envelope.

        Preserves multimodal parts (e.g. ``ImageURLPart``, ``AudioURLPart``)
        intact between the opening and closing ``_no_save`` text delimiters.
        """
        open_text = (
            cls._FLOATED_TEMP_CONTEXT_OPEN_WITH_STEERING
            if has_steering_follow_up
            else cls._FLOATED_TEMP_CONTEXT_OPEN
        )
        if as_dicts:
            open_part: dict[str, T.Any] = {
                "type": "text",
                "text": open_text,
                "_no_save": True,
            }
            close_part: dict[str, T.Any] = {
                "type": "text",
                "text": cls._FLOATED_TEMP_CONTEXT_CLOSE,
                "_no_save": True,
            }
            normalized_dicts: list[T.Any] = []
            for part in floated_parts:
                if isinstance(part, ContentPart):
                    normalized_dicts.append(part.model_dump_for_context())
                elif isinstance(part, dict):
                    part_copy = {
                        k: v for k, v in part.items() if k != "_float_in_tool_loop"
                    }
                    part_copy["_no_save"] = True
                    normalized_dicts.append(part_copy)
                else:
                    normalized_dicts.append(part)
            return [open_part, *normalized_dicts, close_part]

        open_msg_part = TextPart(text=open_text).mark_as_temp()
        close_msg_part = TextPart(text=cls._FLOATED_TEMP_CONTEXT_CLOSE).mark_as_temp()
        normalized_parts: list[T.Any] = [
            ContentPart.model_validate(part) if isinstance(part, dict) else part
            for part in floated_parts
        ]
        return [open_msg_part, *normalized_parts, close_msg_part]

    @classmethod
    def _float_temporary_parts_to_tail(
        cls,
        contexts: list[Message] | list[dict[str, T.Any]],
    ) -> list[Message] | list[dict[str, T.Any]]:
        """Isolate active-turn temporary user parts at the message tail for tool loops.

        During multi-step tool turns (R2..Rn), temporary ``_no_save`` parts attached
        to earlier user messages in the active turn sit between the persisted user
        prompt and the subsequent tool call/result chain. Because those parts are
        stripped when the next turn reloads history, leaving them mid-prefix
        invalidates the entire post-user KV-cache prefix. Floating them to the tail
        inside a paired carryover envelope keeps the persisted prefix byte-identical
        between R2..Rn and Turn T+1 while making clear to the model that the
        carried-over metadata is not a new user message or @mention.

        Args:
            contexts: Outgoing messages for a single provider request.

        Returns:
            Either ``contexts`` unchanged when no floating is needed, or a shallow
            projected list with active-turn temporary user parts relocated to the
            tail inside the carryover envelope.
        """
        if len(contexts) < 2:
            return contexts

        last_tool_or_assistant = -1
        for idx in range(len(contexts) - 1, -1, -1):
            item = contexts[idx]
            role = item.role if isinstance(item, Message) else item.get("role")
            if role in ("assistant", "tool"):
                last_tool_or_assistant = idx
                break
        if last_tool_or_assistant <= 0:
            return contexts

        turn_start_idx = -1
        for idx in range(len(contexts) - 1, -1, -1):
            if cls._is_turn_opening_user_message(contexts[idx]):
                turn_start_idx = idx
                break
        if turn_start_idx < 0 or turn_start_idx >= last_tool_or_assistant:
            return contexts

        floated_parts: list[T.Any] = []
        projected: list[T.Any] = []
        changed = False
        uses_dicts = any(isinstance(item, dict) for item in contexts)

        for idx, item in enumerate(contexts):
            if turn_start_idx <= idx < last_tool_or_assistant:
                if (
                    isinstance(item, Message)
                    and item.role == "user"
                    and not item._no_save
                    and isinstance(item.content, list)
                ):
                    kept = [
                        p for p in item.content if not getattr(p, "_no_save", False)
                    ]
                    temp = [p for p in item.content if getattr(p, "_no_save", False)]
                    if kept and temp:
                        cloned = item.model_copy(update={"content": kept})
                        cloned._no_save = item._no_save
                        cloned._turn_continuation = item._turn_continuation
                        projected.append(cloned)
                        floated_parts.extend(
                            p for p in temp if cls._should_float_temp_part(p)
                        )
                        changed = True
                        continue
                elif (
                    isinstance(item, dict)
                    and item.get("role") == "user"
                    and not item.get("_no_save")
                    and isinstance(item.get("content"), list)
                ):
                    parts = item["content"]
                    kept = [
                        p
                        for p in parts
                        if not (
                            p.get("_no_save")
                            if isinstance(p, dict)
                            else getattr(p, "_no_save", False)
                        )
                    ]
                    temp = [
                        p
                        for p in parts
                        if (
                            p.get("_no_save")
                            if isinstance(p, dict)
                            else getattr(p, "_no_save", False)
                        )
                    ]
                    if kept and temp:
                        projected.append({**item, "content": kept})
                        floated_parts.extend(
                            p for p in temp if cls._should_float_temp_part(p)
                        )
                        changed = True
                        continue
            projected.append(item)

        if not changed:
            return contexts
        if not floated_parts:
            return projected

        tail = projected[-1]
        tail_is_steering = cls._is_steering_follow_up_message(tail)
        if isinstance(tail, Message) and tail.role == "user":
            wrapped = cls._wrap_floated_parts(
                floated_parts,
                as_dicts=False,
                has_steering_follow_up=tail_is_steering,
            )
            if isinstance(tail.content, list):
                merged_content = [*tail.content, *wrapped]
            elif isinstance(tail.content, str):
                merged_content = (
                    [TextPart(text=tail.content), *wrapped]
                    if tail.content
                    else list(wrapped)
                )
            else:
                merged_content = list(wrapped)
            cloned_tail = tail.model_copy(update={"content": merged_content})
            cloned_tail._no_save = tail._no_save
            cloned_tail._turn_continuation = tail._turn_continuation
            projected[-1] = cloned_tail
        elif isinstance(tail, dict) and tail.get("role") == "user":
            wrapped_dicts = cls._wrap_floated_parts(
                floated_parts,
                as_dicts=True,
                has_steering_follow_up=tail_is_steering,
            )
            tail_content = tail.get("content")
            if isinstance(tail_content, list):
                merged_dicts = [*tail_content, *wrapped_dicts]
            elif isinstance(tail_content, str):
                merged_dicts = (
                    [{"type": "text", "text": tail_content}, *wrapped_dicts]
                    if tail_content
                    else list(wrapped_dicts)
                )
            else:
                merged_dicts = list(wrapped_dicts)
            projected[-1] = {**tail, "content": merged_dicts}
        elif uses_dicts:
            projected.append(
                {
                    "role": "user",
                    "content": cls._wrap_floated_parts(floated_parts, as_dicts=True),
                    "_no_save": True,
                    "_turn_continuation": True,
                }
            )
        else:
            tail_msg = Message(
                role="user",
                content=cls._wrap_floated_parts(floated_parts, as_dicts=False),
            )
            tail_msg._no_save = True
            tail_msg._turn_continuation = True
            projected.append(tail_msg)

        return projected

    def _sanitize_contexts_for_provider(
        self,
        contexts: list[Message] | list[dict[str, T.Any]],
        *,
        provider: Provider | None = None,
    ) -> list[Message] | list[dict[str, T.Any]]:
        active_provider = self._resolve_active_provider(provider)
        modalities = active_provider.provider_config.get("modalities", None)
        if (
            not modalities
        ):  # Unconfigured (None or empty list) defaults to support all modalities
            return contexts
        sanitized_contexts, stats = sanitize_contexts_by_modalities(
            contexts,
            active_provider.provider_config.get("modalities", None),
        )
        log_context_sanitize_stats(stats)
        return sanitized_contexts

    def _exclude_inactive_tools(self, tool_set: ToolSet | None) -> ToolSet | None:
        """Exclude disabled tools without mutating the candidate set or wire schema for tripped tools."""
        if not tool_set or not isinstance(tool_set, ToolSet):
            return tool_set
        remaining = [tool for tool in tool_set.tools if getattr(tool, "active", True)]
        if len(remaining) == len(tool_set.tools):
            return tool_set
        if not remaining:
            return None
        filtered = ToolSet()
        filtered.tools.extend(remaining)
        return filtered

    def _func_tool_for_provider(
        self, *, provider: Provider | None = None
    ) -> ToolSet | None:
        tool_set = self.req.func_tool
        if not tool_set:
            return None
        active_provider = self._resolve_active_provider(provider)
        modalities = active_provider.provider_config.get("modalities", None)
        if isinstance(modalities, list) and modalities and "tool_use" not in modalities:
            logger.debug(
                "Provider %s does not support tool_use, clearing tools for request.",
                active_provider,
            )
            return None
        if self.tool_schema_mode in ("skills_like", "deferred_tool_search"):
            projection_key = tuple(
                (id(tool), tool.name, tool.description, getattr(tool, "active", True))
                for tool in tool_set.tools
            )
            if projection_key != self._tool_projection_key:
                self._tool_projection_key = projection_key
                self._light_tool_set = None
                self._deferred_tool_session = None
        if self.tool_schema_mode == "skills_like":
            if self._light_tool_set is None:
                self._light_tool_set = tool_set.get_light_tool_set()
            effective_tool_set: ToolSet | None = self._light_tool_set or None
        elif self.tool_schema_mode == "deferred_tool_search":
            if self._deferred_tool_session is None:
                self._deferred_tool_session = DeferredToolSession.from_tool_set(
                    tool_set,
                    pinned_names=self._deferred_pinned_tools,
                    max_pinned=self._deferred_pinned_limit,
                )
            effective_tool_set = self._deferred_tool_session.wire_tool_set or None
        else:
            effective_tool_set = tool_set
        # Keep tripped tools in the wire tool schema so the KV prompt cache
        # prefix stays byte-identical across the turn; circuit-breaker refusals
        # are enforced at tool dispatch time instead.
        return self._exclude_inactive_tools(effective_tool_set)

    def _simple_print_message_role(self, tag: str, messages: list):
        roles = [m.role for m in messages]
        n = len(roles)
        if n > 10:
            summary = ",".join(roles[:4]) + ",...," + ",".join(roles[-4:])
        else:
            summary = ",".join(roles)
        logger.debug(f"{tag} messages -> [{n}] {summary}")

    def follow_up(
        self,
        *,
        message_text: str,
        temp_text: str | None = None,
        message_id: str | None = None,
    ) -> FollowUpTicket | None:
        """Queue user input and interrupt any in-progress model generation.

        Args:
            message_text: Additional user input to append without modification.
            temp_text: Optional temporary reminder stored beside the input.
            message_id: Optional platform message identifier for pending discard.

        Returns:
            A consumption ticket, or None if the input cannot be accepted.
        """
        if self.done() or self._is_stop_requested():
            return None
        text = message_text or ""
        if not text.strip():
            return None
        normalized_message_id = str(message_id or "").strip() or None
        ticket = FollowUpTicket(
            seq=self._follow_up_seq,
            text=text,
            temp_text=temp_text,
            message_id=normalized_message_id,
        )
        self._follow_up_seq += 1
        self._pending_follow_ups.append(ticket)
        self._steering_signal.set()
        return ticket

    def discard_pending_follow_up(self, message_id: str) -> bool:
        """Remove unconsumed follow-ups matching ``message_id`` before model send.

        Args:
            message_id: Platform message identifier to remove from the pending queue.

        Returns:
            True if at least one pending follow-up was removed.
        """
        target = str(message_id or "").strip()
        if not target or not self._pending_follow_ups:
            return False
        kept: list[FollowUpTicket] = []
        removed = False
        for ticket in self._pending_follow_ups:
            if not ticket.committing and ticket.message_id == target:
                removed = True
                ticket.resolved.set()
            else:
                kept.append(ticket)
        if not removed:
            return False
        self._pending_follow_ups = kept
        if not self._pending_follow_ups:
            self._steering_signal.clear()
        return True

    async def _append_pending_follow_ups(self) -> None:
        """Persist queued steering inputs as one user message in the current turn."""
        if not self._pending_follow_ups:
            return
        follow_ups = [t for t in self._pending_follow_ups if not t.committing]
        if not follow_ups:
            return
        for ticket in follow_ups:
            ticket.committing = True
        content: list[TextPart] = []
        for index, ticket in enumerate(follow_ups):
            content.append(TextPart(text=("\n" if index else "") + ticket.text))
            if ticket.temp_text:
                content.append(TextPart(text=ticket.temp_text).mark_as_temp())
        content.append(TextPart(text=self.STEERING_ADJUSTMENT_REMINDER).mark_as_temp())
        message = Message(role="user", content=content)
        message._turn_continuation = True
        try:
            await self._append_context_messages([message])
        except BaseException:
            for ticket in follow_ups:
                ticket.committing = False
            raise
        # Keep inputs accepted while persistence was in flight, removing only committed tickets.
        committed_ids = {id(ticket) for ticket in follow_ups}
        self._pending_follow_ups = [
            ticket
            for ticket in self._pending_follow_ups
            if id(ticket) not in committed_ids
        ]
        if not self._pending_follow_ups:
            self._steering_signal.clear()
        for ticket in follow_ups:
            ticket.committing = False
            ticket.consumed = True
            ticket.resolved.set()

    def _resolve_unconsumed_follow_ups(self) -> None:
        if not self._pending_follow_ups:
            return
        follow_ups = self._pending_follow_ups
        self._pending_follow_ups = []
        self._steering_signal.clear()
        for ticket in follow_ups:
            ticket.resolved.set()

    def _track_tool_call_streak(
        self,
        tool_name: str,
        tool_args: dict[str, T.Any] | None,
    ) -> int:
        """Track consecutive tool calls with the same name and arguments.

        Args:
            tool_name: Name of the called tool.
            tool_args: Arguments passed to the tool.

        Returns:
            Number of consecutive calls with the same name and arguments.
        """
        normalized_args = {} if tool_args is None else tool_args
        if (
            tool_name == self._last_tool_name
            and normalized_args == self._last_tool_args
        ):
            self._same_tool_streak += 1
        else:
            self._last_tool_name = tool_name
            self._last_tool_args = copy.deepcopy(normalized_args)
            self._same_tool_streak = 1
        return self._same_tool_streak

    def _build_repeated_tool_call_guidance(self, tool_name: str, streak: int) -> str:
        if streak < self.REPEATED_TOOL_NOTICE_L1_THRESHOLD:
            return ""

        if streak >= self.REPEATED_TOOL_NOTICE_L3_THRESHOLD:
            return self.REPEATED_TOOL_NOTICE_L3_TEMPLATE.format(
                tool_name=tool_name,
                streak=streak,
            )

        if streak >= self.REPEATED_TOOL_NOTICE_L2_THRESHOLD:
            return self.REPEATED_TOOL_NOTICE_L2_TEMPLATE.format(
                tool_name=tool_name,
                streak=streak,
            )

        return self.REPEATED_TOOL_NOTICE_L1_TEMPLATE.format(
            tool_name=tool_name,
            streak=streak,
        )

    @staticmethod
    def _extract_structured_tool_payload(
        result: CallToolResult,
        inline_result: str,
    ) -> dict[str, T.Any] | None:
        """Extract a JSON object payload from ``CallToolResult`` when present."""
        if isinstance(result.structuredContent, dict):
            return result.structuredContent
        if not inline_result:
            return None
        stripped = inline_result.lstrip()
        if not stripped.startswith("{"):
            return None
        stripped = stripped.rstrip()
        if not stripped.endswith("}"):
            return None
        try:
            parsed = json.loads(stripped)
        except (TypeError, ValueError):
            return None
        return parsed if isinstance(parsed, dict) else None

    @classmethod
    def _classify_tool_result_failure(
        cls,
        result: CallToolResult,
        inline_result: str,
    ) -> tuple[bool, bool]:
        """Classify a tool result as ``(is_failure, immediate_trip)``."""
        payload = cls._extract_structured_tool_payload(result, inline_result)
        is_error = bool(getattr(result, "isError", False))
        if payload is None:
            return is_error, False

        status_raw = payload.get("status")
        status_lower = status_raw.strip().lower() if isinstance(status_raw, str) else ""
        error_value = payload.get("error")
        has_error_value = (
            bool(error_value.strip())
            if isinstance(error_value, str)
            else bool(error_value)
        )
        has_explicit_failure_flag = (
            is_error
            or payload.get("ok") is False
            or payload.get("success") is False
            or payload.get("accepted") is False
            or status_lower in cls._TOOL_FAILURE_STATUS_VALUES
        )
        has_explicit_success_flag = not has_explicit_failure_flag and (
            payload.get("ok") is True
            or payload.get("success") is True
            or payload.get("accepted") is True
            or status_lower in cls._TOOL_SUCCESS_STATUS_VALUES
        )

        non_retryable = (
            payload.get("retryable") is False
            or payload.get("retry_allowed") is False
            or (
                isinstance(error_value, dict)
                and (
                    error_value.get("retryable") is False
                    or error_value.get("retry_allowed") is False
                )
            )
        )
        if non_retryable and not has_explicit_success_flag:
            return True, True

        if has_explicit_failure_flag:
            return True, False

        if (
            not has_explicit_success_flag
            and has_error_value
            and not any(
                key in payload for key in ("data", "results", "items", "content")
            )
        ):
            return True, False

        return False, False

    def _record_tool_outcome(
        self,
        tool_name: str,
        *,
        failed: bool,
        immediate_trip: bool = False,
    ) -> str:
        """Update per-tool failure state and return a stop notice when tripped."""
        if not failed:
            self._tool_consecutive_failures.pop(tool_name, None)
            return ""

        failures = self._tool_consecutive_failures.get(tool_name, 0) + 1
        self._tool_consecutive_failures[tool_name] = failures
        if immediate_trip or failures >= self.TOOL_CIRCUIT_BREAKER_THRESHOLD:
            self._tripped_tools.add(tool_name)
            logger.warning(
                "Tool circuit breaker tripped for '%s' "
                "(consecutive_failures=%d, immediate=%s); "
                "blocking execution for the remainder of this turn (wire schema preserved for KV cache).",
                tool_name,
                failures,
                immediate_trip,
            )
            return self.TOOL_CIRCUIT_BREAKER_NOTICE_TEMPLATE.format(tool_name=tool_name)
        return ""

    def _sanitize_malformed_tool_calls(
        self,
        llm_resp: LLMResponse,
    ) -> None:
        """Normalize malformed tool call names.

        Args:
            llm_resp: The LLM response whose tool call lists should be sanitized.
        """
        llm_resp.tools_call_name = [
            self.MALFORMED_TOOL_NAME_PLACEHOLDER
            if tool_name is None or tool_name.strip() == ""
            else tool_name
            for tool_name in llm_resp.tools_call_name
        ]

    async def _flush_pending_response(self) -> None:
        """Save an unconsumed model response without adding it to future context."""
        event = self._pending_assistant_event
        if event is None:
            return
        event.data["message"]["_no_save"] = True
        try:
            await self._conversation_event_sink(event)
        except Exception as exc:
            raise ConversationPersistenceError(
                "Assistant response was not acknowledged"
            ) from exc
        self._pending_assistant_event = None

    async def _append_context_messages(
        self, messages: list[Message], *, record_response: bool = False
    ) -> None:
        """Append framework messages and stage only their new event payloads.

        Args:
            messages: New messages owned by the runner, in execution order.
            record_response: Attach the pending model outcome to its assistant message.
        """
        if self._conversation_event_sink is not None and not self._context_initialized:
            await self._conversation_event_sink(self._context_response())
            self._context_initialized = True
        self.run_context.messages.extend(messages)
        if self._conversation_event_sink is not None:
            data: dict[str, T.Any] = {
                "messages": dump_messages(
                    messages,
                    include_temporary=True,
                    include_cas_source=True,
                )
            }
            event = self._pending_assistant_event if record_response else None
            if event is not None:
                data["assistant"] = {
                    "event_id": event.event_id,
                    "metadata": {
                        key: value
                        for key, value in event.data.items()
                        if key != "message"
                    },
                }
            await self._conversation_event_sink(AgentResponse("context.appended", data))
            if event is not None:
                self._pending_assistant_event = None

    def _context_response(
        self, reason="legacy_replace", origin="unknown"
    ) -> AgentResponse:
        """Capture working context for the host's legacy mutation adapter.

        Args:
            reason: Why context may have changed, including compaction.
            origin: Source of the mutation; custom or unobserved changes stay unknown.

        Returns:
            A runtime snapshot; the host stages immutable context events from it.
        """
        return AgentResponse(
            "context.updated",
            {
                "messages": dump_messages(
                    [
                        m
                        for i, m in enumerate(self.run_context.messages)
                        if not (i == 0 and m.role == "system") and not m._no_save
                    ],
                    include_temporary=False,
                    include_cas_source=True,
                ),
                "reason": reason,
                "origin": origin,
            },
        )

    def _finish_message(
        self, status: TurnStatus | None = None
    ) -> MessageCompleted | None:
        """Close the current message once at a request, tool or step boundary.

        Args:
            status: Optional override for failure or user interruption.

        Returns:
            A complete message, or None when there is no open output to publish.
        """
        if self._message_closed or (
            not self._message_parts and self._message_content is None
        ):
            return None
        self._message_closed = True
        return MessageCompleted(
            message_id=self._message_id,
            content=self._message_content
            if self._message_content is not None
            else tuple(self._message_parts),
            status=status or self._message_status,
        )

    @override
    async def step(self) -> T.AsyncGenerator[RunnerEventPayload, None]:
        """Route durable records to the writer and publish native runtime events.

        Yields:
            Standard payloads after provider processing and existing hooks.
        """
        self._message_id = str(uuid.uuid4())
        self._message_parts: list[PlainOutput | ReasoningOutput] = []
        self._message_content: tuple[OutputComponent, ...] | None = None
        self._message_indices: dict[str, int] = {}
        self._message_closed = False
        self._message_status = TurnStatus.COMPLETED
        if self._conversation_event_sink is not None and not self._context_initialized:
            await self._conversation_event_sink(self._context_response())
            self._context_initialized = True
        async with aclosing(self._events.run(self._native_step())) as responses:
            async for response in responses:
                if isinstance(response, AgentResponse):
                    if self._conversation_event_sink is not None:
                        await self._conversation_event_sink(response)
                else:
                    yield response
            if completed := self._finish_message():
                yield completed

    async def _native_step(
        self,
    ) -> T.AsyncGenerator[RunnerEventPayload | AgentResponse, None]:
        """Run one complete step and notify every execution exit."""
        if self._done_hook_called:
            return
        completed = False
        try:
            try:
                if self.state == AgentState.IDLE:
                    await self.agent_hooks.on_agent_begin(self.run_context)
            except Exception as e:
                logger.error("Agent start hook failed (%s)", type(e).__name__)
            if self._step_budget_max is not None:
                self._step_budget_used += 1
            while True:
                try:
                    async with aclosing(self._step()) as responses:
                        async for response in responses:
                            yield response
                    break
                except _ModelInterruptedBySteering:
                    if message := self._finish_message():
                        yield message
            completed = True
        except (asyncio.CancelledError, GeneratorExit):
            self.run_context.run_end_reason = "cancelled"
            raise
        except Exception as e:
            self.run_context.run_end_reason = "error"
            self.run_context.run_error = f"{type(e).__name__}: {e}"
            raise
        finally:
            if not completed or self.done():
                await self._finish_run()

    def _has_outbound_context_projection(self) -> bool:
        """Return True when an outbound hook transforms contexts at the wire boundary."""
        if self._project_context is not None:
            return True
        inst_dict = self.__dict__
        return (
            "_recorded_responses" in inst_dict
            or "_sanitize_contexts_for_provider" in inst_dict
        )

    def _estimate_tool_schema_tokens(self, func_tool: ToolSet | None) -> int:
        """Estimate token overhead for a tool schema set using a single-entry cache."""
        if func_tool is None or func_tool.empty():
            return 0
        try:
            schema_json = json.dumps(func_tool.openai_schema(), ensure_ascii=False)
            if self._cached_tool_overhead_key != schema_json:
                self._cached_tool_overhead_tokens = (
                    self._tool_result_token_counter._estimate_tokens(schema_json)
                )
                self._cached_tool_overhead_key = schema_json
            return self._cached_tool_overhead_tokens
        except (TypeError, ValueError, OverflowError):
            logger.debug("Unable to estimate the current tool schema size.")
            return 0

    @staticmethod
    def _contexts_include_system_message(
        contexts: list[Message] | list[dict[str, T.Any]],
    ) -> bool:
        for msg in contexts:
            role = (
                msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
            )
            if role == "system":
                return True
        return False

    def _should_warn_suspect_usage(self) -> bool:
        """Rate-limit suspect token-usage warnings per provider and session."""
        provider_cfg = getattr(self.provider, "provider_config", None)
        provider_id = (
            str(provider_cfg.get("id", "")) if isinstance(provider_cfg, dict) else ""
        )
        conv = getattr(self.req, "conversation", None)
        session_key = str(
            getattr(conv, "cid", None) or getattr(self.req, "session_id", None) or ""
        )
        key = (provider_id, session_key)
        now = time.monotonic()
        cache = ToolLoopAgentRunner._suspect_usage_warn_at
        last_warn_at = cache.get(key)
        if (
            last_warn_at is not None
            and now - last_warn_at < self.SUSPECT_USAGE_WARN_INTERVAL_S
        ):
            return False
        if key in cache:
            del cache[key]
        elif len(cache) >= self.SUSPECT_USAGE_WARN_CACHE_MAX:
            cutoff = now - self.SUSPECT_USAGE_WARN_INTERVAL_S
            expired = [k for k, ts in cache.items() if ts <= cutoff]
            for k in expired:
                del cache[k]
            if len(cache) >= self.SUSPECT_USAGE_WARN_CACHE_MAX:
                cache.pop(next(iter(cache)), None)
        cache[key] = now
        return True

    async def _step(self) -> T.AsyncGenerator[RunnerEventPayload | AgentResponse, None]:
        """Process a single step of the agent.
        This method should return the result of the step.
        """
        if not self.req:
            raise ValueError("Request is not set. Please call reset() first.")

        # 开始处理，转换到运行状态
        self._transition_state(AgentState.RUNNING)
        llm_resp_result = None

        if self._is_stop_requested():
            await self._finalize_aborted_step()
            return
        await self._append_pending_follow_ups()

        # Keep summary compressor aligned with the exact active wire tools
        # (including deferred/light tool sets) and measure schema token overhead.
        wire_tools = self._func_tool_for_provider()
        if isinstance(
            self.request_context_manager.compressor, LLMSummaryCompressor
        ) and (
            self.llm_compress_provider is None
            or self.llm_compress_provider is self.provider
        ):
            self.request_context_manager.compressor.func_tool = wire_tools
        tool_overhead = self._estimate_tool_schema_tokens(wire_tools)
        self.request_context_manager.extra_overhead_tokens = tool_overhead
        self.request_context_manager.allow_underreport_guard = (
            not self._has_outbound_context_projection()
        )

        # Process request-time context before sending it to the provider.
        token_usage = self.req.conversation.token_usage if self.req.conversation else 0
        self._simple_print_message_role("[BefCompact]", self.run_context.messages)
        previous_messages = self.run_context.messages
        context_revision = self.request_context_manager.revision
        processed_messages = await self._await_or_stop(
            self.request_context_manager.process(
                self.run_context.messages,
                trusted_token_usage=token_usage,
            )
        )
        if processed_messages is None:
            await self._finalize_aborted_step()
            return
        self.run_context.messages = processed_messages
        compacted_before_call = (
            processed_messages is not previous_messages
            or self.request_context_manager.revision != context_revision
        )
        if compacted_before_call:
            self._last_reported_input_tokens = None
            self._last_effective_input_tokens = None
            self._last_outbound_local_est = None
            self._pending_appended_tokens = 0
            if self._conversation_event_sink is not None:
                yield self._context_response(reason="compaction", origin="system")
        self._simple_print_message_role("[AftCompact]", self.run_context.messages)

        primary_provider = self.provider
        for overflow_attempt in range(2):
            self._last_outbound_contexts = None
            self._last_outbound_func_tool = self._UNSET_OUTBOUND_TOOL
            self._last_outbound_system_prompt = None
            try:
                async with aclosing(
                    self._iter_llm_responses_with_fallback(
                        allow_overflow_retry=overflow_attempt == 0
                    )
                ) as responses:
                    async for llm_response in responses:
                        if llm_response.is_chunk:
                            if self.stats.time_to_first_token == 0:
                                self.stats.time_to_first_token = (
                                    time.time() - self.stats.start_time
                                )

                            content = []
                            if llm_response.reasoning_content:
                                content.append(
                                    ReasoningOutput(text=llm_response.reasoning_content)
                                )
                            if llm_response.result_chain:
                                content.extend(
                                    content_from_chain(llm_response.result_chain)
                                )
                            elif llm_response.completion_text:
                                content.append(
                                    PlainOutput(text=llm_response.completion_text)
                                )
                            for reasoning in (True, False):
                                text = "".join(
                                    part.text or ""
                                    for part in content
                                    if isinstance(
                                        part,
                                        ReasoningOutput if reasoning else PlainOutput,
                                    )
                                )
                                if not text or self._message_closed:
                                    continue
                                key = "reasoning" if reasoning else "plain"
                                if key not in self._message_indices:
                                    self._message_indices[key] = len(
                                        self._message_parts
                                    )
                                    self._message_parts.append(
                                        ReasoningOutput(text="")
                                        if reasoning
                                        else PlainOutput(text="")
                                    )
                                index = self._message_indices[key]
                                accumulated = (
                                    self._message_parts[index].text or ""
                                ) + text
                                self._message_parts[index] = (
                                    ReasoningOutput(text=accumulated)
                                    if reasoning
                                    else PlainOutput(text=accumulated)
                                )
                                event_type = ReasoningDelta if reasoning else TextDelta
                                yield event_type(
                                    message_id=self._message_id,
                                    part_index=index,
                                    text=text,
                                )
                            if self._is_stop_requested():
                                break
                            continue
                        llm_resp_result = llm_response

                        # Chunk responses have already continued above. A missing usage report
                        # means the latest context occupancy is unknown.
                        self.stats.current_context_tokens = 0
                        if llm_response.usage:
                            # Keep cumulative usage for billing and expose the latest request
                            # input separately for context-window occupancy displays.
                            self.stats.token_usage += llm_response.usage
                            reported_input = llm_response.usage.input
                            reported_context = (
                                llm_response.context_token_usage
                                if llm_response.context_token_usage is not None
                                else llm_response.usage.total
                            )
                            outbound_contexts = self._last_outbound_contexts
                            effective_contexts = (
                                outbound_contexts
                                if outbound_contexts is not None
                                else self.run_context.messages
                            )
                            if (
                                self._last_outbound_func_tool
                                is self._UNSET_OUTBOUND_TOOL
                            ):
                                effective_tool_overhead = tool_overhead
                            else:
                                effective_tool_overhead = (
                                    self._estimate_tool_schema_tokens(
                                        self._last_outbound_func_tool
                                    )
                                )
                            if (
                                self._last_outbound_system_prompt
                                and not self._contexts_include_system_message(
                                    effective_contexts
                                )
                            ):
                                effective_tool_overhead += (
                                    self._tool_result_token_counter._estimate_tokens(
                                        self._last_outbound_system_prompt
                                    )
                                )
                            if hasattr(
                                self._tool_result_token_counter,
                                "estimate_usage_bounds",
                            ):
                                (
                                    local_est,
                                    underreport_floor,
                                    substantial_local,
                                ) = self._tool_result_token_counter.estimate_usage_bounds(
                                    effective_contexts,
                                    extra_overhead_tokens=effective_tool_overhead,
                                )
                            else:
                                local_est = (
                                    self._tool_result_token_counter.count_tokens(
                                        effective_contexts,
                                        extra_overhead_tokens=effective_tool_overhead,
                                    )
                                )
                                underreport_floor = int(local_est * 0.30)
                                substantial_local = local_est >= 2048
                            self._last_outbound_contexts = None
                            self._last_outbound_func_tool = self._UNSET_OUTBOUND_TOOL
                            self._last_outbound_system_prompt = None
                            has_generated_output = bool(
                                (llm_response.completion_text or "").strip()
                                or (llm_response.reasoning_content or "").strip()
                                or llm_response.tools_call_name
                            )
                            zero_output_suspect = (
                                has_generated_output and llm_response.usage.output == 0
                            )
                            outbound_shrank = (
                                self._last_outbound_local_est is not None
                                and local_est < self._last_outbound_local_est
                            )
                            non_monotonic_suspect = (
                                not outbound_shrank
                                and self._last_reported_input_tokens is not None
                                and self._pending_appended_tokens >= 256
                                and reported_input <= self._last_reported_input_tokens
                            )
                            underreport_suspect = (
                                substantial_local
                                and local_est >= 2048
                                and reported_context < underreport_floor
                            )
                            if (
                                zero_output_suspect
                                or non_monotonic_suspect
                                or underreport_suspect
                            ):
                                monotonic_floor = (
                                    (
                                        max(
                                            self._last_reported_input_tokens,
                                            self._last_effective_input_tokens or 0,
                                        )
                                        + self._pending_appended_tokens
                                    )
                                    if non_monotonic_suspect
                                    and self._last_reported_input_tokens is not None
                                    else 0
                                )
                                guarded_input = max(
                                    reported_input, local_est, monotonic_floor
                                )
                                guarded_context = max(
                                    reported_context, local_est, monotonic_floor
                                )
                                if (
                                    guarded_context > reported_context
                                    or guarded_input > reported_input
                                ):
                                    log_fn = (
                                        logger.warning
                                        if self._should_warn_suspect_usage()
                                        else logger.debug
                                    )
                                    log_fn(
                                        "Suspect provider token usage (reported_input=%d, "
                                        "reported_output=%d, local_est=%d, pending_appended=%d); "
                                        "guarding context occupancy at %d tokens.",
                                        reported_input,
                                        llm_response.usage.output,
                                        local_est,
                                        self._pending_appended_tokens,
                                        guarded_context,
                                    )
                                if guarded_context > reported_context:
                                    llm_response.context_token_usage = guarded_context
                                self.stats.current_context_tokens = guarded_input
                                self._last_effective_input_tokens = guarded_input
                                if self.req.conversation:
                                    self.req.conversation.token_usage = guarded_context
                            else:
                                self.stats.current_context_tokens = reported_input
                                self._last_effective_input_tokens = reported_input
                                if self.req.conversation:
                                    self.req.conversation.token_usage = reported_context
                            self._last_reported_input_tokens = reported_input
                            self._last_outbound_local_est = local_est
                            self._pending_appended_tokens = 0
                        # Preserve legacy statistics for history and plugin readers.
                        self.stats.end_time = time.time()
                        break  # got final response
                break
            except _ContextOverflowRetry as overflow_exc:
                self.provider = primary_provider
                force_compress = getattr(
                    self.request_context_manager, "force_compress", None
                )
                if not callable(force_compress):
                    llm_resp_result = LLMResponse(
                        role="err",
                        completion_text=f"Context overflow: {overflow_exc}",
                    )
                    break
                before_messages = self.run_context.messages
                before_revision = self.request_context_manager.revision
                compacted_messages = await self._await_or_stop(
                    force_compress(before_messages)
                )
                if compacted_messages is None:
                    await self._finalize_aborted_step()
                    return
                if (
                    len(compacted_messages) < len(before_messages)
                    or self.request_context_manager.revision != before_revision
                ):
                    self.run_context.messages = compacted_messages
                    self._last_reported_input_tokens = None
                    self._last_effective_input_tokens = None
                    self._last_outbound_local_est = None
                    self._pending_appended_tokens = 0
                    if self.req.conversation:
                        self.req.conversation.token_usage = 0
                    if self._conversation_event_sink is not None:
                        yield self._context_response(
                            reason="compaction", origin="system"
                        )
                    continue
                llm_resp_result = LLMResponse(
                    role="err",
                    completion_text=f"Context overflow after emergency compaction: {overflow_exc}",
                )
                break

        if self._is_stop_requested():
            await self._finalize_aborted_step()
            return

        if not llm_resp_result:
            return

        # 处理 LLM 响应
        llm_resp = llm_resp_result

        if llm_resp.role == "err":
            # 如果 LLM 响应错误，转换到错误状态
            self.final_llm_resp = llm_resp
            self.stats.end_time = time.time()
            self._transition_state(AgentState.ERROR)
            self._resolve_unconsumed_follow_ups()
            if completed := self._finish_message(TurnStatus.FAILED):
                yield completed
            return

        has_tool_calls = bool(llm_resp.tools_call_name)
        if not has_tool_calls:
            await self._complete_with_assistant_response(llm_resp)
        elif hook := getattr(self.agent_hooks, "on_llm_response_intermediate", None):
            # Text can change, but the original decision and its signatures must
            # survive even a failing hook or a nested mutation of the arguments.
            calls = copy.deepcopy(
                (
                    llm_resp.tools_call_name,
                    llm_resp.tools_call_args,
                    llm_resp.tools_call_ids,
                    llm_resp.tools_call_extra_content,
                )
            )
            try:
                await hook(self.run_context, llm_resp)
            except Exception as exc:
                logger.error(
                    "Intermediate response hook failed (%s)", type(exc).__name__
                )
            finally:
                (
                    llm_resp.tools_call_name,
                    llm_resp.tools_call_args,
                    llm_resp.tools_call_ids,
                    llm_resp.tools_call_extra_content,
                ) = calls
            if self._is_stop_requested():
                await self._finalize_aborted_step()
                return

        content = []
        if llm_resp.reasoning_content:
            content.append(ReasoningOutput(text=llm_resp.reasoning_content))
        if llm_resp.result_chain:
            content.extend(content_from_chain(llm_resp.result_chain))
        elif llm_resp.completion_text:
            content.append(PlainOutput(text=llm_resp.completion_text))
        if content:
            self._message_content = tuple(content)

        # 如果有工具调用，还需处理工具调用
        if has_tool_calls:
            if self.tool_schema_mode == "skills_like":
                requery_resp, _ = await self._resolve_tool_exec(llm_resp)
                if self._is_stop_requested():
                    await self._finalize_aborted_step()
                    return
                if not requery_resp.tools_call_name:
                    llm_resp = requery_resp
                    logger.warning(
                        "skills_like tool re-query returned no tool calls; fallback to assistant response."
                    )
                    content = []
                    if llm_resp.reasoning_content:
                        content.append(ReasoningOutput(text=llm_resp.reasoning_content))
                    if llm_resp.result_chain:
                        content.extend(content_from_chain(llm_resp.result_chain))
                    elif llm_resp.completion_text:
                        content.append(PlainOutput(text=llm_resp.completion_text))
                    if content:
                        self._message_content = tuple(content)

                    await self._complete_with_assistant_response(llm_resp)
                    return
                else:
                    # The re-query produced the tool calls that actually run, so
                    # its provider replay state moves as one bundle: call IDs,
                    # per-call metadata (e.g. Gemini thought signatures) and the
                    # reasoning/signature pair. Mixing the two responses replays a
                    # missing or stale signature to the provider on the next turn.
                    # Unlike the no-tool-call fallback above, which adopts the whole
                    # re-query response, the first response's narration is kept.
                    llm_resp.tools_call_name = requery_resp.tools_call_name
                    llm_resp.tools_call_args = requery_resp.tools_call_args
                    llm_resp.tools_call_ids = requery_resp.tools_call_ids
                    llm_resp.tools_call_extra_content = (
                        requery_resp.tools_call_extra_content
                    )
                    llm_resp.reasoning_content = requery_resp.reasoning_content
                    llm_resp.reasoning_signature = requery_resp.reasoning_signature

            # Persist the assistant decision before any tool side effects.
            parts = []
            if llm_resp.reasoning_content or llm_resp.reasoning_signature:
                parts.append(
                    ThinkPart(
                        think=llm_resp.reasoning_content or "",
                        encrypted=llm_resp.reasoning_signature,
                    )
                )
            if llm_resp.completion_text:
                parts.append(TextPart(text=llm_resp.completion_text))
            if len(parts) == 0:
                parts = None
            tool_call_message = AssistantMessageSegment(
                tool_calls=llm_resp.to_openai_tool_calls_model(), content=parts
            )
            await self._append_context_messages(
                [tool_call_message], record_response=True
            )
            self._pending_appended_tokens += (
                self._tool_result_token_counter.count_tokens([tool_call_message])
            )

            tool_call_result_blocks = []
            image_parts: list[ContentPart] = []
            try:
                async for result in self._handle_function_tools(self.req, llm_resp):
                    if result.kind == "tool_call_result_blocks":
                        if result.tool_call_result_blocks is not None:
                            tool_call_result_blocks = result.tool_call_result_blocks
                    elif result.image_parts:
                        image_parts.extend(result.image_parts)
            except _ToolExecutionInterrupted:
                await self._finalize_aborted_step()
                return

            # Keep budget state outside messages so compression cannot reset it.
            if tool_call_result_blocks and self._step_budget_max is not None:
                notices = []
                max_steps = self._step_budget_max
                used_steps = self._step_budget_used
                remaining = max(0, max_steps - used_steps)
                if max_steps >= 16:
                    for percent, guidance in (
                        (80, "Focus on the core goal; avoid new exploration."),
                        (
                            90,
                            "Wrap up; prioritize essential fixes and verification.",
                        ),
                        (
                            95,
                            "Finish verification and reply; report unfinished or unverified work.",
                        ),
                    ):
                        if (
                            used_steps * 100 >= max_steps * percent
                            and percent not in self._step_budget_notified
                        ):
                            self._step_budget_notified.add(percent)
                            notices.append(
                                f"[SYSTEM NOTICE: Agent step budget {percent}%] "
                                f"Steps used: {used_steps}/{max_steps}. Remaining steps: {remaining}. "
                                f"{guidance}"
                            )
                if used_steps >= max_steps and 100 not in self._step_budget_notified:
                    self._step_budget_notified.add(100)
                    notices.append(self.MAX_STEPS_REACHED_PROMPT)
                if notices:
                    # Annotate only this round's final result, preserving tool-call IDs.
                    notice = "\n\n" + "\n".join(notices)
                    last_result = tool_call_result_blocks[-1]
                    if isinstance(last_result.content, str):
                        last_result.content += notice
                    else:
                        last_result.content = [
                            *(
                                last_result.content
                                if isinstance(last_result.content, list)
                                else [last_result.content]
                                if isinstance(last_result.content, ContentPart)
                                else []
                            ),
                            TextPart(text=notice),
                        ]

            tool_calls_result = ToolCallsResult(
                tool_calls_info=tool_call_message,
                tool_calls_result=tool_call_result_blocks,
            )
            await self._append_context_messages(tool_call_result_blocks)
            self._pending_appended_tokens += (
                self._tool_result_token_counter.count_tokens(tool_call_result_blocks)
            )

            if image_parts:
                image_message = Message(role="user", content=image_parts)
                image_message._turn_continuation = True
                await self._append_context_messages([image_message])
                self._pending_appended_tokens += (
                    self._tool_result_token_counter.count_tokens([image_message])
                )

            self.req.append_tool_calls_result(tool_calls_result)

            event = getattr(getattr(self.run_context, "context", None), "event", None)
            end_turn_requested = bool(
                event is not None
                and getattr(event, "_has_send_oper", False)
                and callable(getattr(event, "get_extra", None))
                and event.get_extra("_send_message_to_user_end_turn", False)
            )
            if end_turn_requested:
                if callable(getattr(event, "set_extra", None)):
                    event.set_extra("_send_message_to_user_end_turn", False)
                has_tool_error = any(
                    isinstance(block.content, str)
                    and block.content.startswith("error:")
                    for block in tool_call_result_blocks
                )
                if (
                    not has_tool_error
                    and not image_parts
                    and not self._pending_follow_ups
                    and not self._is_stop_requested()
                ):
                    final_resp = LLMResponse(role="assistant", completion_text="")
                    final_resp.usage = llm_resp.usage
                    final_resp.context_token_usage = llm_resp.context_token_usage
                    self.final_llm_resp = final_resp
                    self.stats.end_time = time.time()
                    self._transition_state(AgentState.DONE)
                    self._resolve_unconsumed_follow_ups()
                    return

            if tool_call_result_blocks:
                await self._append_pending_follow_ups()

    async def step_until_done(
        self, max_step: int
    ) -> T.AsyncGenerator[RunnerEventPayload, None]:
        """Run a turn and finalize it even if its response consumer exits early."""
        try:
            async with aclosing(self._step_until_done(max_step)) as responses:
                async for response in responses:
                    yield response
        finally:
            await self._finish_run()

    async def _step_until_done(
        self, max_step: int
    ) -> T.AsyncGenerator[RunnerEventPayload, None]:
        """Process steps until the agent is done."""
        self._step_budget_max = max_step
        self._step_budget_used = 0
        self._step_budget_notified = set()
        step_count = 0
        while not self.done() and step_count < max_step:
            step_count += 1
            async with aclosing(self.step()) as responses:
                async for resp in responses:
                    yield resp

        #  如果循环结束了但是 agent 还没有完成，说明是达到了 max_step
        if not self.done():
            self.run_context.run_end_reason = "max_steps"
            logger.warning(
                f"Agent reached max steps ({max_step}), forcing a final response."
            )
            # 拔掉所有工具
            if self.req:
                self.req.func_tool = None
                self.run_context.tools = None
            # Keep the generated instruction in the active user turn.
            limit_message = Message(role="user", content=self.MAX_STEPS_REACHED_PROMPT)
            limit_message._turn_continuation = True
            await self._append_context_messages([limit_message])
            # 再执行最后一步
            async with aclosing(self.step()) as responses:
                async for resp in responses:
                    yield resp

    async def prepare_tool_result(
        self, *, result: CallToolResult, tool_call_id: str, tool_name: str
    ) -> tuple[str, list[CachedImage]]:
        """Prepare foreground or background output using the same storage policy.

        Args:
            result: Complete tool output, retaining typed MCP content blocks.
            tool_call_id: Unique execution ID used for generated artifact paths.
            tool_name: Tool that produced the output.

        Returns:
            Inline text with overflow references, and images cached for model review.
        """
        if not result.content and result.structuredContent is None:
            return "The tool returned no content.", []
        cached_images = []
        inline_result = ""
        result_parts: list[str] = []
        if not result.content:
            result_parts.append(
                json.dumps(result.structuredContent, ensure_ascii=False)
            )
        for index, content_item in enumerate(result.content):
            if isinstance(content_item, TextContent):
                result_parts.append(content_item.text)
            elif isinstance(content_item, ImageContent):
                # Cache the image instead of sending directly
                cached_img = tool_image_cache.save_image(
                    base64_data=content_item.data,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    index=index,
                    mime_type=content_item.mimeType or "image/png",
                )
                result_parts.append(
                    f"Image returned and cached at path='{cached_img.file_path}'. "
                    f"Review the image below. Use send_message_to_user to send it to the user if satisfied, "
                    f"with type='image' and path='{cached_img.file_path}'."
                )
                # Retain cached images for model review.
                cached_images.append(cached_img)
            elif isinstance(content_item, EmbeddedResource):
                resource = content_item.resource
                if isinstance(resource, TextResourceContents):
                    result_parts.append(resource.text)
                elif (
                    isinstance(resource, BlobResourceContents)
                    and resource.mimeType
                    and resource.mimeType.startswith("image/")
                ):
                    # Cache the image instead of sending directly
                    cached_img = tool_image_cache.save_image(
                        base64_data=resource.blob,
                        tool_call_id=tool_call_id,
                        tool_name=tool_name,
                        index=index,
                        mime_type=resource.mimeType,
                    )
                    result_parts.append(
                        f"Image returned and cached at path='{cached_img.file_path}'. "
                        f"Review the image below. Use send_message_to_user to send it to the user if satisfied, "
                        f"with type='image' and path='{cached_img.file_path}'."
                    )
                    # Retain cached images for model review.
                    cached_images.append(cached_img)
                else:
                    result_parts.append(
                        "The tool has returned a data type that is not supported."
                    )
        if result_parts:
            inline_result = "\n\n".join(result_parts)
            inline_result = await self._materialize_large_tool_result(
                tool_call_id=tool_call_id,
                content=inline_result,
                tool_name=tool_name,
            )
        return inline_result, cached_images

    def _tool_image_limits(self) -> tuple[int, int]:
        from astrbot.core.utils.media_utils import resolve_model_image_limits

        agent_ctx = getattr(self.run_context, "context", None)
        get_config = getattr(getattr(agent_ctx, "context", None), "get_config", None)
        umo = getattr(getattr(agent_ctx, "event", None), "unified_msg_origin", None)
        return resolve_model_image_limits(
            get_config(umo=umo) if callable(get_config) else None
        )

    async def append_tool_result_images(
        self,
        cached_images: list[CachedImage],
        *,
        content: list[ContentPart] | None = None,
        tool_result_index: int | None = None,
        max_bytes: int | None = None,
    ) -> int:
        """Append cached tool images when the current model supports vision.

        Args:
            cached_images: Images produced by the shared tool result preparation.
            content: Prepared input to extend before persistence; otherwise append a message.
            tool_result_index: Position of the owning response in this tool batch.
            max_bytes: Remaining decoded image byte budget for the current batch.

        Returns:
            Decoded image bytes appended to context.
        """
        if not cached_images:
            return 0
        modalities = self.provider.provider_config.get("modalities", [])
        if modalities and "image" not in modalities:
            return 0

        from PIL import Image

        from astrbot.core.utils.astrbot_path import get_astrbot_temp_path
        from astrbot.core.utils.media_utils import (
            MODEL_IMAGE_MAX_INPUT_BYTES,
            ImageInputTooLargeError,
            is_tool_image_model_ready_sync,
            prepare_model_image,
        )

        max_size, model_max_bytes = self._tool_image_limits()

        output_dir = Path(get_astrbot_temp_path())
        image_parts = []
        batch_bytes = 0
        if max_bytes is None:
            limit = (
                MODEL_IMAGE_MAX_INPUT_BYTES
                if model_max_bytes <= 0
                else max(self.TOOL_RESULT_IMAGES_MAX_CONTEXT_BYTES, model_max_bytes)
            )
        else:
            limit = max_bytes
        for cached_img in cached_images:
            img_data: tuple[str, str] | None = None
            omit_reason: str | None = None
            preview_note = ""
            if Path(cached_img.file_path).is_file():
                ready_mime: str | None = None
                try:
                    ready_mime = await asyncio.to_thread(
                        is_tool_image_model_ready_sync,
                        cached_img.file_path,
                        max_size=max_size,
                        max_bytes=model_max_bytes,
                    )
                except Image.DecompressionBombError:
                    omit_reason = "exceeds pixel safety limit"
                if ready_mime is not None:
                    img_data = tool_image_cache.get_image_base64_by_path(
                        cached_img.file_path, ready_mime
                    )
                elif omit_reason is None:
                    try:
                        prepared = await prepare_model_image(
                            cached_img.file_path,
                            max_size=max_size,
                            output_dir=output_dir,
                            max_bytes=model_max_bytes,
                        )
                    except ImageInputTooLargeError:
                        prepared, omit_reason = None, "exceeds input size limit"
                    except Image.DecompressionBombError:
                        prepared, omit_reason = None, "exceeds pixel safety limit"
                    if prepared is None:
                        omit_reason = (
                            omit_reason or "could not be prepared within limits"
                        )
                    else:
                        prepared_path, is_montage, needs_cleanup, _ = prepared
                        mime = cached_img.mime_type
                        try:
                            if needs_cleanup:
                                mime = (
                                    "image/jpeg"
                                    if prepared_path.endswith(".jpg")
                                    else "image/png"
                                )
                                if is_montage:
                                    preview_note = ", preview 3x3 montage"
                                else:
                                    with (
                                        Image.open(cached_img.file_path) as orig,
                                        Image.open(prepared_path) as prev,
                                    ):
                                        ow, oh = orig.size
                                        if orig.getexif().get(274, 1) in {5, 6, 7, 8}:
                                            ow, oh = oh, ow
                                        pw, ph = prev.size
                                    if (pw, ph) != (ow, oh):
                                        scale = max(ow, oh) / max(pw, ph)
                                        preview_note = (
                                            f", preview resized to {pw}x{ph} from original {ow}x{oh}"
                                            f" (multiply coordinates by {scale:.2f} for original)"
                                        )
                            img_data = tool_image_cache.get_image_base64_by_path(
                                prepared_path, mime
                            )
                        finally:
                            if needs_cleanup:
                                Path(prepared_path).unlink(missing_ok=True)
            else:
                img_data = tool_image_cache.get_image_base64_by_path(
                    cached_img.file_path, cached_img.mime_type
                )
            if img_data is None and not omit_reason:
                omit_reason = "cached image unavailable"

            if img_data:
                base64_data, mime_type = img_data
                img_bytes = (len(base64_data) * 3) // 4
                if batch_bytes + img_bytes > limit:
                    omit_reason = "batch size limit reached"
                else:
                    batch_bytes += img_bytes
                    image_parts.extend(
                        [
                            TextPart(
                                text=f"[Image from tool '{cached_img.tool_name}', path='{cached_img.file_path}'{preview_note}]"
                            ),
                            ImageURLPart(
                                image_url=ImageURLPart.ImageURL(
                                    url=f"data:{mime_type};base64,{base64_data}",
                                    id=cached_img.file_path,
                                    tool_result_index=tool_result_index,
                                )
                            ),
                        ]
                    )
            if omit_reason:
                logger.warning("Omitting tool image (%s)", omit_reason)
                tool_name = getattr(cached_img, "tool_name", "unknown")
                image_parts.append(
                    TextPart(
                        text=f"[Image from tool '{tool_name}', path='{cached_img.file_path}' (omitted: {omit_reason})]"
                    )
                )

        if image_parts:
            if content is not None:
                content.extend(image_parts)
            else:
                image_message = Message(role="user", content=image_parts)
                image_message._turn_continuation = True
                await self._append_context_messages([image_message])
            logger.debug(
                f"Appended {len(cached_images)} cached image(s) to context for LLM review"
            )
        return batch_bytes

    async def _handle_function_tools(
        self,
        req: ProviderRequest,
        llm_response: LLMResponse,
    ) -> T.AsyncGenerator[_HandleFunctionToolsResult, None]:
        """处理函数工具调用。"""
        from astrbot.core.utils.media_utils import MODEL_IMAGE_MAX_INPUT_BYTES

        tool_call_result_blocks: list[ToolCallMessageSegment] = []
        _, model_max_bytes = self._tool_image_limits()
        remaining_image_bytes = (
            MODEL_IMAGE_MAX_INPUT_BYTES
            if model_max_bytes <= 0
            else max(self.TOOL_RESULT_IMAGES_MAX_CONTEXT_BYTES, model_max_bytes)
        )

        def _append_tool_call_result(tool_call_id: str, content: str) -> None:
            tool_call_result_blocks.append(
                ToolCallMessageSegment(
                    role="tool",
                    tool_call_id=tool_call_id,
                    content=content,
                ),
            )

        # 执行函数调用
        for func_tool_name, func_tool_args, func_tool_id in zip(
            llm_response.tools_call_name,
            llm_response.tools_call_args,
            llm_response.tools_call_ids,
        ):
            self._tool_execution_started = False
            tool_result_blocks_start = len(tool_call_result_blocks)
            started = time.monotonic()
            status = "unavailable"
            name = "unknown"
            tool_call_streak = self._track_tool_call_streak(
                func_tool_name,
                func_tool_args,
            )
            try:
                if not req.func_tool:
                    if self._events.active:
                        await self._events.emit(
                            ToolRejected(
                                call_id=str(func_tool_id),
                                name=func_tool_name,
                                arguments=func_tool_args or {},
                                error=RuntimeErrorInfo(
                                    code="tools_unavailable",
                                    message="No tools are available",
                                ),
                                content=(PlainOutput(text="No tools are available"),),
                            )
                        )
                    return

                #  Some API may return None for tools with no parameters
                if func_tool_args is None:
                    func_tool_args = {}

                if self.tool_schema_mode == "deferred_tool_search":
                    if self._deferred_tool_session is None:
                        self._deferred_tool_session = DeferredToolSession.from_tool_set(
                            req.func_tool,
                            pinned_names=self._deferred_pinned_tools,
                            max_pinned=self._deferred_pinned_limit,
                        )
                    if func_tool_name == DEFERRED_TOOL_SEARCH_NAME:
                        name = DEFERRED_TOOL_SEARCH_NAME
                        status = "search"
                        search_result = self._deferred_tool_session.search(
                            query=func_tool_args.get("query")
                            if isinstance(func_tool_args, dict)
                            else None,
                            names=func_tool_args.get("names")
                            if isinstance(func_tool_args, dict)
                            else None,
                            limit=func_tool_args.get("limit")
                            if isinstance(func_tool_args, dict)
                            else None,
                        )
                        _append_tool_call_result(func_tool_id, search_result)
                        continue
                    if func_tool_name == DEFERRED_TOOL_INVOKE_NAME:
                        status = "invalid_invocation"
                        target_name, target_args, invoke_err = (
                            self._deferred_tool_session.resolve_invocation(
                                func_tool_args
                            )
                        )
                        if invoke_err is not None or target_name is None:
                            _append_tool_call_result(
                                func_tool_id,
                                invoke_err
                                or "error: Invalid deferred tool invocation.",
                            )
                            continue
                        func_tool_name = target_name
                        func_tool_args = target_args or {}

                if func_tool_name in self._tripped_tools:
                    name = func_tool_name
                    status = "circuit_open"
                    notice = self.TOOL_CIRCUIT_BREAKER_NOTICE_TEMPLATE.format(
                        tool_name=func_tool_name
                    ).strip()
                    logger.warning(
                        "Skipping tool '%s' because its circuit breaker is open for this turn.",
                        func_tool_name,
                    )
                    if self._events.active:
                        await self._events.emit(
                            ToolRejected(
                                call_id=str(func_tool_id),
                                name=func_tool_name,
                                arguments=func_tool_args or {},
                                error=RuntimeErrorInfo(
                                    code="tool_circuit_open",
                                    message=notice,
                                ),
                                content=(PlainOutput(text=notice),),
                            )
                        )
                    _append_tool_call_result(func_tool_id, notice)
                    continue

                func_tool = req.func_tool.get_tool(func_tool_name)

                if not func_tool or not func_tool.active:
                    available_tools = [
                        tool.name
                        for tool in req.func_tool
                        if tool.active and tool.name not in self._tripped_tools
                    ]
                    status = "unknown_tool"
                    if self._events.active:
                        await self._events.emit(
                            ToolRejected(
                                call_id=str(func_tool_id),
                                name=func_tool_name,
                                arguments=func_tool_args,
                                error=RuntimeErrorInfo(
                                    code="tool_not_found",
                                    message=f"Tool not found: {func_tool_name}",
                                ),
                                content=(
                                    PlainOutput(
                                        text=f"Tool not found: {func_tool_name}"
                                    ),
                                ),
                            )
                        )
                    _append_tool_call_result(
                        func_tool_id,
                        f"error: Tool {func_tool_name} not found. Available tools are: {', '.join(available_tools)}",
                    )
                    continue

                name = func_tool.name
                valid_params = {}  # 参数过滤：只传递函数实际需要的参数

                # 获取实际的 handler 函数
                if func_tool.handler:
                    if func_tool.parameters and func_tool.parameters.get("properties"):
                        expected_params = set(func_tool.parameters["properties"].keys())

                        valid_params = {
                            k: v
                            for k, v in func_tool_args.items()
                            if k in expected_params
                        }

                    # 记录被忽略的参数
                    ignored_params = set(func_tool_args.keys()) - set(
                        valid_params.keys(),
                    )
                    if ignored_params:
                        logger.warning(
                            "Ignored %d unsupported tool arguments",
                            len(ignored_params),
                        )
                else:
                    # 如果没有 handler（如 MCP 工具），使用所有参数
                    valid_params = func_tool_args

                try:
                    await self.agent_hooks.on_tool_start(
                        self.run_context,
                        func_tool,
                        valid_params,
                    )
                except Exception as e:
                    logger.error("Tool start hook failed (%s)", type(e).__name__)

                executor = self._recorded_tool_results(
                    func_tool, str(func_tool_id), valid_params
                )

                _final_resp: CallToolResult | None = None
                had_tool_result = False
                call_failed = False
                call_immediate_trip = False
                async for resp in executor:
                    if isinstance(resp, CallToolResult):
                        res = resp
                        _final_resp = resp
                        inline_result, cached_images = await self.prepare_tool_result(
                            result=res,
                            tool_call_id=func_tool_id,
                            tool_name=func_tool_name,
                        )
                        had_tool_result = True
                        item_failed, item_immediate = (
                            self._classify_tool_result_failure(res, inline_result)
                        )
                        call_immediate_trip = call_immediate_trip or item_immediate
                        call_failed = item_failed or call_immediate_trip
                        if cached_images:
                            image_parts: list[ContentPart] = []
                            remaining_image_bytes -= (
                                await self.append_tool_result_images(
                                    cached_images,
                                    content=image_parts,
                                    tool_result_index=len(tool_call_result_blocks),
                                    max_bytes=remaining_image_bytes,
                                )
                            )
                            yield _HandleFunctionToolsResult.from_image_parts(
                                image_parts
                            )
                        if inline_result:
                            _append_tool_call_result(
                                func_tool_id,
                                inline_result
                                + self._build_repeated_tool_call_guidance(
                                    func_tool_name, tool_call_streak
                                ),
                            )

                    elif resp is None:
                        # Tool 直接请求发送消息给用户
                        # 这里我们将直接结束 Agent Loop
                        # 发送消息逻辑在 ToolExecutor 中处理了
                        had_tool_result = True
                        call_failed = False
                        call_immediate_trip = False
                        logger.warning(
                            f"{func_tool_name} 没有返回值，或者已将结果直接发送给用户。"
                        )
                        self._transition_state(AgentState.DONE)
                        self.stats.end_time = time.time()
                        _append_tool_call_result(
                            func_tool_id,
                            "The tool has no return value, or has sent the result directly to the user."
                            + self._build_repeated_tool_call_guidance(
                                func_tool_name, tool_call_streak
                            ),
                        )
                    else:
                        # 不应该出现其他类型
                        had_tool_result = True
                        call_failed = True
                        logger.warning(
                            f"Tool 返回了不支持的类型: {type(resp)}。",
                        )
                        _append_tool_call_result(
                            func_tool_id,
                            "*The tool has returned an unsupported type. Please tell the user to check the definition and implementation of this tool.*"
                            + self._build_repeated_tool_call_guidance(
                                func_tool_name, tool_call_streak
                            ),
                        )

                status = "empty"
                if had_tool_result:
                    status = "tool_error" if call_failed else "completed"
                    breaker_notice = self._record_tool_outcome(
                        func_tool_name,
                        failed=call_failed,
                        immediate_trip=call_immediate_trip,
                    )
                    if (
                        breaker_notice
                        and len(tool_call_result_blocks) > tool_result_blocks_start
                    ):
                        last_block = tool_call_result_blocks[-1]
                        if isinstance(last_block.content, str):
                            last_block.content += breaker_notice

                try:
                    await self.agent_hooks.on_tool_end(
                        self.run_context,
                        func_tool,
                        func_tool_args,
                        _final_resp,
                    )
                except Exception as e:
                    logger.error("Tool completion hook failed (%s)", type(e).__name__)
            except (asyncio.CancelledError, GeneratorExit):
                status = "cancelled"
                raise
            except Exception as e:
                status = type(e).__name__
                if isinstance(e, _ToolExecutionInterrupted):
                    raise
                breaker_notice = self._record_tool_outcome(
                    func_tool_name,
                    failed=True,
                )
                if not self._tool_execution_started and self._events.active:
                    await self._events.emit(
                        ToolRejected(
                            call_id=str(func_tool_id),
                            name=func_tool_name,
                            arguments=func_tool_args or {},
                            error=RuntimeErrorInfo(
                                code="invalid_tool_call", message=str(e)
                            ),
                            content=(PlainOutput(text=f"error: {e}"),),
                        )
                    )
                _append_tool_call_result(
                    func_tool_id,
                    f"error: {e!s}"
                    + self._build_repeated_tool_call_guidance(
                        func_tool_name, tool_call_streak
                    )
                    + breaker_notice,
                )

            finally:
                result_chars = sum(
                    len(block.content)
                    for block in tool_call_result_blocks[tool_result_blocks_start:]
                    if isinstance(block.content, str)
                )
                log = (
                    logger.info
                    if status in {"completed", "search", "empty", "cancelled"}
                    else logger.warning
                )
                log(
                    "tool=%s status=%s arguments=%d result_chars=%d elapsed_ms=%.1f",
                    name,
                    status,
                    len(func_tool_args) if isinstance(func_tool_args, dict) else 0,
                    result_chars,
                    (time.monotonic() - started) * 1000,
                )

        # 处理函数调用响应
        if tool_call_result_blocks:
            yield _HandleFunctionToolsResult.from_tool_call_result_blocks(
                tool_call_result_blocks
            )

    def _build_tool_requery_context(
        self,
        tool_names: list[str],
        extra_instruction: str | None = None,
    ) -> list[dict[str, T.Any]]:
        """Build contexts for re-querying LLM with param-only tool schemas."""
        contexts: list[dict[str, T.Any]] = []
        for msg in self.run_context.messages:
            if hasattr(msg, "model_dump"):
                contexts.append(msg.model_dump())  # type: ignore[call-arg]
            elif isinstance(msg, dict):
                contexts.append(copy.deepcopy(msg))
        instruction = self.SKILLS_LIKE_REQUERY_INSTRUCTION_TEMPLATE.format(
            tool_names=", ".join(tool_names)
        )
        if extra_instruction:
            instruction = f"{instruction}\n{extra_instruction}"
        contexts.append({"role": "user", "content": instruction})
        return contexts

    @staticmethod
    def _has_meaningful_assistant_reply(llm_resp: LLMResponse) -> bool:
        text = (llm_resp.completion_text or "").strip()
        return bool(text)

    def _build_tool_subset(self, tool_set: ToolSet, tool_names: list[str]) -> ToolSet:
        """Build a subset of tools from the given tool set based on tool names."""
        subset = ToolSet()
        for name in tool_names:
            tool = tool_set.get_tool(name)
            if tool:
                subset.add_tool(tool)
        return subset

    async def _resolve_tool_exec(
        self,
        llm_resp: LLMResponse,
    ) -> tuple[LLMResponse, ToolSet | None]:
        """Used in 'skills_like' tool schema mode to re-query LLM with param-only tool schemas."""
        tool_names = llm_resp.tools_call_name
        if not tool_names:
            return llm_resp, self.req.func_tool
        if self._tripped_tools:
            tool_names = [
                name for name in tool_names if name not in self._tripped_tools
            ]
            if not tool_names:
                return llm_resp, self.req.func_tool
        full_tool_set = self.req.func_tool
        if not isinstance(full_tool_set, ToolSet):
            return llm_resp, self.req.func_tool

        subset = self._build_tool_subset(full_tool_set, tool_names)
        if not subset.tools:
            return llm_resp, full_tool_set

        param_subset = subset.get_param_only_tool_set()
        if not param_subset:
            return llm_resp, subset

        for instruction in (None, self.SKILLS_LIKE_REQUERY_REPAIR_INSTRUCTION):
            contexts = self._build_tool_requery_context(
                tool_names, extra_instruction=instruction
            )
            async for recorded in self._recorded_responses(
                self._model_arguments(self.provider, param_subset),
                contexts=contexts,
                streaming=False,
            ):
                llm_resp = recorded
                self._sanitize_malformed_tool_calls(llm_resp)
            if llm_resp.tools_call_name or self._has_meaningful_assistant_reply(
                llm_resp
            ):
                break
            if instruction is None:
                logger.warning(
                    "Tool parameter re-query returned no calls or explanation. Retrying once."
                )

        return llm_resp, subset

    def done(self) -> bool:
        """检查 Agent 是否已完成工作"""
        return self._state in (AgentState.DONE, AgentState.ERROR)

    def request_stop(self) -> None:
        self._abort_signal.set()

    def _is_stop_requested(self) -> bool:
        return self._abort_signal.is_set()

    def was_aborted(self) -> bool:
        return self._aborted

    def get_final_llm_resp(self) -> LLMResponse | None:
        return self.final_llm_resp

    async def _finalize_aborted_step(self) -> None:
        logger.info("Agent execution was requested to stop by user.")

        pending_calls = {}
        for message in self.run_context.messages:
            if message.role == "assistant":
                pending_calls.update(
                    (call["id"] if isinstance(call, dict) else call.id, call)
                    for call in (message.tool_calls or [])
                )
            elif message.role == "tool":
                pending_calls.pop(message.tool_call_id, None)
        if pending_calls:
            await self._append_context_messages(
                [
                    ToolCallMessageSegment(
                        role="tool",
                        tool_call_id=call_id,
                        content="Execution was interrupted; the result is unavailable. Do not assume the operation did not take effect.",
                    )
                    for call_id in pending_calls
                ]
            )

        await self._append_context_messages(
            [
                Message(
                    role="user",
                    content=[TextPart(text=self.USER_INTERRUPTION_REQUEST)],
                ),
                Message(
                    role="assistant",
                    content=[TextPart(text=self.USER_INTERRUPTION_MESSAGE)],
                ),
            ]
        )

        interrupted_resp = LLMResponse(
            role="assistant",
            completion_text=self.USER_INTERRUPTION_MESSAGE,
        )
        self.final_llm_resp = interrupted_resp
        self._aborted = True
        self._transition_state(AgentState.DONE)
        self.stats.end_time = time.time()

        self._resolve_unconsumed_follow_ups()
        if completed := self._finish_message(TurnStatus.CANCELLED):
            await self._events.emit(completed)

    async def _close_executor(self, executor: T.Any) -> None:
        close_executor = getattr(executor, "aclose", None)
        if close_executor is None:
            return
        with suppress(asyncio.CancelledError, RuntimeError, StopAsyncIteration):
            await close_executor()

    async def _recorded_tool_results(
        self, tool: FunctionTool[TContext], call_id: str, arguments: JsonObject
    ) -> T.AsyncGenerator[T.Any | CallToolResult, None]:
        """Publish runtime tool events after validation and plugin hooks.

        Args:
            tool: Resolved function tool.
            call_id: Model's tool-call identity.
            arguments: Actual arguments passed to the executor.

        Yields:
            Original results for unchanged context and plugin processing.
        """
        from ..output import ExtensionOutput, ImageOutput, InlineMedia

        execution_id = new_event_id()
        content: list[OutputComponent] = []
        status = TurnStatus.COMPLETED
        error: RuntimeErrorInfo | None = None
        structured = None
        exit_code = None
        if self._events.active:
            if completed := self._finish_message():
                await self._events.emit(completed)
            await self._events.emit(
                ToolStarted(
                    execution_id=execution_id,
                    call_id=call_id,
                    name=tool.name,
                    arguments=arguments,
                )
            )
        self._tool_execution_started = True
        executor = None
        try:
            executor = self._iter_tool_executor_results(
                self.tool_executor.execute(
                    tool=tool, run_context=self.run_context, **arguments
                )
            )
            async for item in executor:
                if isinstance(item, CallToolResult):
                    progress = []
                    for block in item.content:
                        if isinstance(block, TextContent):
                            progress.append(PlainOutput(text=block.text))
                        elif isinstance(block, ImageContent):
                            progress.append(
                                ImageOutput(
                                    source=InlineMedia(
                                        data=block.data, mime_type=block.mimeType
                                    )
                                )
                            )
                        else:
                            progress.append(
                                ExtensionOutput(
                                    namespace="mcp",
                                    name=block.type,
                                    value=block.model_dump(mode="json"),
                                )
                            )
                    content.extend(progress)
                    structured = item.structuredContent
                    if isinstance(structured, dict):
                        reported_exit = structured.get(
                            "exit_code", structured.get("exitCode")
                        )
                        if isinstance(reported_exit, int) and not isinstance(
                            reported_exit, bool
                        ):
                            exit_code = reported_exit
                    if item.isError:
                        status = TurnStatus.FAILED
                    if self._events.active and progress:
                        await self._events.emit(
                            ToolProgress(
                                execution_id=execution_id,
                                mode="append",
                                content=tuple(progress),
                            )
                        )
                yield item
        except (asyncio.CancelledError, _ToolExecutionInterrupted, GeneratorExit):
            status = TurnStatus.CANCELLED
            raise
        except Exception as exc:
            status = TurnStatus.FAILED
            error = RuntimeErrorInfo(code=type(exc).__name__, message=str(exc))
            raise
        finally:
            if executor is not None:
                await self._close_executor(executor)
            if self._events.active:
                await self._events.emit(
                    ToolFinished(
                        execution_id=execution_id,
                        call_id=call_id,
                        status=status,
                        content=tuple(content),
                        structured_result=structured,
                        exit_code=exit_code,
                        error=error,
                    )
                )

    async def _iter_tool_executor_results(
        self,
        executor: T.AsyncGenerator[ToolExecutorResultT, None],
    ) -> T.AsyncGenerator[ToolExecutorResultT, None]:
        """Read tool results in the original turn until completion or stop.

        Args:
            executor: Tool iterator whose lifetime is owned by this call.

        Yields:
            Results produced by the tool, including direct output signals.

        Raises:
            _ToolExecutionInterrupted: If the turn is stopped.
        """
        async with aclosing(iterate_in_task(executor)) as results:
            while not self._is_stop_requested():
                try:
                    result = await self._await_or_stop(anext(results))
                except StopAsyncIteration:
                    return
                if self._is_stop_requested():
                    break
                yield T.cast(ToolExecutorResultT, result)
            raise _ToolExecutionInterrupted(
                "Tool execution interrupted by a stop request."
            )
