"""Wrap each upstream chat attempt with usage accounting."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from contextlib import (
    AbstractAsyncContextManager,
    AsyncExitStack,
    aclosing,
    asynccontextmanager,
)
from dataclasses import dataclass, field
from datetime import UTC, datetime
from inspect import isawaitable
from time import monotonic
from typing import TYPE_CHECKING

from astrbot.core import db_helper, logger
from astrbot.core.config.runtime import current_message_config
from astrbot.core.db.po import ChatRequestStat
from astrbot.core.platform.astr_message_event import current_message_event
from astrbot.core.provider.entities import TokenUsage
from astrbot.core.provider.request_context import RequestAttribution, current_request
from astrbot.core.provider.wire_profile import measure_wire_profile
from astrbot.core.utils.event_id import new_event_id
from astrbot.core.utils.plugin_scope import current_plugin_id

from .request_retry import (
    compute_request_total_timeout,
    retry_provider_request_context,
)

if TYPE_CHECKING:
    from astrbot.core.provider.provider import Provider


@dataclass
class ChatAttempt:
    """Usage snapshots collected during one request."""

    started: float = field(default_factory=monotonic)
    usage: TokenUsage | None = None
    time_to_first_chunk: float | None = None
    time_to_first_token: float | None = None
    status: str = "completed"

    def mark_first_chunk(self) -> None:
        """Record the latency of the first received stream chunk."""
        if self.time_to_first_chunk is None:
            self.time_to_first_chunk = monotonic() - self.started

    def mark_first_token(self) -> None:
        """Record the latency of the first streamed visible output."""
        now = monotonic() - self.started
        if self.time_to_first_chunk is None:
            self.time_to_first_chunk = now
        if self.time_to_first_token is None:
            self.time_to_first_token = now


def grant_protocol_compat_retry(
    provider: "Provider",
    *,
    max_bonus: int = 2,
) -> bool:
    """Grant one bounded retry slot for a protocol-compatibility cache downgrade."""
    attribution = current_request.get()
    if attribution is None:
        return False
    provider_id = provider.provider_config.get("id") or "default"
    if attribution.provider_id != provider_id:
        return False
    return attribution.budget.grant_compat_retry(max_bonus=max_bonus)


@asynccontextmanager
async def chat_request[T](
    provider: "Provider",
    label: str,
    model: str,
    factory: Callable[[], Awaitable[T] | AbstractAsyncContextManager[T]],
    *,
    conversation_id: str | None,
    max_attempts: int | None,
    streaming: bool = False,
    retry_rate_limits: bool = True,
    total_timeout: float | None = None,
    wire_tools: Sequence[object] | None = None,
    wire_messages: Sequence[object] | str | None = None,
    wire_system: object = None,
    cached_content: str | None = None,
) -> AsyncIterator[tuple[T, ChatAttempt]]:
    """Track each attempt, including failed opens and interrupted streams.

    Args:
        provider: Chat adapter issuing the request.
        label: Provider name used in retry logs.
        model: Model sent to the upstream API.
        factory: One SDK call or a context manager that opens one stream.
        conversation_id: Explicit conversation attribution when provided.
        max_attempts: Transport retry limit.
        streaming: Whether to close the returned stream when the consumer exits.
        wire_tools: Tool declarations on the final SDK payload after overrides.
        wire_messages: Final adapter-native history and current input.
        wire_system: System instructions when separate from messages.
        cached_content: Optional explicit cache handle, never recorded verbatim.

    Yields:
        The SDK response and its record for the adapter to fill from usage metadata.
    """
    event = current_message_event.get()
    umo = getattr(event, "unified_msg_origin", None)
    conversation_id = conversation_id or getattr(
        getattr(event, "agent_session", None), "session_id", None
    )
    provider_id = provider.provider_config.get("id") or "default"
    attribution = current_request.get()
    if attribution is None or attribution.provider_id != provider_id:
        attribution = RequestAttribution(provider_id, model)
    attribution.model = model
    if isinstance(wire_tools, (list, tuple)):
        # Gemini packs many declarations into one tool. Native tools and
        # OpenAI-style declarations each occupy one list entry.
        attribution.sent_tools = sum(
            len(declarations)
            if (declarations := getattr(tool, "function_declarations", None))
            is not None
            else 1
            for tool in wire_tools
        )
    plugin_id = current_plugin_id.get()
    profile = None
    if wire_messages is not None:
        try:
            persona = (
                event.get_extra("_trace_persona_id") if event is not None else None
            )
            profile_scope = (
                (
                    provider_id,
                    model,
                    plugin_id,
                    umo,
                    conversation_id,
                    getattr(event, "role", None),
                    persona,
                )
                if (umo or conversation_id)
                else (
                    plugin_id,
                    provider_id,
                    model,
                )
            )
            profile = measure_wire_profile(
                wire_messages,
                wire_tools,
                wire_system,
                cached_content=cached_content,
                scope=profile_scope,
            )
        except Exception as exc:
            # An unrecognized extension payload must not prevent a model call.
            logger.debug("Request profile unavailable (%s)", type(exc).__name__)
    if max_attempts is None:
        scope = current_message_config.get()
        if scope is not None and scope.active:
            agent = scope.config.get("agent")
            agent_cfg = agent.get("config") if isinstance(agent, dict) else None
            model_cfg = agent_cfg.get("model") if isinstance(agent_cfg, dict) else None
            if isinstance(model_cfg, dict):
                max_attempts = model_cfg.get("request_max_retries")

    @asynccontextmanager
    async def attempt():
        request = ChatAttempt()
        attempt_id = new_event_id()
        attribution.attempt_id = attempt_id
        created_at = datetime.now(UTC)
        try:
            async with AsyncExitStack() as stack:
                response = factory()
                if isawaitable(response):
                    response = await response
                if isinstance(response, AbstractAsyncContextManager):
                    response = await stack.enter_async_context(response)
                elif streaming and hasattr(response, "aclose"):
                    await stack.enter_async_context(aclosing(response))
                yield response, request
        except (asyncio.CancelledError, GeneratorExit):
            request.status = "aborted"
            raise
        except Exception:
            request.status = "error"
            raise
        finally:
            usage = request.usage or TokenUsage()
            has_input = usage.reported_input is not None or usage.input > 0
            has_output = usage.reported_output is not None or usage.output > 0
            record = ChatRequestStat(
                created_at=created_at,
                provider_id=provider_id,
                provider_model=model,
                conversation_id=conversation_id,
                umo=umo,
                plugin_id=plugin_id,
                status=request.status,
                request_id=attribution.request_id,
                attempt_id=attempt_id,
                candidate_tools=attribution.candidate_tools,
                sent_tools=attribution.sent_tools,
                wire_profile=profile,
                usage_source=usage.source,
                token_input_other=usage.input_other if has_input else None,
                token_input_cached=(
                    usage.reported_cached
                    if usage.reported_cached is not None
                    else usage.input_cached or None
                ),
                token_output=usage.output if has_output else None,
                token_input_reported=usage.reported_input,
                token_output_reported=usage.reported_output,
                token_output_estimated=usage.estimated_output,
                token_total_reported=usage.reported_total,
                token_cache_creation=usage.cache_creation,
                duration=monotonic() - request.started,
                time_to_first_chunk=request.time_to_first_chunk,
                time_to_first_token=request.time_to_first_token,
            )
            db_helper.chat_usage_writer.enqueue(record)

    raw_timeout = getattr(provider, "timeout", None)
    if raw_timeout is None:
        raw_timeout = provider.provider_config.get("timeout")
    try:
        per_attempt_timeout = (
            float(raw_timeout)
            if raw_timeout is not None and not isinstance(raw_timeout, bool)
            else None
        )
    except (TypeError, ValueError):
        per_attempt_timeout = None
    configured_total = (
        total_timeout
        if total_timeout is not None
        else provider.provider_config.get("total_timeout")
    )
    effective_total_timeout = compute_request_total_timeout(
        per_attempt_timeout,
        configured_total,
    )

    async with retry_provider_request_context(
        label,
        attempt,
        retry_rate_limits=retry_rate_limits,
        max_attempts=max_attempts,
        total_timeout=effective_total_timeout,
        per_attempt_timeout=per_attempt_timeout,
        budget=attribution.budget,
    ) as result:
        yield result
