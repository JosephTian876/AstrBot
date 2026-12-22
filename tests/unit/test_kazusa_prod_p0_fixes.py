"""Focused unit tests for v4.30.5-kazusa-prod P0 root fixes."""

from __future__ import annotations

import asyncio
import logging
import sys
from types import SimpleNamespace

import httpx
import pytest

from astrbot.core.agent.hooks import BaseAgentRunHooks
from astrbot.core.agent.message import Message, TextPart, ToolCall
from astrbot.core.agent.run_context import ContextWrapper
from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
from astrbot.core.agent.tool import FunctionTool, ToolSet
from astrbot.core.agent.tool_executor import BaseFunctionToolExecutor
from astrbot.core.log import LogManager
from astrbot.core.pipeline import context_utils
from astrbot.core.provider.entities import (
    DecisionBooleanQuestion,
    DecisionError,
    LLMResponse,
    ProviderRequest,
)
from astrbot.core.provider.sources.system_one_decision_source import (
    _RESPONSE_SUMMARY_CHARS,
    SystemOneDecisionProvider,
)
from astrbot.core.star.star_handler import EventType
from astrbot.core.utils import http_ssl


class _DummyTool(FunctionTool):
    async def call(self, context, **kwargs):
        return "ok"


class _DummyExecutor(BaseFunctionToolExecutor):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def execute(self, tool, run_context, **tool_args):
        self.calls.append(tool.name)
        yield SimpleNamespace(content=[SimpleNamespace(text="executed")])


@pytest.mark.asyncio
async def test_circuit_breaker_preserves_wire_tool_schema_and_rejects_at_dispatch():
    """Tripping a tool circuit breaker keeps wire tools unchanged and rejects on dispatch."""
    tool_a = _DummyTool(
        name="send_message_to_user",
        description="Send message",
        parameters={"type": "object", "properties": {}},
    )
    tool_b = _DummyTool(
        name="search_notes",
        description="Search notes",
        parameters={"type": "object", "properties": {}},
    )
    inactive_tool = _DummyTool(
        name="disabled_tool",
        description="Disabled",
        parameters={"type": "object", "properties": {}},
        active=False,
    )
    tool_set = ToolSet([tool_a, tool_b, inactive_tool])

    provider = SimpleNamespace(
        provider_config={},
        meta=lambda: SimpleNamespace(id="test-provider", type="openai", model="test"),
    )
    executor = _DummyExecutor()
    req = ProviderRequest(prompt="hi", func_tool=tool_set)
    runner = ToolLoopAgentRunner()
    await runner.reset(
        provider=provider,
        request=req,
        run_context=ContextWrapper(context=SimpleNamespace()),
        tool_executor=executor,
        agent_hooks=BaseAgentRunHooks(),
        streaming=False,
    )

    wire_before = [t.name for t in runner._func_tool_for_provider().tools]
    assert wire_before == ["send_message_to_user", "search_notes"]

    # Trip the circuit breaker for send_message_to_user
    notice1 = runner._record_tool_outcome("send_message_to_user", failed=True)
    assert notice1 == ""
    notice2 = runner._record_tool_outcome("send_message_to_user", failed=True)
    assert "send_message_to_user" in notice2
    assert "send_message_to_user" in runner._tripped_tools

    # Wire tool schema MUST stay byte-identical (still includes tripped tool, excludes inactive)
    wire_after = [t.name for t in runner._func_tool_for_provider().tools]
    assert wire_after == wire_before

    # Dispatch-time enforcement MUST reject without calling the underlying executor
    llm_resp = LLMResponse(role="assistant")
    llm_resp.tools_call_name = ["send_message_to_user"]
    llm_resp.tools_call_args = [{}]
    llm_resp.tools_call_ids = ["call_1"]
    runner.req.contexts.append(
        Message(
            role="assistant",
            tool_calls=[
                ToolCall(
                    id="call_1",
                    function=ToolCall.FunctionBody(
                        name="send_message_to_user", arguments="{}"
                    ),
                )
            ],
        )
    )
    emitted = []
    async for item in runner._handle_function_tools(runner.req, llm_resp):
        emitted.append(item)

    assert executor.calls == []
    tool_messages = [
        block
        for item in emitted
        for block in getattr(item, "tool_call_result_blocks", ())
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0].role == "tool"
    assert tool_messages[0].tool_call_id == "call_1"
    content = tool_messages[0].content
    text = (
        content
        if isinstance(content, str)
        else " ".join(p.text for p in content if isinstance(p, TextPart))
    )
    assert "Tool circuit breaker" in text
    assert "send_message_to_user" in text


@pytest.mark.asyncio
async def test_call_event_hook_logs_cancelled_error_at_debug_and_reraises(
    monkeypatch: pytest.MonkeyPatch,
):
    """CancelledError inside a plugin hook logs at DEBUG, records cancelled trace, and re-raises."""

    async def cancelled_handler(event):
        raise asyncio.CancelledError()

    fake_handler = SimpleNamespace(
        handler=cancelled_handler,
        handler_module_path="demo.plugin",
        handler_name="on_msg",
        handler_full_name="demo.plugin:on_msg",
        event_type=EventType.OnLLMRequestEvent,
    )
    fake_plugin = SimpleNamespace(
        name="demo_plugin",
        display_name="Demo Plugin",
        plugin_id="demo_plugin",
    )

    recorded_traces: list[tuple[str, dict]] = []
    event = SimpleNamespace(
        plugins_name=None,
        trace=SimpleNamespace(
            record=lambda name, **kw: recorded_traces.append((name, kw))
        ),
        is_stopped=lambda: False,
    )

    monkeypatch.setattr(
        context_utils.star_handlers_registry,
        "get_handlers_by_event_type",
        lambda *_a, **_kw: [fake_handler],
    )
    monkeypatch.setattr(context_utils, "star_map", {"demo.plugin": fake_plugin})

    error_calls: list[tuple] = []
    debug_calls: list[tuple] = []
    monkeypatch.setattr(
        context_utils.logger, "error", lambda *a, **kw: error_calls.append((a, kw))
    )
    monkeypatch.setattr(
        context_utils.logger, "debug", lambda *a, **kw: debug_calls.append((a, kw))
    )

    with pytest.raises(asyncio.CancelledError):
        await context_utils.call_event_hook(event, EventType.OnLLMRequestEvent)

    assert error_calls == []
    assert any("cancelled" in str(args[0]).lower() for args, _ in debug_calls)
    end_traces = [kw for name, kw in recorded_traces if name == "handler_end"]
    assert len(end_traces) == 1
    assert end_traces[0]["status"] == "cancelled"


def test_noisy_third_party_loggers_clamped_to_warning_in_debug_mode():
    """Third-party chatty loggers stay at WARNING even when AstrBot runs at DEBUG."""
    expected_loggers = (
        "PIL",
        "markdown_it",
        "httpcore",
        "httpcore2",
        "httpx",
        "hpack",
        "urllib3",
    )
    astrbot_logger = LogManager.GetLogger(log_name="astrbot")
    LogManager.configure_logger(astrbot_logger, {"log_level": "DEBUG"})

    assert astrbot_logger.level == logging.DEBUG
    for name in expected_loggers:
        assert logging.getLogger(name).level == logging.WARNING
        assert LogManager._NOISY_LOGGER_LEVELS[name] == logging.WARNING


@pytest.mark.asyncio
async def test_windows_connector_disables_happy_eyeballs(
    monkeypatch: pytest.MonkeyPatch,
):
    """On win32, build_tls_connector disables happy_eyeballs_delay to prevent sync closesocket stalls."""
    captured: dict = {}

    def fake_connector(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(http_ssl.aiohttp, "TCPConnector", fake_connector)
    monkeypatch.setattr(http_ssl.sys, "platform", "win32")
    assert http_ssl.default_happy_eyeballs_delay() is None
    http_ssl.build_tls_connector()
    assert captured["happy_eyeballs_delay"] is None

    monkeypatch.setattr(http_ssl.sys, "platform", "linux")
    assert http_ssl.default_happy_eyeballs_delay() == 0.25
    http_ssl.build_tls_connector()
    assert "happy_eyeballs_delay" not in captured


@pytest.mark.asyncio
async def test_download_image_by_url_offloads_file_write_and_uses_safe_connector(
    monkeypatch: pytest.MonkeyPatch, tmp_path
):
    """download_image_by_url passes OS-safe happy_eyeballs_delay and writes bytes cleanly."""
    from astrbot.core.utils import io as io_mod

    connector_kwargs: list[dict] = []

    def fake_connector(**kwargs):
        connector_kwargs.append(kwargs)
        return object()

    class _Resp:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def read(self):
            return b"png-bytes"

    class _Sess:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def get(self, url, **kwargs):
            return _Resp()

    monkeypatch.setattr(io_mod.aiohttp, "TCPConnector", fake_connector)
    monkeypatch.setattr(io_mod.aiohttp, "ClientSession", _Sess)
    to_thread_calls: list[tuple] = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(fn, *args, **kwargs):
        to_thread_calls.append((fn.__name__, args))
        return await real_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(io_mod.asyncio, "to_thread", spy_to_thread)

    dest = tmp_path / "img.png"
    out = await io_mod.download_image_by_url(
        "https://example.test/a.png", path=str(dest)
    )
    assert out == str(dest)
    assert dest.read_bytes() == b"png-bytes"
    assert len(to_thread_calls) == 1
    assert connector_kwargs[0]["happy_eyeballs_delay"] == (
        None if sys.platform == "win32" else 0.25
    )


def _make_system_one_provider(
    handler,
    *,
    api_key: str = "custom-secret-token-xyz",
) -> SystemOneDecisionProvider:
    return SystemOneDecisionProvider(
        {
            "id": "system-one-test",
            "api_base": "https://decision.example.test",
            "key": api_key,
            "model": "jev-latest",
            "timeout": 2,
            "total_timeout": 5,
        },
        {},
        transport=httpx.MockTransport(handler),
    )


@pytest.mark.asyncio
async def test_system_one_http_error_logs_and_raises_sanitized_json_detail(caplog):
    """Structured JSON error details (code/message/traceId) are logged and raised while redacting secrets."""
    caplog.set_level(logging.ERROR, logger="astrbot")
    provider = _make_system_one_provider(
        lambda request: httpx.Response(
            422,
            json={
                "code": "JEV_UPSTREAM_REJECTED",
                "message": "JEV 上游拒绝请求内容或输入长度 (Bearer sk-secret1234567890abcd / custom-secret-token-xyz)",
                "traceId": "trace-422-abc",
                "state": "private-conversation-must-not-leak",
            },
        )
    )
    try:
        with pytest.raises(DecisionError) as exc_info:
            await provider.ask({"need_reply": DecisionBooleanQuestion("Should reply?")})
    finally:
        await provider.terminate()

    err_msg = str(exc_info.value)
    assert "HTTP 422" in err_msg
    assert "JEV_UPSTREAM_REJECTED" in err_msg
    assert "trace-422-abc" in err_msg
    assert "private-conversation-must-not-leak" not in err_msg
    assert "sk-secret1234567890abcd" not in err_msg
    assert "custom-secret-token-xyz" not in err_msg

    assert "HTTP 422" in caplog.text
    assert "JEV_UPSTREAM_REJECTED" in caplog.text
    assert "trace-422-abc" in caplog.text
    assert "private-conversation-must-not-leak" not in caplog.text
    assert "sk-secret1234567890abcd" not in caplog.text
    assert "custom-secret-token-xyz" not in caplog.text


@pytest.mark.asyncio
async def test_system_one_http_error_nested_error_and_plain_text_truncation(caplog):
    """Nested OpenAI-style error payloads and long plain-text error bodies are sanitized and bounded."""
    caplog.set_level(logging.ERROR, logger="astrbot")

    nested_provider = _make_system_one_provider(
        lambda request: httpx.Response(
            401,
            json={
                "error": {
                    "code": "invalid_api_key",
                    "type": "authentication_error",
                    "message": "Incorrect key custom-secret-token-xyz provided",
                },
                "state": "secret-state-echo",
            },
        )
    )
    try:
        with pytest.raises(DecisionError) as exc_info:
            await nested_provider.ask({"q": DecisionBooleanQuestion("Q?")})
    finally:
        await nested_provider.terminate()

    nested_msg = str(exc_info.value)
    assert "HTTP 401" in nested_msg
    assert "invalid_api_key" in nested_msg
    assert "authentication_error" in nested_msg
    assert "custom-secret-token-xyz" not in nested_msg
    assert "secret-state-echo" not in nested_msg

    long_body = ("upstream gateway error " * 60) + "Bearer sk-leak9876543210abcdef"
    plain_provider = _make_system_one_provider(
        lambda request: httpx.Response(
            502,
            text=long_body,
            headers={"Content-Type": "text/plain"},
        )
    )
    try:
        with pytest.raises(DecisionError) as exc_info:
            await plain_provider.ask({"q": DecisionBooleanQuestion("Q?")})
    finally:
        await plain_provider.terminate()

    plain_msg = str(exc_info.value)
    assert "HTTP 502" in plain_msg
    assert "upstream gateway error" in plain_msg
    assert plain_msg.endswith("...")
    detail_part = plain_msg.split(": ", 1)[1]
    assert len(detail_part) <= _RESPONSE_SUMMARY_CHARS
    assert "sk-leak9876543210abcdef" not in plain_msg

    short_secret_provider = _make_system_one_provider(
        lambda request: httpx.Response(
            403,
            text="Access denied for Bearer sk-leak9876543210abcdef and custom-secret-token-xyz",
            headers={"Content-Type": "text/plain"},
        )
    )
    try:
        with pytest.raises(DecisionError) as exc_info:
            await short_secret_provider.ask({"q": DecisionBooleanQuestion("Q?")})
    finally:
        await short_secret_provider.terminate()

    short_msg = str(exc_info.value)
    assert "HTTP 403" in short_msg
    assert "Access denied" in short_msg
    assert "[REDACTED]" in short_msg
    assert "sk-leak9876543210abcdef" not in short_msg
    assert "custom-secret-token-xyz" not in short_msg


def test_deferred_tools_honors_always_load_field_and_partial_handler():
    """Tools marked always_load (directly or on a functools.partial handler) stay wire-pinned."""
    from functools import partial

    from astrbot.core.agent.deferred_tools import DeferredToolSession

    async def _recall_fn(*_a, **_kw):
        return "ok"

    _recall_fn.always_load = True  # type: ignore[attr-defined]

    direct_pin = FunctionTool(
        name="pinned_direct",
        description="Direct always_load field",
        parameters={"type": "object", "properties": {}},
        always_load=True,
    )
    partial_pin = FunctionTool(
        name="memory_companion_recall",
        description="Handler partial always_load attribute",
        parameters={"type": "object", "properties": {}},
        handler=partial(_recall_fn, object()),
    )
    ordinary_tools = [
        FunctionTool(
            name=f"plugin_tool_{i:02d}",
            description="Ordinary deferred tool",
            parameters={"type": "object", "properties": {}},
        )
        for i in range(20)
    ]

    session = DeferredToolSession.from_tool_set(
        ToolSet([direct_pin, partial_pin, *ordinary_tools])
    )
    wire_names = {t.name for t in session.wire_tool_set.tools}
    assert "pinned_direct" in wire_names
    assert "memory_companion_recall" in wire_names
    assert "astrbot_tool_search" in wire_names
    assert "astrbot_invoke_tool" in wire_names
    assert "plugin_tool_00" in session.deferred_by_name
    assert "memory_companion_recall" not in session.deferred_by_name


def test_func_tool_manager_permission_guard_preserves_always_load_on_wire():
    """FunctionToolManager.get_full_tool_set() preserves always_load through _PermissionGuardedTool."""
    from functools import partial

    from astrbot.core.agent.deferred_tools import DeferredToolSession
    from astrbot.core.provider.func_tool_manager import FunctionToolManager

    async def _recall_fn(*_a, **_kw):
        return "ok"

    _recall_fn.always_load = True  # type: ignore[attr-defined]

    async def _other_fn(*_a, **_kw):
        return "ok"

    mgr = FunctionToolManager()
    mgr.add_func(
        "memory_companion_recall", [], "Recall memories", partial(_recall_fn, object())
    )
    mgr.add_func("pinned_by_attr", [], "Pinned directly on FuncTool", _other_fn)
    pinned_tool = mgr.get_func("pinned_by_attr")
    assert pinned_tool is not None
    pinned_tool.always_load = True
    for i in range(20):
        mgr.add_func(f"plugin_tool_{i:02d}", [], "Deferred tool", _other_fn)

    guarded_set = mgr.get_full_tool_set()
    session = DeferredToolSession.from_tool_set(guarded_set)
    wire_names = {t.name for t in session.wire_tool_set.tools}
    assert "memory_companion_recall" in wire_names
    assert "pinned_by_attr" in wire_names
    assert "memory_companion_recall" not in session.deferred_by_name
    assert "pinned_by_attr" not in session.deferred_by_name
    assert "plugin_tool_00" in session.deferred_by_name


def test_stream_chunk_timeout_resolution_clamps_long_timeout_and_honors_overrides():
    """Streaming timeout guard caps 600s timeouts to 90s/60s, respects shorter ones, and supports 0=off."""
    runner = ToolLoopAgentRunner()

    p_long = SimpleNamespace(provider_config={"id": "sta1n", "timeout": 600})
    assert runner._resolve_stream_chunk_timeouts(p_long) == (90.0, 60.0)

    p_short = SimpleNamespace(provider_config={"id": "fast", "timeout": 30})
    assert runner._resolve_stream_chunk_timeouts(p_short) == (30.0, 30.0)

    p_custom = SimpleNamespace(
        provider_config={
            "id": "custom",
            "timeout": 150,
            "stream_first_chunk_timeout": 120,
            "stream_stall_timeout": 45,
        }
    )
    assert runner._resolve_stream_chunk_timeouts(p_custom) == (120.0, 45.0)

    p_disabled = SimpleNamespace(
        provider_config={
            "id": "off",
            "timeout": 600,
            "stream_first_chunk_timeout": 0,
            "stream_stall_timeout": 0,
        }
    )
    assert runner._resolve_stream_chunk_timeouts(p_disabled) == (None, None)


@pytest.mark.asyncio
async def test_stream_first_chunk_timeout_cancels_hang_and_fails_over_to_fallback():
    """A silently hanging primary stream times out cleanly, closes the stream, and fails over."""
    from astrbot.core.provider.provider import Provider

    primary_closed = False

    class _BaseStreamProvider(Provider):
        def __init__(self, cfg: dict, model: str):
            super().__init__(cfg, {})
            self.set_model(model)

        def get_current_key(self) -> str:
            return "test-key"

        def set_key(self, key: str):
            pass

        async def get_models(self) -> list[str]:
            return [self.get_model()]

        async def text_chat(self, **_kwargs) -> LLMResponse:
            return LLMResponse(role="assistant", completion_text="non-stream")

    class _HangingPrimary(_BaseStreamProvider):
        async def text_chat_stream(self, **_kwargs):
            nonlocal primary_closed
            try:
                await asyncio.Future()
                yield LLMResponse(role="assistant", completion_text="never")
            finally:
                primary_closed = True

    class _HealthyFallback(_BaseStreamProvider):
        async def text_chat_stream(self, **_kwargs):
            yield LLMResponse(role="assistant", completion_text="hello ", is_chunk=True)
            yield LLMResponse(
                role="assistant", completion_text="hello world", is_chunk=False
            )

    primary = _HangingPrimary(
        {
            "id": "primary-hang",
            "timeout": 600,
            "stream_first_chunk_timeout": 0.08,
            "stream_stall_timeout": 0.08,
        },
        "gemini-4-hydrogen",
    )
    fallback = _HealthyFallback(
        {
            "id": "fallback-ok",
            "timeout": 60,
            "stream_first_chunk_timeout": 2.0,
            "stream_stall_timeout": 2.0,
        },
        "gemini-3.8-flash",
    )

    runner = ToolLoopAgentRunner()
    req = ProviderRequest(prompt="hi")
    await runner.reset(
        provider=primary,
        request=req,
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )

    responses = [resp async for resp in runner.step()]

    assert primary_closed is True
    assert runner.final_llm_resp is not None
    assert runner.final_llm_resp.role == "assistant"
    assert runner.final_llm_resp.completion_text == "hello world"
    assert runner.provider.provider_config["id"] == "fallback-ok"
    assert (
        any(getattr(r, "type", "") == "llm_result" for r in responses)
        or runner.final_llm_resp.completion_text == "hello world"
    )


@pytest.mark.asyncio
async def test_stream_inter_chunk_stall_and_steady_stream_behavior():
    """Mid-stream stall fails over before visible text, errors after visible text, and steady streams succeed."""
    from astrbot.core.provider.provider import Provider

    class _BaseStreamProvider(Provider):
        def __init__(self, cfg: dict, model: str):
            super().__init__(cfg, {})
            self.set_model(model)

        def get_current_key(self) -> str:
            return "test-key"

        def set_key(self, key: str):
            pass

        async def get_models(self) -> list[str]:
            return [self.get_model()]

        async def text_chat(self, **_kwargs) -> LLMResponse:
            return LLMResponse(role="assistant", completion_text="non-stream")

    class _ReasoningOnlyStall(_BaseStreamProvider):
        async def text_chat_stream(self, **_kwargs):
            yield LLMResponse(
                role="assistant",
                reasoning_content="thinking...",
                is_chunk=True,
            )
            await asyncio.Future()

    class _VisibleThenStall(_BaseStreamProvider):
        async def text_chat_stream(self, **_kwargs):
            yield LLMResponse(
                role="assistant", completion_text="partial ", is_chunk=True
            )
            await asyncio.Future()

    class _SteadyMultiChunk(_BaseStreamProvider):
        async def text_chat_stream(self, **_kwargs):
            for idx in range(4):
                await asyncio.sleep(0.03)
                yield LLMResponse(
                    role="assistant", completion_text=f"p{idx} ", is_chunk=True
                )
            yield LLMResponse(role="assistant", completion_text="done", is_chunk=False)

    class _HealthyFallback(_BaseStreamProvider):
        async def text_chat_stream(self, **_kwargs):
            yield LLMResponse(
                role="assistant", completion_text="recovered", is_chunk=False
            )

    fallback = _HealthyFallback(
        {
            "id": "healthy-fb",
            "stream_first_chunk_timeout": 2.0,
            "stream_stall_timeout": 2.0,
        },
        "gemini-3.8-flash",
    )

    # Case 1: reasoning-only delta followed by stall -> clean failover to fallback
    runner1 = ToolLoopAgentRunner()
    await runner1.reset(
        provider=_ReasoningOnlyStall(
            {
                "id": "reasoning-stall",
                "stream_first_chunk_timeout": 0.2,
                "stream_stall_timeout": 0.08,
            },
            "gemini-4-hydrogen",
        ),
        request=ProviderRequest(prompt="hi"),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )
    _ = [r async for r in runner1.step()]
    assert runner1.final_llm_resp is not None
    assert runner1.final_llm_resp.role == "assistant"
    assert runner1.final_llm_resp.completion_text == "recovered"
    assert runner1.provider.provider_config["id"] == "healthy-fb"

    # Case 2: visible text emitted followed by stall -> clean interrupted error (never hangs!)
    runner2 = ToolLoopAgentRunner()
    await runner2.reset(
        provider=_VisibleThenStall(
            {
                "id": "visible-stall",
                "stream_first_chunk_timeout": 0.2,
                "stream_stall_timeout": 0.08,
            },
            "gemini-4-hydrogen",
        ),
        request=ProviderRequest(prompt="hi"),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )
    out2 = [r async for r in runner2.step()]
    err_text = (
        runner2.final_llm_resp.completion_text
        if runner2.final_llm_resp is not None
        else " ".join(str(getattr(r, "data", "")) for r in out2)
    )
    assert "interrupted" in (err_text or "").lower()

    # Case 3: steady stream exceeding single stall interval in total duration completes cleanly
    runner3 = ToolLoopAgentRunner()
    await runner3.reset(
        provider=_SteadyMultiChunk(
            {
                "id": "steady-ok",
                "stream_first_chunk_timeout": 0.2,
                "stream_stall_timeout": 0.09,
            },
            "gemini-4-hydrogen",
        ),
        request=ProviderRequest(prompt="hi"),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )
    _ = [r async for r in runner3.step()]
    assert runner3.final_llm_resp is not None
    assert runner3.final_llm_resp.role == "assistant"
    assert runner3.final_llm_resp.completion_text == "done"


def test_provider_health_tracker_demotes_backs_off_probes_and_resets():
    """ProviderHealthTracker demotes stalled primaries, isolates half-open probes, and ignores 400s."""
    from astrbot.core.provider.health import ProviderHealthTracker

    tracker = ProviderHealthTracker(
        max_cooldown_seconds=600.0, probe_lease_seconds=30.0
    )
    p1 = SimpleNamespace(
        provider_config={"id": "sta1n/primary", "provider_stall_cooldown_seconds": 180}
    )
    p2 = SimpleNamespace(
        provider_config={"id": "sta1n/asp", "provider_stall_cooldown_seconds": 180}
    )

    # HTTP 400 client error must NEVER open cooldown
    err_400 = SimpleNamespace(status_code=400)
    assert tracker.record_failure(p1, RuntimeError("bad request"), now=100.0) == 0.0
    bad_req = type("ClientErr", (Exception,), {"status_code": 400})()
    assert tracker.record_failure(p1, bad_req, now=100.0) == 0.0
    assert err_400.status_code == 400

    # TimeoutError opens 180s cooldown and demotes p1 behind p2 (never drops p1!)
    assert tracker.record_failure(p1, TimeoutError("stall"), now=100.0) == 180.0
    ordered, probed = tracker.demote_cooled_down([p1, p2], now=150.0)
    assert [p.provider_config["id"] for p in ordered] == ["sta1n/asp", "sta1n/primary"]
    assert probed == set()

    # After cooldown expires (t=285), exactly ONE concurrent caller probes p1
    ordered_probe, probed1 = tracker.demote_cooled_down([p1, p2], now=285.0)
    assert [p.provider_config["id"] for p in ordered_probe] == [
        "sta1n/primary",
        "sta1n/asp",
    ]
    assert id(p1) in probed1
    ordered_concurrent, probed2 = tracker.demote_cooled_down([p1, p2], now=286.0)
    assert [p.provider_config["id"] for p in ordered_concurrent] == [
        "sta1n/asp",
        "sta1n/primary",
    ]
    assert probed2 == set()

    # Consecutive probe failure doubles cooldown (180 -> 360 -> capped at 600)
    assert tracker.record_failure(p1, TimeoutError("stall2"), now=290.0) == 360.0
    assert tracker.record_failure(p1, TimeoutError("stall3"), now=700.0) == 600.0

    # Reloaded provider instance clears stale cooldown immediately
    p1_reloaded = SimpleNamespace(
        provider_config={"id": "sta1n/primary", "provider_stall_cooldown_seconds": 180}
    )
    ordered_reload, _ = tracker.demote_cooled_down([p1_reloaded, p2], now=705.0)
    assert [p.provider_config["id"] for p in ordered_reload] == [
        "sta1n/primary",
        "sta1n/asp",
    ]

    # Cooldown = 0 disables demotion cleanly
    p_off = SimpleNamespace(
        provider_config={"id": "no-cooldown", "provider_stall_cooldown_seconds": 0}
    )
    assert tracker.record_failure(p_off, TimeoutError("stall"), now=800.0) == 0.0
    ordered_off, _ = tracker.demote_cooled_down([p_off, p2], now=801.0)
    assert [p.provider_config["id"] for p in ordered_off] == [
        "no-cooldown",
        "sta1n/asp",
    ]


@pytest.mark.asyncio
async def test_runner_soft_circuit_breaker_skips_stalled_primary_on_next_turn_and_keeps_last_resort():
    """After a primary stall on Turn 1, Turn 2 routes directly to fallback; primary remains last resort."""
    from astrbot.core.provider.health import ProviderHealthTracker
    from astrbot.core.provider.provider import Provider

    tracker = ProviderHealthTracker()

    class _BaseProvider(Provider):
        def __init__(self, cfg: dict, model: str):
            super().__init__(cfg, {})
            self.set_model(model)
            self.calls = 0

        def get_current_key(self) -> str:
            return "k"

        def set_key(self, key: str):
            pass

        async def get_models(self) -> list[str]:
            return [self.get_model()]

        async def text_chat(self, **_kwargs) -> LLMResponse:
            return LLMResponse(role="assistant", completion_text="ok")

    class _FlakyPrimary(_BaseProvider):
        should_hang = True

        async def text_chat_stream(self, **_kwargs):
            self.calls += 1
            if self.should_hang:
                await asyncio.Future()
            yield LLMResponse(
                role="assistant", completion_text="from-primary", is_chunk=False
            )

    class _FallbackProvider(_BaseProvider):
        should_fail = False

        async def text_chat_stream(self, **_kwargs):
            self.calls += 1
            if self.should_fail:
                raise ConnectionError("fallback down")
            yield LLMResponse(
                role="assistant", completion_text="from-fallback", is_chunk=False
            )

    primary = _FlakyPrimary(
        {
            "id": "cb-primary",
            "stream_first_chunk_timeout": 0.06,
            "stream_stall_timeout": 0.06,
            "provider_stall_cooldown_seconds": 180,
        },
        "gemini-4-hydrogen",
    )
    fallback = _FallbackProvider(
        {
            "id": "cb-fallback",
            "stream_first_chunk_timeout": 2.0,
            "stream_stall_timeout": 2.0,
        },
        "[ASP]gemini-4-hydrogen",
    )

    # Turn 1: primary stalls -> fails over to fallback & enters cooldown
    runner1 = ToolLoopAgentRunner()
    runner1._provider_health_tracker = tracker
    await runner1.reset(
        provider=primary,
        request=ProviderRequest(prompt="turn 1"),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )
    _ = [r async for r in runner1.step()]
    assert runner1.final_llm_resp is not None
    assert runner1.final_llm_resp.completion_text == "from-fallback"
    assert primary.calls == 1
    assert fallback.calls == 1

    # Turn 2: immediately routes to fallback with ZERO wasted wait on cooled-down primary!
    runner2 = ToolLoopAgentRunner()
    runner2._provider_health_tracker = tracker
    await runner2.reset(
        provider=primary,
        request=ProviderRequest(prompt="turn 2"),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )
    _ = [r async for r in runner2.step()]
    assert runner2.final_llm_resp is not None
    assert runner2.final_llm_resp.completion_text == "from-fallback"
    assert primary.calls == 1
    assert fallback.calls == 2

    # Turn 3: if fallback fails, demoted primary is STILL attempted as last resort and recovers!
    fallback.should_fail = True
    primary.should_hang = False
    runner3 = ToolLoopAgentRunner()
    runner3._provider_health_tracker = tracker
    await runner3.reset(
        provider=primary,
        request=ProviderRequest(prompt="turn 3"),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=True,
        fallback_providers=[fallback],
    )
    _ = [r async for r in runner3.step()]
    assert runner3.final_llm_resp is not None
    assert runner3.final_llm_resp.completion_text == "from-primary"
    assert primary.calls == 2


@pytest.mark.asyncio
async def test_gif_caption_and_gemini_normalize_transcode_animated_gif(tmp_path):
    """Both GroupChatContext.get_image_caption and ProviderGoogleGenAI transcode animated GIFs to JPEG."""
    import base64
    import io
    from pathlib import Path
    from unittest.mock import MagicMock

    from PIL import Image as PILImage

    from astrbot.api.message_components import Image
    from astrbot.builtin_stars.astrbot.group_chat_context import GroupChatContext
    from astrbot.core.provider.provider import Provider
    from astrbot.core.provider.sources.gemini_source import ProviderGoogleGenAI
    from astrbot.core.utils.media_utils import detect_image_mime_type

    # Build a real 2-frame animated GIF
    gif_buf = io.BytesIO()
    f1 = PILImage.new("RGB", (64, 64), (255, 0, 0))
    f2 = PILImage.new("RGB", (64, 64), (0, 0, 255))
    f1.save(
        gif_buf, format="GIF", save_all=True, append_images=[f2], duration=100, loop=0
    )
    gif_bytes = gif_buf.getvalue()
    assert detect_image_mime_type(gif_bytes) == "image/gif"
    gif_path = tmp_path / "anim.gif"
    gif_path.write_bytes(gif_bytes)

    # 1. GroupChatContext.get_image_caption normalizes GIF -> JPEG preview and cleans up temp file
    seen_caption_paths: list[str] = []
    seen_mimes: list[str | None] = []

    async def fake_text_chat(prompt: str, **kwargs):
        urls = kwargs.get("image_urls") or []
        assert len(urls) == 1
        seen_caption_paths.append(urls[0])
        seen_mimes.append(detect_image_mime_type(Path(urls[0]).read_bytes()))
        return LLMResponse(role="assistant", completion_text="红蓝切换动图")

    fake_provider = MagicMock(spec=Provider, text_chat=fake_text_chat)
    fake_ctx = MagicMock()
    fake_ctx.get_provider_by_id.return_value = fake_provider
    fake_ctx.get_config.return_value = {
        "provider_settings": {
            "image_compress_options": {"max_size": 512},
            "model_image_max_bytes_kb": 1024,
            "image_caption_prompt": "desc",
        },
        "provider_ltm_settings": {
            "image_caption": True,
            "image_caption_provider_id": "vision",
            "image_caption_prompt": "desc",
            "group_message_max_cnt": 50,
            "active_reply": {
                "enable": False,
                "method": "possibility_reply",
                "possibility_reply": 0.0,
                "whitelist": [],
            },
        },
    }
    gcc = GroupChatContext(MagicMock(), fake_ctx)
    caption = await gcc.get_image_caption(str(gif_path), "vision", "desc")
    assert caption == "红蓝切换动图"
    assert seen_mimes == ["image/jpeg"]
    # Temporary montage file must be cleaned up automatically
    assert not Path(seen_caption_paths[0]).exists()

    # 1b. _format_message appends fallback " [Image]" when captioning raises
    async def failing_text_chat(*_a, **_kw):
        raise RuntimeError("vision error")

    fake_ctx.get_provider_by_id.return_value = MagicMock(
        spec=Provider, text_chat=failing_text_chat
    )
    fake_event = MagicMock()
    fake_event.unified_msg_origin = "onebot:GroupMessage:123"
    fake_event.message_obj.sender.nickname = "Tester"
    fake_event.get_messages.return_value = [Image.fromFileSystem(str(gif_path))]
    formatted = await gcc._format_message(fake_event, gcc.cfg(fake_event))
    assert "[Image]" in formatted

    # 2. ProviderGoogleGenAI transcodes raw image/gif data URI to image/jpeg
    gemini = object.__new__(ProviderGoogleGenAI)
    gemini.provider_settings = {
        "image_compress_options": {"max_size": 512},
        "model_image_max_bytes_kb": 1024,
    }
    out_bytes, out_mime = await gemini._normalize_gemini_image_bytes(
        gif_bytes, "image/gif"
    )
    assert out_mime == "image/jpeg"
    assert detect_image_mime_type(out_bytes) == "image/jpeg"

    data_uri = f"data:image/gif;base64,{base64.b64encode(gif_bytes).decode('ascii')}"
    assembled = await gemini.assemble_context("describe", image_urls=[data_uri])
    img_parts = [
        p
        for p in assembled["content"]
        if isinstance(p, dict) and p.get("type") == "image_url"
    ]
    assert len(img_parts) == 1
    assert img_parts[0]["image_url"]["url"].startswith("data:image/jpeg;base64,")


@pytest.mark.asyncio
async def test_usage_guard_uses_outbound_projected_contexts_and_preserves_proxy_defense(
    monkeypatch: pytest.MonkeyPatch,
):
    """Outbound wire projection prevents phantom underreport warnings while keeping real proxy guards."""
    from astrbot.core.agent.context.config import ContextConfig
    from astrbot.core.agent.context.manager import ContextManager
    from astrbot.core.agent.context.token_counter import EstimateTokenCounter
    from astrbot.core.agent.message import ThinkPart
    from astrbot.core.agent.runners import tool_loop_agent_runner as runner_mod
    from astrbot.core.provider.entities import TokenUsage

    # Build raw unprojected history (~100k tokens of historical thinking + tool payloads)
    raw_history = [
        Message(
            role="assistant",
            content=[
                ThinkPart(think="思" * 40_000),
                TextPart(text="好的，我知道了。"),
            ],
        ),
        Message(role="tool", tool_call_id="c1", content="数" * 120_000),
        Message(role="user", content="现在几点了？"),
    ]
    projected_wire_dict = [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "好的，我知道了。"}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "[condensed handle=h1]"},
        {"role": "user", "content": "现在几点了？" + ("聊" * 50_000)},
    ]

    # Verify EstimateTokenCounter supports dict messages & parts directly
    counter = EstimateTokenCounter()
    raw_est = counter.count_tokens(raw_history)
    wire_est = counter.count_tokens(projected_wire_dict)
    assert raw_est > 90_000
    assert 25_000 <= wire_est <= 35_000

    class _FakeProvider:
        def __init__(self, reported_input: int, reported_output: int = 64) -> None:
            self.provider_config = {"id": "fake-primary"}
            self.reported_input = reported_input
            self.reported_output = reported_output

        def get_model(self) -> str:
            return "fake-model"

        def meta(self):
            return SimpleNamespace(id="fake-primary", type="gemini", model="fake-model")

        async def text_chat(self, **kwargs):
            resp = LLMResponse(role="assistant", completion_text="现在六点了。")
            resp.usage = TokenUsage(
                input_other=self.reported_input,
                input_cached=0,
                output=self.reported_output,
            )
            resp.context_token_usage = self.reported_input + self.reported_output
            return resp

    warnings: list[str] = []
    monkeypatch.setattr(
        runner_mod.logger,
        "warning",
        lambda msg, *args, **kw: warnings.append(msg % args if args else str(msg)),
    )
    runner_mod.ToolLoopAgentRunner._suspect_usage_warn_at.clear()

    # Case 1: Wire-projected turn reports accurate 30_000 tokens (vs raw 96_000).
    # Must NOT trip underreport_suspect, warn, or inflate conversation.token_usage!
    conv = SimpleNamespace(cid="cid-proj-1", token_usage=0)
    req = ProviderRequest(prompt="现在几点了？", conversation=conv)
    runner = ToolLoopAgentRunner()
    await runner.reset(
        provider=_FakeProvider(reported_input=30_000),
        request=req,
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=False,
    )
    runner.run_context.messages = list(raw_history)
    orig_recorded = runner._recorded_responses

    async def projected_recorded(payload, *, contexts, streaming, **kwargs):
        async for item in orig_recorded(
            payload, contexts=projected_wire_dict, streaming=streaming, **kwargs
        ):
            yield item

    runner._recorded_responses = projected_recorded  # type: ignore[method-assign]
    _ = [r async for r in runner.step()]

    assert not any("Suspect provider token usage" in w for w in warnings)
    assert runner.stats.current_context_tokens == 30_000
    assert conv.token_usage == 30_064
    # Next turn ContextManager.process must trust validated wire token_usage without overriding to raw_est
    mgr = ContextManager(ContextConfig(max_context_tokens=150_000))
    mgr.allow_underreport_guard = not runner._has_outbound_context_projection()
    assert mgr.allow_underreport_guard is False
    assert (
        mgr._count_context_tokens(raw_history, trusted_token_usage=conv.token_usage)
        == 30_064
    )

    # Case 2: Genuinely underreporting proxy (reports 500 vs actual 30_000 wire payload)
    # MUST STILL trip underreport_suspect and guard at the actual wire estimate (~30k, NOT raw 96k)!
    warnings.clear()
    runner_mod.ToolLoopAgentRunner._suspect_usage_warn_at.clear()
    conv2 = SimpleNamespace(cid="cid-proj-2", token_usage=0)
    req2 = ProviderRequest(prompt="现在几点了？", conversation=conv2)
    runner2 = ToolLoopAgentRunner()
    await runner2.reset(
        provider=_FakeProvider(reported_input=500),
        request=req2,
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=False,
    )
    runner2.run_context.messages = list(raw_history)
    orig_recorded2 = runner2._recorded_responses

    async def projected_recorded2(payload, *, contexts, streaming, **kwargs):
        async for item in orig_recorded2(
            payload, contexts=projected_wire_dict, streaming=streaming, **kwargs
        ):
            yield item

    runner2._recorded_responses = projected_recorded2  # type: ignore[method-assign]
    _ = [r async for r in runner2.step()]

    assert any("Suspect provider token usage" in w for w in warnings)
    assert conv2.token_usage == wire_est
    assert conv2.token_usage < raw_est // 2

    # Case 3: Inter-round outbound shrinking (e.g., HD image evicted between rounds)
    # must NOT falsely trip non_monotonic_suspect when outbound wire estimate drops.
    warnings.clear()
    runner_mod.ToolLoopAgentRunner._suspect_usage_warn_at.clear()
    conv3 = SimpleNamespace(cid="cid-proj-3", token_usage=0)
    smaller_wire = [
        {"role": "assistant", "content": "好的。"},
        {"role": "user", "content": "聊" * 40_000},
    ]
    smaller_est = counter.count_tokens(smaller_wire)
    assert smaller_est < wire_est
    req3 = ProviderRequest(prompt="现在几点了？", conversation=conv3)
    runner3 = ToolLoopAgentRunner()
    await runner3.reset(
        provider=_FakeProvider(reported_input=smaller_est),
        request=req3,
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=False,
    )
    runner3.run_context.messages = list(raw_history)
    runner3._last_reported_input_tokens = wire_est
    runner3._last_effective_input_tokens = wire_est
    runner3._last_outbound_local_est = wire_est
    runner3._pending_appended_tokens = 1200
    orig_recorded3 = runner3._recorded_responses

    async def projected_recorded3(payload, *, contexts, streaming, **kwargs):
        async for item in orig_recorded3(
            payload, contexts=smaller_wire, streaming=streaming, **kwargs
        ):
            yield item

    runner3._recorded_responses = projected_recorded3  # type: ignore[method-assign]
    _ = [r async for r in runner3.step()]

    assert not any("Suspect provider token usage" in w for w in warnings)
    assert runner3.stats.current_context_tokens == smaller_est
    assert conv3.token_usage == smaller_est + 64


@pytest.mark.asyncio
async def test_underreport_guard_avoids_false_positive_on_high_compression_gemini_and_images(
    monkeypatch,
):
    """Calibrated underreport floor prevents 2x false inflation on Gemini 40K-43K + 11 images while catching real bad relays."""
    from astrbot.core.agent.context.token_counter import EstimateTokenCounter
    from astrbot.core.agent.hooks import BaseAgentRunHooks
    from astrbot.core.agent.run_context import ContextWrapper
    from astrbot.core.agent.runners.tool_loop_agent_runner import ToolLoopAgentRunner
    from astrbot.core.agent.runners.tool_loop_agent_runner import (
        logger as runner_logger,
    )
    from astrbot.core.agent.tool_executor import BaseFunctionToolExecutor
    from astrbot.core.provider.entities import LLMResponse, ProviderRequest, TokenUsage

    counter = EstimateTokenCounter()
    # Replicate exact live L53690/L53874 profile: ~200K mixed CJK/ASCII chars + 11 images
    # -> EstimateTokenCounter local_est ~84K-87K while Gemini bills ~40.6K-43.2K tokens.
    live_wire_msgs = [
        {"role": "system", "content": "S" * 32_763},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "中" * 52_000 + "a" * 116_000},
                *[
                    {"type": "image_url", "image_url": {"url": f"https://img/{i}.png"}}
                    for i in range(11)
                ],
            ],
        },
    ]
    local_est, floor, substantial = counter.estimate_usage_bounds(live_wire_msgs)
    assert 80_000 <= local_est <= 92_000
    assert substantial is True
    assert floor < 30_000
    # 1. Counter itself must trust legitimate Gemini 40,623 & 43,179 reports without doubling to 84K
    assert counter.count_tokens(live_wire_msgs, trusted_token_usage=40_623) == 40_623
    assert counter.count_tokens(live_wire_msgs, trusted_token_usage=43_179) == 43_179
    # 2. Image-heavy small text turn (11 images + 200 text tokens -> local_est ~8,615)
    #    must accept Gemini (~3,038) & OpenAI low-detail (~1,135), yet still catch 50-token bad relay
    img_heavy = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "a" * 670},
                *[
                    {"type": "image_url", "image_url": {"url": f"https://img/{i}.png"}}
                    for i in range(11)
                ],
            ],
        }
    ]
    assert counter.count_tokens(img_heavy, trusted_token_usage=3_038) == 3_038
    assert counter.count_tokens(img_heavy, trusted_token_usage=1_135) == 1_135
    assert counter.count_tokens(img_heavy, trusted_token_usage=50) >= 8_500

    # 3. Full ToolLoopAgentRunner step: Gemini 40,623/59 and 43,179/78 must NOT warn or double
    class _DummyExecutor(BaseFunctionToolExecutor):
        async def execute(self, tool, run_context, **tool_args):
            if False:
                yield None

    class _MockProvider:
        def __init__(self, reported_input: int, reported_output: int):
            self.reported_input = reported_input
            self.reported_output = reported_output
            self.provider_config = {"id": "sta1n/gemini-4-hydrogen"}
            self.meta = lambda: SimpleNamespace(
                id="sta1n/gemini-4-hydrogen", model="gemini-4-hydrogen"
            )

        def get_model(self) -> str:
            return "gemini-4-hydrogen"

        async def text_chat(self, **kwargs):
            resp = LLMResponse(role="assistant", completion_text="嗯。")
            resp.usage = TokenUsage(
                input_other=self.reported_input,
                input_cached=0,
                output=self.reported_output,
            )
            resp.context_token_usage = self.reported_input + self.reported_output
            return resp

    warnings: list[str] = []
    monkeypatch.setattr(
        runner_logger,
        "warning",
        lambda msg, *args, **kw: warnings.append(msg % args if args else str(msg)),
    )

    for rep_in, rep_out in ((40_623, 59), (43_179, 78)):
        warnings.clear()
        conv = SimpleNamespace(cid=f"cid-gem-{rep_in}", token_usage=0)
        runner = ToolLoopAgentRunner()
        await runner.reset(
            provider=_MockProvider(rep_in, rep_out),
            request=ProviderRequest(prompt="hi", conversation=conv),
            run_context=ContextWrapper(context=SimpleNamespace(event=None)),
            tool_executor=_DummyExecutor(),
            agent_hooks=BaseAgentRunHooks(),
            streaming=False,
        )
        orig_rec = runner._recorded_responses

        async def _proj_rec(payload, *, contexts, streaming, _orig=orig_rec, **kwargs):
            async for item in _orig(
                payload, contexts=live_wire_msgs, streaming=streaming, **kwargs
            ):
                yield item

        runner._recorded_responses = _proj_rec  # type: ignore[method-assign]
        _ = [r async for r in runner.step()]
        assert not any("Suspect provider token usage" in w for w in warnings)
        assert conv.token_usage == rep_in + rep_out
        assert runner.stats.current_context_tokens == rep_in

    # 4. Genuinely broken relay reporting 500 tokens on the exact same 84K wire payload MUST still be caught!
    warnings.clear()
    ToolLoopAgentRunner._suspect_usage_warn_at.clear()
    conv_bad = SimpleNamespace(cid="cid-bad-relay", token_usage=0)
    runner_bad = ToolLoopAgentRunner()
    await runner_bad.reset(
        provider=_MockProvider(500, 64),
        request=ProviderRequest(prompt="hi", conversation=conv_bad),
        run_context=ContextWrapper(context=SimpleNamespace(event=None)),
        tool_executor=_DummyExecutor(),
        agent_hooks=BaseAgentRunHooks(),
        streaming=False,
    )
    orig_bad = runner_bad._recorded_responses

    async def _proj_bad(payload, *, contexts, streaming, **kwargs):
        async for item in orig_bad(
            payload, contexts=live_wire_msgs, streaming=streaming, **kwargs
        ):
            yield item

    runner_bad._recorded_responses = _proj_bad  # type: ignore[method-assign]
    _ = [r async for r in runner_bad.step()]
    assert any("Suspect provider token usage" in w for w in warnings)
    assert conv_bad.token_usage == local_est
