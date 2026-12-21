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
