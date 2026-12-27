import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, call

import pytest
from aiocqhttp import Event
from aiocqhttp.exceptions import ActionFailed

import astrbot.api  # noqa: F401  # Initialize API before platform adapters.
from astrbot.core.message.components import At, File
from astrbot.core.platform.sources.aiocqhttp import (
    aiocqhttp_platform_adapter as adapter_mod,
)
from astrbot.core.platform.sources.aiocqhttp.aiocqhttp_platform_adapter import (
    AiocqhttpAdapter,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("message_type", ["group", "private"])
@pytest.mark.parametrize("leading_text", [False, True])
async def test_each_file_segment_resolves_its_own_id(message_type, leading_text):
    segments = [
        {"type": "file", "data": {"file_id": "first", "file": "first.pdf"}},
        {"type": "file", "data": {"file_id": "second", "file": "second.xlsx"}},
    ]
    if leading_text:
        segments.insert(0, {"type": "text", "data": {"text": "Read these"}})
    event = Event.from_payload(
        {
            "post_type": "message",
            "message_type": message_type,
            "self_id": 123,
            "user_id": 456,
            "group_id": 789,
            "sender": {"user_id": 456, "nickname": "Tester"},
            "message_id": 1,
            "message": segments,
        }
    )
    adapter = AiocqhttpAdapter.__new__(AiocqhttpAdapter)
    adapter.bot = SimpleNamespace(
        call_action=AsyncMock(
            side_effect=[
                {"url": "https://example.com/first", "file_name": "first.pdf"},
                {"url": "https://example.com/second", "file_name": "second.xlsx"},
            ]
        )
    )
    result = await adapter._convert_handle_message_event(event)
    extra = {"group_id": 789} if message_type == "group" else {}
    adapter.bot.call_action.assert_has_awaits(
        [
            call(
                action=f"get_{message_type}_file_url",
                file_id=file_id,
                self_id=123,
                **extra,
            )
            for file_id in ["first", "second"]
        ]
    )
    files = [part for part in result.message if isinstance(part, File)]
    assert [(part.name, part.url) for part in files] == [
        ("first.pdf", "https://example.com/first"),
        ("second.xlsx", "https://example.com/second"),
    ]


def test_wsr_reconnect_old_disconnect_does_not_evict_new_api_client(monkeypatch):
    import asyncio

    bot = AiocqhttpAdapter(
        {"id": "t", "ws_reverse_host": "127.0.0.1", "ws_reverse_port": 6199},
        {},
        asyncio.Queue(),
    ).bot
    old_ws, new_ws = object(), object()
    bot._wsr_api_clients["123"] = new_ws
    for ws, expected in ((old_ws, new_ws), (new_ws, None)):
        monkeypatch.setattr(
            adapter_mod,
            "websocket",
            SimpleNamespace(
                _get_current_object=lambda w=ws: w, headers={"X-Self-ID": "123"}
            ),
        )
        bot._remove_wsr_api_client()
        assert bot._wsr_api_clients.get("123") is expected


@pytest.mark.asyncio
async def test_at_segment_preserved_when_group_member_lookup_fails():
    event = Event.from_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 123,
            "user_id": 456,
            "group_id": 789,
            "sender": {"user_id": 456, "nickname": "Tester"},
            "message_id": 2,
            "message": [
                {"type": "at", "data": "bad"},
                {"type": "at", "data": {"qq": "abc"}},
                {"type": "at", "data": {"qq": "123"}},
                {"type": "at", "data": {"qq": "999999"}},
                {"type": "at", "data": {"qq": "888888"}},
                {"type": "text", "data": {"text": " hello"}},
            ],
        }
    )

    async def fake_call_action(*, action, user_id=None, **kwargs):
        if action == "get_group_member_info" and user_id == 888888:
            return {"card": "", "nickname": "Alice"}
        raise ActionFailed({"status": "failed", "retcode": 1200})

    adapter = AiocqhttpAdapter.__new__(AiocqhttpAdapter)
    adapter.bot = SimpleNamespace(call_action=AsyncMock(side_effect=fake_call_action))
    result = await adapter._convert_handle_message_event(event)

    assert adapter.bot.call_action.await_count == 4
    assert [(str(p.qq), p.name) for p in result.message if isinstance(p, At)] == [
        ("123", ""),
        ("999999", ""),
        ("888888", "Alice"),
    ]
    assert result.message_str == " @Alice(888888) hello"

    adapter.bot = SimpleNamespace(
        call_action=AsyncMock(side_effect=asyncio.CancelledError)
    )
    with pytest.raises(asyncio.CancelledError):
        await adapter._convert_handle_message_event(event)


@pytest.mark.asyncio
async def test_file_metadata_parsing_and_lazy_url_refresher():
    def _file(data: dict) -> dict:
        return {"type": "file", "data": data}

    group_event = Event.from_payload(
        {
            "post_type": "message",
            "message_type": "group",
            "self_id": 123,
            "user_id": 456,
            "group_id": 789,
            "sender": {"user_id": 456, "nickname": "Tester"},
            "message_id": 10,
            "message": [
                _file(
                    {
                        "url": "https://example.com/a",
                        "file_name": "a.bin",
                        "file_id": "f1",
                        "file_size": "",
                        "size": "2048",
                        "busid": "102",
                    }
                ),
                _file(
                    {
                        "url": "https://example.com/b",
                        "name": "b.bin",
                        "id": "f2",
                        "file_size": None,
                        "size": 4096,
                        "busid": True,
                    }
                ),
                _file(
                    {
                        "url": "https://example.com/c",
                        "file": "c.bin",
                        "file_size": True,
                        "size": False,
                    }
                ),
                _file({"id": "nap-id", "file": "nap.pdf"}),
            ],
        }
    )
    adapter = AiocqhttpAdapter.__new__(AiocqhttpAdapter)
    adapter.bot = SimpleNamespace(
        call_action=AsyncMock(
            side_effect=[
                {"url": "https://example.com/nap", "file_name": "nap.pdf"},
                {"url": "https://example.com/a-fresh"},
                {"url": "https://example.com/b-fresh"},
            ]
        )
    )
    res = await adapter._convert_handle_message_event(group_event)
    files = [part for part in res.message if isinstance(part, File)]
    assert [(f.name, f.file_id, f.file_size) for f in files] == [
        ("a.bin", "f1", 2048),
        ("b.bin", "f2", 4096),
        ("c.bin", None, None),
        ("nap.pdf", "nap-id", None),
    ]
    assert files[2]._url_refresher is None
    assert await files[0]._url_refresher() == "https://example.com/a-fresh"
    assert await files[1]._url_refresher() == "https://example.com/b-fresh"
    adapter.bot.call_action.assert_has_awaits(
        [
            call(
                action="get_group_file_url", file_id="nap-id", self_id=123, group_id=789
            ),
            call(
                action="get_group_file_url",
                file_id="f1",
                self_id=123,
                group_id=789,
                busid=102,
            ),
            call(action="get_group_file_url", file_id="f2", self_id=123, group_id=789),
        ]
    )

    private_reply_event = Event.from_payload(
        {
            "post_type": "message",
            "message_type": "private",
            "self_id": 123,
            "user_id": 456,
            "sender": {"user_id": 456, "nickname": "Peer"},
            "message_id": 20,
            "message": [{"type": "reply", "data": {"id": "19"}}],
        }
    )

    async def fake_private_action(*, action, **kwargs):
        if action == "get_msg":
            return {
                "message_type": "private",
                "self_id": 123,
                "user_id": 123,
                "sender": {"user_id": 123, "nickname": "Bot"},
                "message_id": 19,
                "time": 1,
                "message": [
                    _file(
                        {
                            "url": "https://example.com/q",
                            "file_name": "q.mp3",
                            "file_id": "qf1",
                            "file_hash": "h1",
                        }
                    )
                ],
            }
        assert action == "get_private_file_url"
        assert kwargs == {
            "file_id": "qf1",
            "self_id": 123,
            "file_hash": "h1",
            "user_id": 456,
        }
        return {"url": "https://example.com/q-fresh"}

    adapter.bot = SimpleNamespace(
        call_action=AsyncMock(side_effect=fake_private_action)
    )
    priv_res = await adapter._convert_handle_message_event(private_reply_event)
    quoted_file = priv_res.message[0].chain[0]
    assert isinstance(quoted_file, File)
    assert await quoted_file._url_refresher() == "https://example.com/q-fresh"
