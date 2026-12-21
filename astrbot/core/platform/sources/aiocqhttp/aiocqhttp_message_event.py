import asyncio
import re
from collections.abc import AsyncGenerator, Awaitable
from dataclasses import dataclass
from typing import Any, Literal

from aiocqhttp import CQHttp, Event
from aiocqhttp.exceptions import ApiNotAvailable, Error

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageChain
from astrbot.api.message_components import (
    ActionRow,
    At,
    BaseMessageComponent,
    Button,
    File,
    Image,
    Node,
    Nodes,
    Plain,
    Record,
    Video,
)
from astrbot.api.platform import Group, MessageMember
from astrbot.core.platform.astr_message_event import MessageDeliveryError


@dataclass(slots=True)
class OneBotSendAttempt:
    """One action result, without recipient or message contents."""

    state: Literal["pending", "returned", "unavailable", "unknown", "cancelled"] = (
        "pending"
    )
    message_id: int | str | None = None
    retcode: int | None = None
    error_type: str | None = None


class AiocqhttpMessageEvent(AstrMessageEvent):
    supports_send_receipts = True

    def __init__(
        self,
        message_str,
        message_obj,
        platform_meta,
        session_id,
        bot: CQHttp,
    ) -> None:
        super().__init__(message_str, message_obj, platform_meta, session_id)
        self.bot = bot
        self.delivery_attempts: list[OneBotSendAttempt] = []

    @staticmethod
    async def _from_segment_to_dict(segment: BaseMessageComponent) -> dict:
        """修复部分字段"""
        if isinstance(segment, Image | Record):
            # For Image and Record segments, we convert them to base64
            bs64 = await segment.convert_to_base64()
            return {
                "type": segment.type.lower(),
                "data": {
                    "file": f"base64://{bs64}",
                },
            }
        if isinstance(segment, File):
            # For File segments, we need to handle the file differently
            d = await segment.to_dict()
            file_val = d.get("data", {}).get("file", "")
            if file_val:
                import pathlib

                try:
                    # 使用 pathlib 处理路径，能更好地处理 Windows/Linux 差异
                    path_obj = pathlib.Path(file_val)
                    # 如果是绝对路径且不包含协议头 (://)，则转换为标准的 file: URI
                    if path_obj.is_absolute() and "://" not in file_val:
                        d["data"]["file"] = path_obj.as_uri()
                except Exception:
                    # 如果不是合法路径（例如已经是特定的特殊字符串），则跳过转换
                    pass
            return d
        if isinstance(segment, Video):
            d = await segment.to_dict()
            return d
        # For other segments, we simply convert them to a dict by calling toDict
        return segment.toDict()

    @staticmethod
    async def _parse_onebot_json(message_chain: MessageChain):
        """解析成 OneBot json 格式"""
        ret = []
        for segment in message_chain.chain:
            if isinstance(segment, At):
                # At 组件后插入一个空格，避免与后续文本粘连
                d = await AiocqhttpMessageEvent._from_segment_to_dict(segment)
                ret.append(d)
                ret.append({"type": "text", "data": {"text": " "}})
            elif isinstance(segment, Plain):
                if not segment.text.strip():
                    continue
                d = await AiocqhttpMessageEvent._from_segment_to_dict(segment)
                ret.append(d)
            elif isinstance(segment, ActionRow | Button):
                # OneBot v11 has no portable button segment. Keep URL actions usable
                # as plain links and make callback degradation explicit.
                lines = []
                if isinstance(segment, ActionRow):
                    buttons = segment.buttons
                    if segment.fallback_text and segment.fallback_text.strip():
                        lines.append(segment.fallback_text.strip())
                else:
                    buttons = [segment]

                for button in buttons:
                    if isinstance(button.action, Button.UrlAction):
                        lines.append(f"{button.label}: {button.action.url}")
                    elif isinstance(button.action, Button.CallbackAction):
                        lines.append(f"[Button unavailable] {button.label}")

                if lines:
                    ret.append(
                        {
                            "type": "text",
                            "data": {"text": "\n".join(lines)},
                        }
                    )
            else:
                d = await AiocqhttpMessageEvent._from_segment_to_dict(segment)
                ret.append(d)
        return ret

    @classmethod
    async def _dispatch_send(
        cls,
        bot: CQHttp,
        event: Event | None,
        is_group: bool,
        session_id: str | None,
        messages: list[dict],
    ) -> dict | None:
        # session_id 必须是纯数字字符串
        session_id_int = (
            int(session_id) if session_id and session_id.isdigit() else None
        )
        routing_params = {}
        if isinstance(event, Event) and event.get("self_id"):
            routing_params["self_id"] = event["self_id"]

        if is_group and isinstance(session_id_int, int):
            return await bot.send_group_msg(
                group_id=session_id_int,
                message=messages,
                **routing_params,
            )
        elif not is_group and isinstance(session_id_int, int):
            return await bot.send_private_msg(
                user_id=session_id_int,
                message=messages,
                **routing_params,
            )
        elif isinstance(event, Event):  # 最后兜底
            return await bot.send(event=event, message=messages)
        else:
            raise ValueError("Cannot send a message without a valid OneBot destination")

    @classmethod
    async def send_message(
        cls,
        bot: CQHttp,
        message_chain: MessageChain,
        event: Event | None = None,
        is_group: bool = False,
        session_id: str | None = None,
        *,
        attempts: list[OneBotSendAttempt] | None = None,
    ) -> dict[str, Any] | None:
        """发送消息至 QQ 协议端（aiocqhttp）。

        Args:
            bot (CQHttp): aiocqhttp 机器人实例
            message_chain (MessageChain): 要发送的消息链
            event (Event | None, optional): aiocqhttp 事件对象.
            is_group (bool, optional): 是否为群消息.
            session_id (str | None, optional): 会话 ID（群号或 QQ 号）
            attempts: Per-call results for the owner of this send.

        Returns:
            The platform message ID when exactly one action returned one.
        """
        if attempts is None:
            attempts = []

        async def dispatch(operation: Awaitable) -> None:
            attempt = OneBotSendAttempt()
            attempts.append(attempt)
            try:
                result = await operation
            except asyncio.CancelledError:
                attempt.state = "cancelled"
                raise
            except Exception as exc:
                attempt.error_type = type(exc).__name__
                attempt.state = (
                    "unavailable" if isinstance(exc, ApiNotAvailable) else "unknown"
                )
                details = getattr(exc, "result", None)
                if isinstance(details, dict) and type(details.get("retcode")) is int:
                    attempt.retcode = details["retcode"]
                raise
            attempt.state = "returned"
            if isinstance(result, dict):
                mid = result.get("message_id")
                if type(mid) in (int, str) and str(mid).strip():
                    attempt.message_id = mid

        # 转发消息、文件消息不能和普通消息混在一起发送
        send_one_by_one = any(
            isinstance(seg, Node | Nodes | File) for seg in message_chain.chain
        )
        batches = (
            (MessageChain([part]) for part in message_chain.chain)
            if send_one_by_one
            else (message_chain,)
        )
        for batch in batches:
            if not batch.chain:
                continue
            first = batch.chain[0]
            if isinstance(first, Node | Nodes):
                nodes = Nodes([first]) if isinstance(first, Node) else first
                payload = await nodes.to_dict()
                payload["group_id" if is_group else "user_id"] = session_id
                if isinstance(event, Event) and event.get("self_id"):
                    payload["self_id"] = event["self_id"]
                action = (
                    "send_group_forward_msg" if is_group else "send_private_forward_msg"
                )
                await dispatch(bot.call_action(action, **payload))
                continue
            messages = await cls._parse_onebot_json(batch)
            if not messages:
                continue
            await dispatch(
                cls._dispatch_send(bot, event, is_group, session_id, messages)
            )
            if send_one_by_one and not isinstance(first, File):
                await asyncio.sleep(0.5)
        if len(attempts) == 1 and attempts[0].message_id is not None:
            return {"message_id": attempts[0].message_id}
        return None

    async def send(self, message: MessageChain) -> dict[str, Any] | None:
        """Send one reply and retain one outcome per OneBot action."""
        event = getattr(self.message_obj, "raw_message", None)

        is_group = bool(self.get_group_id())
        session_id = self.get_group_id() if is_group else self.get_sender_id()

        attempts: list[OneBotSendAttempt] = []
        try:
            receipt = await self.send_message(
                bot=self.bot,
                message_chain=message,
                event=event,
                is_group=is_group,
                session_id=session_id,
                attempts=attempts,
            )
        finally:
            if attempts:
                self.response_handled = True
                self.delivery_attempts.extend(attempts)
        if attempts:
            await super().send(message)
        return receipt

    async def send_streaming(
        self,
        generator: AsyncGenerator,
        use_fallback: bool = False,
    ):
        async def emit(chain: MessageChain) -> None:
            try:
                await self.send(chain)
            except (Error, ConnectionError, TimeoutError) as exc:
                raise MessageDeliveryError from exc

        if not use_fallback:
            buffer = None
            async for chain in generator:
                if chain.type in {"break", "agent_stats"} and not chain.chain:
                    continue
                if not buffer:
                    buffer = chain
                else:
                    buffer.chain.extend(chain.chain)
            if not buffer or not buffer.chain:
                return None
            buffer.squash_plain()
            return await emit(buffer)

        text_parts: list[str] = []
        leading_punctuation: list[str] = []
        pattern = re.compile(r"[。？！~…]+")

        async for chain in generator:
            if isinstance(chain, MessageChain):
                for comp in chain.chain:
                    if isinstance(comp, Plain):
                        # Scan new text only; join unfinished fragments when sending.
                        text = comp.text
                        start = 0
                        for match in pattern.finditer(text):
                            if match.start() > start:
                                text_parts.append(text[start : match.start()])
                            if text_parts:
                                sentence = ("".join(text_parts) + match.group()).strip()
                                await emit(MessageChain([Plain(sentence)]))
                                await asyncio.sleep(1.5)  # Rate limit.
                                text_parts.clear()
                                leading_punctuation.clear()
                            else:
                                # Preserve unmatched prefixes until a sentence completes.
                                leading_punctuation.append(match.group())
                            start = match.end()
                        if start < len(text):
                            text_parts.append(text[start:])
                    else:
                        await emit(MessageChain(chain=[comp]))
                        await asyncio.sleep(1.5)  # 限速

        buffer = "".join(leading_punctuation + text_parts).strip()
        if buffer:
            await emit(MessageChain([Plain(buffer)]))

    async def get_group(self, group_id=None, **kwargs):
        """Get OneBot group details while preserving inbound data on failures.

        Args:
            group_id: Optional OneBot group identifier.
            **kwargs: Reserved compatibility arguments.

        Returns:
            Enriched group information, or a basic group when an API is unavailable.
        """
        resolved_group_id = group_id or self.get_group_id()
        if not resolved_group_id:
            return None
        resolved_group_id = str(resolved_group_id)
        api_group_id = (
            int(resolved_group_id) if resolved_group_id.isdigit() else resolved_group_id
        )

        current_group = self.message_obj.group
        group = (
            current_group
            if current_group and current_group.group_id == resolved_group_id
            else Group(group_id=resolved_group_id)
        )

        routing_params = {}
        if getattr(self.message_obj, "self_id", None):
            routing_params["self_id"] = self.message_obj.self_id

        try:
            info = await self.bot.call_action(
                "get_group_info",
                group_id=api_group_id,
                **routing_params,
            )
            if isinstance(info, dict):
                group.group_name = info.get("group_name") or group.group_name
                member_count = info.get("member_count")
                if member_count is not None:
                    try:
                        group.member_count = int(member_count)
                    except (TypeError, ValueError):
                        logger.warning(
                            "[aiocqhttp] Invalid member_count for group %s",
                            resolved_group_id,
                        )
        except Exception as exc:
            logger.warning(
                "[aiocqhttp] Failed to get group information for %s: %s",
                resolved_group_id,
                exc,
            )

        try:
            members = await self.bot.call_action(
                "get_group_member_list",
                group_id=api_group_id,
                **routing_params,
            )
        except Exception as exc:
            logger.warning(
                "[aiocqhttp] Failed to get members for group %s: %s",
                resolved_group_id,
                exc,
            )
            return group
        if not isinstance(members, list):
            return group

        owner_id = None
        admin_ids: list[str] = []
        for member in members:
            if not isinstance(member, dict) or member.get("user_id") is None:
                continue
            if member.get("role") == "owner":
                owner_id = str(member["user_id"])
            if member.get("role") == "admin":
                admin_ids.append(str(member["user_id"]))

        group.group_admins = admin_ids
        group.group_owner = owner_id
        group.members = [
            MessageMember(
                user_id=str(member["user_id"]),
                nickname=member.get("nickname") or member.get("card"),
            )
            for member in members
            if isinstance(member, dict) and member.get("user_id") is not None
        ]
        if group.member_count is None:
            group.member_count = len(group.members)
        return group
