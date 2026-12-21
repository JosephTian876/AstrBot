import asyncio
from collections import Counter, defaultdict, deque
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from datetime import timedelta
from time import monotonic

from astrbot.core import logger
from astrbot.core.config.astrbot_config import RateLimitStrategy
from astrbot.core.message.components import Poke
from astrbot.core.platform.astr_message_event import AstrMessageEvent
from astrbot.core.platform.message_type import MessageType
from astrbot.core.star.filter.event_message_type import EventMessageTypeFilter
from astrbot.core.star.filter.permission import PermissionTypeFilter
from astrbot.core.star.filter.platform_adapter_type import PlatformAdapterTypeFilter
from astrbot.core.utils import session_waiter

from ..context import PipelineContext
from ..stage import Stage, register_stage

_PASSIVE_HANDLER_FILTERS = (
    EventMessageTypeFilter,
    PlatformAdapterTypeFilter,
    PermissionTypeFilter,
)


@register_stage
class RateLimitStage(Stage):
    """Per-session sliding-window rate limiter with idle-session reclamation.

    Passive, unaddressed group messages (messages that did not wake the bot or
    trigger any targeted command/regex/custom/interaction handler) and
    non-interactive blank OneBot v11 notices bypass rate limiting so busy group
    chatter does not starve bot-directed requests.
    """

    def __init__(self) -> None:
        # Per-session request timestamps in monotonic seconds.
        self.event_timestamps: defaultdict[str, deque[float]] = defaultdict(deque)
        # Per-session lock preventing concurrent timestamp mutation.
        self.locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._in_flight: Counter[str] = Counter()
        self._next_cleanup: float | None = None
        # Rate-limit parameters.
        self.rate_limit_count: int = 0
        self.rate_limit_time: timedelta = timedelta(0)
        self.rl_strategy: str = RateLimitStrategy.STALL.value

    async def initialize(self, ctx: PipelineContext) -> None:
        """Initialize rate-limit parameters from platform settings."""
        self.rate_limit_count = ctx.astrbot_config["platform_settings"]["rate_limit"][
            "count"
        ]
        self.rate_limit_time = timedelta(
            seconds=ctx.astrbot_config["platform_settings"]["rate_limit"]["time"],
        )
        self.rl_strategy = ctx.astrbot_config["platform_settings"]["rate_limit"][
            "strategy"
        ]  # stall or discard

    @asynccontextmanager
    async def _session_window(self, umo: str) -> AsyncIterator[deque[float]]:
        """Retire idle windows and keep one lock per session through handoffs."""
        now = monotonic()
        if self._next_cleanup is None or now >= self._next_cleanup:
            window = self.rate_limit_time.total_seconds()
            self._next_cleanup = now + window
            cutoff = now - window
            expired = [
                key
                for key, timestamps in self.event_timestamps.items()
                if key not in self._in_flight
                and (not timestamps or timestamps[-1] < cutoff)
            ]
            for key in expired:
                del self.event_timestamps[key]
                del self.locks[key]

        # A released lock can still have a waiter that has not resumed yet.
        self._in_flight[umo] += 1
        try:
            async with self.locks[umo]:
                yield self.event_timestamps[umo]
        finally:
            self._in_flight[umo] -= 1
            if not self._in_flight[umo]:
                del self._in_flight[umo]

    async def process(
        self,
        event: AstrMessageEvent,
    ) -> None:
        """Enforce rate limiting on actionable events.

        Args:
            event: Incoming message event after waking and access-control checks.
        """
        if self.rate_limit_count <= 0 or self.rate_limit_time <= timedelta(0):
            return

        if self._is_non_interactive_blank_notice(
            event
        ) or self._is_passive_group_observation(event):
            return

        umo = event.unified_msg_origin

        async with self._session_window(umo) as timestamps:
            while True:
                now = monotonic()
                self._remove_expired_timestamps(timestamps, now)

                if self.rate_limit_count <= 0:
                    break
                if len(timestamps) < self.rate_limit_count:
                    timestamps.append(now)
                    break
                next_window_time = timestamps[0] + self.rate_limit_time.total_seconds()
                stall_duration = next_window_time - now + 0.3

                match self.rl_strategy:
                    case RateLimitStrategy.STALL.value:
                        logger.info(
                            f"Session {umo} was rate-limited. Processing will "
                            f"pause for {stall_duration:.2f} seconds according to the "
                            "rate-limit policy.",
                        )
                        await asyncio.sleep(stall_duration)
                    case RateLimitStrategy.DISCARD.value:
                        logger.info(
                            f"Session {umo} was rate-limited. This request was "
                            "discarded according to the rate-limit policy; the limit "
                            f"resets in {stall_duration:.2f} seconds.",
                        )
                        return event.stop_event()
                    case _:
                        logger.warning(
                            f"Unknown rate-limit strategy {self.rl_strategy!r} for "
                            f"session {umo}; allowing request through.",
                        )
                        return

    @staticmethod
    def _is_non_interactive_blank_notice(event: AstrMessageEvent) -> bool:
        """Return whether an event is a non-interactive blank OneBot v11 notice."""
        # Exempt non-interactive blank OneBot v11 notice events (e.g.
        # input_status, emoji reaction notices, recall notices) from consuming
        # chat rate-limit quota while keeping pokes, media, text, and commands
        # rate-limited normally.
        message_obj = getattr(event, "message_obj", None)
        raw_message = getattr(message_obj, "raw_message", None)
        return (
            isinstance(raw_message, Mapping)
            and raw_message.get("post_type") == "notice"
            and raw_message.get("sub_type") != "poke"
            and not (getattr(event, "message_str", "") or "").strip()
            and not getattr(message_obj, "message", None)
            and not (
                callable(getattr(event, "get_extra", None))
                and event.get_extra("_consumed_wake_prefix")
            )
            and not (
                callable(getattr(event, "is_button_interaction", None))
                and event.is_button_interaction()
            )
            and not (
                callable(getattr(event, "get_ui_interaction", None))
                and event.get_ui_interaction() is not None
            )
        )

    @staticmethod
    def _is_group_message(event: AstrMessageEvent) -> bool:
        """Return whether the event belongs to a group chat."""
        get_message_type = getattr(event, "get_message_type", None)
        if callable(get_message_type):
            return get_message_type() == MessageType.GROUP_MESSAGE
        message_obj = getattr(event, "message_obj", None)
        return getattr(message_obj, "type", None) == MessageType.GROUP_MESSAGE

    @staticmethod
    def _is_bot_targeted_poke(event: AstrMessageEvent) -> bool:
        """Return whether a group event is a poke directed at the bot itself."""
        get_self_id = getattr(event, "get_self_id", None)
        self_id = str(get_self_id()).strip() if callable(get_self_id) else ""

        get_messages = getattr(event, "get_messages", None)
        messages = get_messages() if callable(get_messages) else None
        if messages:
            for component in messages:
                if isinstance(component, Poke):
                    target = component.target_id()
                    if not self_id or target is None or target == self_id:
                        return True

        message_obj = getattr(event, "message_obj", None)
        raw_message = getattr(message_obj, "raw_message", None)
        if (
            isinstance(raw_message, Mapping)
            and raw_message.get("post_type") == "notice"
            and raw_message.get("sub_type") == "poke"
        ):
            raw_target = raw_message.get("target_id")
            target = str(raw_target).strip() if raw_target is not None else ""
            if not self_id or not target or target == self_id:
                return True
        return False

    @staticmethod
    def _has_targeted_handler(event: AstrMessageEvent) -> bool:
        """Return whether WakingCheckStage activated any targeted (non-observer) handler."""
        get_extra = getattr(event, "get_extra", None)
        if not callable(get_extra):
            return False
        if get_extra("handlers_parsed_params"):
            return True
        activated_handlers = get_extra("activated_handlers")
        if not activated_handlers:
            return False
        for handler in activated_handlers:
            event_filters = getattr(handler, "event_filters", None) or ()
            if any(
                not isinstance(event_filter, _PASSIVE_HANDLER_FILTERS)
                for event_filter in event_filters
            ):
                return True
        return False

    @staticmethod
    def _has_active_session_waiter(event: AstrMessageEvent) -> bool:
        """Return whether an active SessionWaiter is awaiting this event."""
        if not session_waiter.USER_SESSIONS:
            return False
        for session_filter in tuple(session_waiter.FILTERS):
            session = session_waiter.USER_SESSIONS.get(session_filter.filter(event))
            if session and not session.session_controller.future.done():
                return True
        return False

    def _is_passive_group_observation(self, event: AstrMessageEvent) -> bool:
        """Return whether a group event is passive chatter rather than a bot trigger."""
        if not self._is_group_message(event):
            return False

        # Minimal test stubs that omit waking state remain rate-limited by default.
        if getattr(event, "is_at_or_wake_command", None) is not False:
            return False

        get_extra = getattr(event, "get_extra", None)
        if callable(get_extra) and get_extra("_consumed_wake_prefix"):
            return False

        if (
            callable(getattr(event, "is_button_interaction", None))
            and event.is_button_interaction()
        ):
            return False

        if (
            callable(getattr(event, "get_ui_interaction", None))
            and event.get_ui_interaction() is not None
        ):
            return False

        if self._is_bot_targeted_poke(event):
            return False

        if self._has_targeted_handler(event):
            return False

        if self._has_active_session_waiter(event):
            return False

        return True

    def _remove_expired_timestamps(
        self,
        timestamps: deque[float],
        now: float,
    ) -> None:
        """Drop requests older than one window in monotonic seconds."""
        expiry_threshold = now - self.rate_limit_time.total_seconds()
        while timestamps and timestamps[0] < expiry_threshold:
            timestamps.popleft()
