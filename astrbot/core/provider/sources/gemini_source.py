import asyncio
import base64
import dataclasses
import hashlib
import json
import logging
import random
import re
import secrets
import time
import uuid
from collections.abc import AsyncGenerator
from contextlib import AsyncExitStack, aclosing
from typing import Literal, cast
from urllib.parse import urlparse
from weakref import WeakValueDictionary

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError

import astrbot.core.message.components as Comp
from astrbot import logger
from astrbot.api.provider import Provider
from astrbot.core import astrbot_config
from astrbot.core.agent.context.token_counter import EstimateTokenCounter
from astrbot.core.agent.message import AudioURLPart, ContentPart, ImageURLPart, TextPart
from astrbot.core.exceptions import EmptyModelOutputError
from astrbot.core.i18n import get_config_locale, translate
from astrbot.core.message.message_event_result import MessageChain
from astrbot.core.provider.entities import LLMResponse, TokenUsage
from astrbot.core.provider.func_tool_manager import ToolSet
from astrbot.core.provider.request_context import current_request, share_chat_budget
from astrbot.core.utils.media_utils import (
    ResolvedMediaData,
    _prepare_model_image_sync,
    describe_media_ref,
    detect_image_mime_type,
    is_recoverable_image_error,
    resolve_media_ref_to_base64_data,
    resolve_model_image_limits,
)
from astrbot.core.utils.network_utils import is_connection_error, log_connection_failure

from ..headers import build_conversation_headers
from ..register import register_provider_adapter
from .chat_request import chat_request, grant_protocol_compat_retry
from .gemini_api_common import gemini_api_version
from .gemini_usage_backfill import wrap_httpx_client_for_usage_backfill
from .request_retry import retry_provider_request

GEMINI_3_FALLBACK_THINKING_LEVELS = ("MINIMAL", "LOW", "MEDIUM", "HIGH")
GEMINI_3_THINKING_LEVELS = {
    "gemini-3.1-pro-preview": ("LOW", "MEDIUM", "HIGH"),
    "gemini-3.5-flash-lite": ("MINIMAL", "LOW", "MEDIUM", "HIGH"),
    "gemini-3.8-flash": ("LOW", "MEDIUM", "HIGH"),
}

GEMINI_4_FALLBACK_THINKING_LEVELS = ("LOW", "MEDIUM", "HIGH", "XHIGH")

GEMINI_4_THINKING_LEVELS = {
    "gemini-4-carbon": ("LOW", "MEDIUM", "HIGH"),
    "gemini-4-argon": ("LOW", "MEDIUM", "HIGH"),
    "gemini-4-neon": ("LOW", "MEDIUM", "HIGH", "XHIGH"),
    "gemini-4-hydrogen": ("LOW", "MEDIUM", "HIGH", "XHIGH"),
}

_SERVER_SIDE_PART_ATTRS = (
    "tool_call",
    "tool_response",
    "executable_code",
    "code_execution_result",
)

_GEMINI_MODEL_ID_RE = re.compile(r"(?<![a-z0-9])gemini-\d.*")
# Default-deny allow-list of thinking-capable Gemini 2.5 families (pro, flash,
# flash-lite) with optional preview/exp and dated/revision suffixes. Non-thinking
# 2.5 variants (image, tts, native-audio, computer-use) reject thinkingConfig
# with 400 INVALID_ARGUMENT and must not match.
_GEMINI_25_THINKING_MODEL_RE = re.compile(
    r"gemini-2\.5-(?:flash-lite|flash|pro)"
    r"(?:-preview|-exp)?(?:-\d{2,3}|-\d{2}-\d{2,4})?$"
)

_MEDIA_RESOLUTION_MAPPING: dict[str, str] = {
    "low": "MEDIA_RESOLUTION_LOW",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH",
    "media_resolution_low": "MEDIA_RESOLUTION_LOW",
    "media_resolution_medium": "MEDIA_RESOLUTION_MEDIUM",
    "media_resolution_high": "MEDIA_RESOLUTION_HIGH",
}


def _is_official_google_api_base(api_base: str | None) -> bool:
    """Return whether ``api_base`` targets an official Google Gemini/Vertex host.

    An empty or unset ``api_base`` defaults to the SDK's official Google endpoint.
    """
    raw = (api_base or "").strip()
    if not raw:
        return True
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        hostname = (urlparse(candidate).hostname or "").strip().lower().rstrip(".")
    except ValueError:
        return False
    if not hostname:
        return False
    return hostname in {
        "generativelanguage.googleapis.com",
        "aiplatform.googleapis.com",
    } or hostname.endswith(".googleapis.com")


def _normalize_gemini_model_name(model: str) -> str:
    """Extract the canonical lowercase Gemini model id from a path or relay alias.

    Args:
        model: Raw model identifier from the request payload or provider config,
            which may include resource path prefixes or relay decorations.

    Returns:
        Lowercase canonical Gemini model id when a ``gemini-<digit>`` token is
        present, otherwise the stripped lowercase trailing path segment.
    """
    name = model.rsplit("/", 1)[-1].strip().lower()
    match = _GEMINI_MODEL_ID_RE.search(name)
    return match.group(0) if match else name


def _media_type_for_image_ref(url: str) -> str:
    """Determine the media resolver family for a multimodal image slot ref.

    Routes ``data:video/*`` URIs through video resolution so inline video
    payloads bypass image-only MIME validation while other references keep
    strict image validation.

    Args:
        url: Media reference string from a user message or ``image_url`` part.

    Returns:
        ``"video"`` when ``url`` is a ``data:video/*`` URI (case-insensitive),
        otherwise ``"image"``.
    """
    if isinstance(url, str) and url.lstrip().lower().startswith("data:video/"):
        return "video"
    return "image"


class SuppressNonTextPartsWarning(logging.Filter):
    """过滤 Gemini SDK 中的非文本部分警告"""

    def filter(self, record):
        return "there are non-text parts in the response" not in record.getMessage()


logging.getLogger("google_genai.types").addFilter(SuppressNonTextPartsWarning())


@dataclasses.dataclass(slots=True)
class _ExplicitCache:
    """Keep handles, cooldowns and in-flight creation tied to one SDK client."""

    client: object
    secret: bytes = dataclasses.field(
        default_factory=lambda: secrets.token_bytes(32), repr=False
    )
    entries: dict[tuple[str, str], tuple[str, float]] = dataclasses.field(
        default_factory=dict
    )
    negative_until: dict[str, float] = dataclasses.field(default_factory=dict)
    locks: WeakValueDictionary[tuple[str, str], asyncio.Lock] = dataclasses.field(
        default_factory=WeakValueDictionary
    )


@register_provider_adapter(
    "googlegenai_chat_completion",
    "Google Gemini Chat Completion 提供商适配器",
)
class ProviderGoogleGenAI(Provider):
    CATEGORY_MAPPING = {
        "harassment": types.HarmCategory.HARM_CATEGORY_HARASSMENT,
        "hate_speech": types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
        "sexually_explicit": types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
        "dangerous_content": types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
    }

    THRESHOLD_MAPPING = {
        "BLOCK_NONE": types.HarmBlockThreshold.BLOCK_NONE,
        "BLOCK_ONLY_HIGH": types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
        "BLOCK_MEDIUM_AND_ABOVE": types.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE,
        "BLOCK_LOW_AND_ABOVE": types.HarmBlockThreshold.BLOCK_LOW_AND_ABOVE,
    }

    _EXPLICIT_CACHE_DEFAULT_TTL_SECONDS: int = 1800
    _EXPLICIT_CACHE_MIN_TTL_SECONDS: int = 60
    _EXPLICIT_CACHE_MIN_EST_TOKENS: int = 4096
    _EXPLICIT_CACHE_REFRESH_MARGIN_SECONDS: float = 60.0
    _EXPLICIT_CACHE_NEGATIVE_TTL_SECONDS: float = 1800.0
    _EXPLICIT_CACHE_CREATE_TIMEOUT_SECONDS: float = 15.0
    _EXPLICIT_CACHE_MAX_ENTRIES: int = 64
    _EXPLICIT_CACHE_HISTORY_DEFAULT_STEP_TOKENS: int = 32768
    _EXPLICIT_CACHE_HISTORY_MIN_STEP_TOKENS: int = 4096
    _EXPLICIT_CACHE_MEDIA_EST_TOKENS: int = 258

    def __init__(
        self,
        provider_config,
        provider_settings,
    ) -> None:
        super().__init__(
            provider_config,
            provider_settings,
        )
        self.api_keys: list = super().get_keys()
        self.chosen_api_key: str = self.api_keys[0] if len(self.api_keys) > 0 else ""
        self.timeout: int = int(provider_config.get("timeout", 180))

        self.api_base: str | None = provider_config.get("api_base", None)
        if self.api_base and self.api_base.endswith("/"):
            self.api_base = self.api_base[:-1]

        self._http_client: httpx.AsyncClient | None = None
        self._init_client()
        self.set_model(provider_config.get("model", "unknown"))
        self._init_safety_settings()

    def _init_client(self) -> None:
        """初始化Gemini客户端"""
        proxy = self.provider_config.get("proxy", "")
        http_options = types.HttpOptions(
            api_version=gemini_api_version(),
            headers=self.request_headers,
            base_url=self.api_base,
            timeout=self.timeout * 1000,  # milliseconds
            # Disable SDK-level retries; request_retry handles bounded retries.
            retry_options=types.HttpRetryOptions(attempts=1),
        )

        # 强制使用 httpx 作为异步 HTTP 后端，避免 aiohttp 响应类型兼容问题 (#7564)
        # httpx.AsyncClient 的 timeout 单位为秒（与 HttpOptions 的毫秒不同）
        async_client_kwargs: dict = {
            "base_url": self.api_base,
            "timeout": self.timeout,
        }
        if proxy:
            async_client_kwargs["proxy"] = proxy
            async_client_kwargs["trust_env"] = False
        else:
            async_client_kwargs["trust_env"] = True

        # API key rotation rebuilds the SDK client, but its transport settings
        # remain unchanged and the existing connection pool can be reused.
        if self._http_client is None:
            self._http_client = wrap_httpx_client_for_usage_backfill(
                httpx.AsyncClient(**async_client_kwargs)
            )
        http_options.httpx_async_client = self._http_client

        self.client = genai.Client(
            api_key=self.chosen_api_key,
            http_options=http_options,
        ).aio
        self._explicit_cache: _ExplicitCache | None = None
        # Keep only AstrBot's UA across SDK versions that merge header case variants.
        http_options = self.client._api_client._http_options
        headers = http_options.headers
        if headers is None:
            headers = {}
            http_options.headers = headers
        headers["user-agent"] = self.request_headers["User-Agent"]
        headers.pop("User-Agent", None)

    def _init_safety_settings(self) -> None:
        """初始化安全设置"""
        user_safety_config = self.provider_config.get("gm_safety_settings", {})
        self.safety_settings = [
            types.SafetySetting(
                category=harm_category,
                threshold=self.THRESHOLD_MAPPING[threshold_str],
            )
            for config_key, harm_category in self.CATEGORY_MAPPING.items()
            if (threshold_str := user_safety_config.get(config_key))
            and threshold_str in self.THRESHOLD_MAPPING
        ]

    async def _handle_api_error(
        self, e: APIError, keys: list[str], failed_key: str
    ) -> bool:
        """处理API错误，返回是否需要重试"""
        if e.message is None:
            e.message = ""

        if e.code == 429 or "API key not valid" in e.message:
            request = current_request.get()
            if request is not None and (
                request.budget.exhausted
                or (
                    request.budget.deadline is not None
                    and time.monotonic() + 1 >= request.budget.deadline
                )
            ):
                raise e
            if failed_key in keys:
                keys.remove(failed_key)
            if len(keys) > 0:
                self.set_key(random.choice(keys))
                logger.warning(
                    "Gemini access rejected (status=%s). Trying another key (%d remaining).",
                    e.code,
                    len(keys),
                )
                await asyncio.sleep(1)
                return True
            logger.error("No valid API keys remaining.")
            raise Exception("Gemini API rate limit reached or API key issue detected.")

        # 连接错误处理
        if is_connection_error(e):
            proxy = self.provider_config.get("proxy", "")
            log_connection_failure("Gemini", e, proxy)

        raise e

    @staticmethod
    def _extract_system_instruction(messages: list[dict]) -> str | None:
        """Merge all leading ``role == 'system'`` messages into one instruction.

        Falls back to the first non-empty ``role == 'system'`` message if none
        appear at the head of ``messages``.
        """

        def _extract_text(content: object) -> str:
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                chunks = [
                    str(item.get("text"))
                    for item in content
                    if isinstance(item, dict)
                    and item.get("type") == "text"
                    and item.get("text")
                ]
                return "\n".join(chunks)
            return ""

        parts: list[str] = []
        for msg in messages:
            if msg.get("role") != "system":
                break
            text = _extract_text(msg.get("content"))
            if text:
                parts.append(text)
        if not parts:
            for msg in messages:
                if msg.get("role") == "system":
                    text = _extract_text(msg.get("content"))
                    if text:
                        parts.append(text)
                        break
        if not parts:
            return None
        return "\n\n".join(parts)

    def _explicit_cache_mode(self) -> Literal["off", "auto", "on"]:
        """Return normalized explicit context-cache mode (default ``"off"``)."""
        raw = self.provider_config.get("gm_explicit_cache_enabled", "off")
        if isinstance(raw, bool):
            return "on" if raw else "off"
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if norm in {"on", "true", "1", "yes"}:
                return "on"
            if norm == "auto":
                return "auto"
        return "off"

    def _explicit_cache_ttl_seconds(self) -> int:
        """Return validated explicit context-cache TTL in seconds."""
        raw = self.provider_config.get(
            "gm_explicit_cache_ttl", self._EXPLICIT_CACHE_DEFAULT_TTL_SECONDS
        )
        try:
            ttl = int(raw)
        except (TypeError, ValueError):
            ttl = self._EXPLICIT_CACHE_DEFAULT_TTL_SECONDS
        return max(self._EXPLICIT_CACHE_MIN_TTL_SECONDS, ttl)

    def _explicit_cache_history_enabled(self) -> bool:
        """Return whether stable history checkpoints may enter explicit cache."""
        raw = self.provider_config.get("gm_explicit_cache_history_enabled", False)
        if isinstance(raw, bool):
            return raw
        if isinstance(raw, str):
            return raw.strip().lower() in {"on", "true", "1", "yes"}
        return bool(raw)

    def _explicit_cache_history_step_tokens(self) -> int:
        """Return validated token step threshold for advancing history checkpoints."""
        raw = self.provider_config.get(
            "gm_explicit_cache_history_step_tokens",
            self._EXPLICIT_CACHE_HISTORY_DEFAULT_STEP_TOKENS,
        )
        try:
            step = int(raw)
        except (TypeError, ValueError):
            step = self._EXPLICIT_CACHE_HISTORY_DEFAULT_STEP_TOKENS
        return max(self._EXPLICIT_CACHE_HISTORY_MIN_STEP_TOKENS, step)

    @classmethod
    def _summarize_content_part_for_cache(
        cls,
        part: types.Part,
    ) -> tuple[dict[str, object], int]:
        """Produce a lightweight canonical fingerprint entry and token estimate."""
        inline_data = getattr(part, "inline_data", None)
        if inline_data is not None:
            raw_bytes = getattr(inline_data, "data", None) or b""
            if isinstance(raw_bytes, str):
                raw_bytes = raw_bytes.encode("utf-8")
            return (
                {
                    "inline_data_sha256": hashlib.sha256(raw_bytes).hexdigest(),
                    "mime_type": getattr(inline_data, "mime_type", None),
                },
                cls._EXPLICIT_CACHE_MEDIA_EST_TOKENS,
            )
        file_data = getattr(part, "file_data", None)
        if file_data is not None:
            return (
                {
                    "file_uri": getattr(file_data, "file_uri", None),
                    "mime_type": getattr(file_data, "mime_type", None),
                },
                cls._EXPLICIT_CACHE_MEDIA_EST_TOKENS,
            )
        dumped = part.model_dump(exclude_none=True, mode="json")
        encoded = json.dumps(
            dumped, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        )
        return dumped, len(encoded.encode("utf-8")) // 4

    @classmethod
    def _summarize_content_for_cache(
        cls,
        content: types.Content,
    ) -> tuple[dict[str, object], int]:
        """Fingerprint one ``types.Content`` item and return its estimated tokens."""
        part_summaries: list[dict[str, object]] = []
        est_tokens = 0
        for part in content.parts or ():
            summary, part_tokens = cls._summarize_content_part_for_cache(part)
            part_summaries.append(summary)
            est_tokens += part_tokens
        return (
            {
                "role": getattr(content, "role", None),
                "parts": part_summaries,
            },
            est_tokens,
        )

    @classmethod
    def _is_plain_user_turn_boundary(cls, content: types.Content) -> bool:
        """Return True when ``content`` starts a non-tool-response user turn."""
        if getattr(content, "role", None) != "user":
            return False
        parts = content.parts or ()
        return not any(
            getattr(part, "function_response", None) is not None for part in parts
        )

    @classmethod
    def _select_explicit_cache_history_prefix_count(
        cls,
        conversation: list[types.Content] | None,
        step_tokens: int,
    ) -> int:
        """Select a step-locked prefix length ``K`` for explicit history caching.

        Picks the earliest completed-turn boundary ``K`` (`1 <= K < len(conversation)`)
        whose cumulative estimated tokens meet the current ``step_tokens`` bucket
        `(max_boundary_tokens // step_tokens) * step_tokens`. As turns append
        within the same bucket, ``K`` stays byte-invariant so cached checkpoints
        are reused rather than recreated every turn.
        """
        if not conversation or len(conversation) < 2 or step_tokens <= 0:
            return 0
        cumulative_tokens = 0
        boundaries: list[tuple[int, int]] = []
        for idx, item in enumerate(conversation):
            if idx > 0 and cls._is_plain_user_turn_boundary(item):
                boundaries.append((idx, cumulative_tokens))
            _, item_tokens = cls._summarize_content_for_cache(item)
            cumulative_tokens += item_tokens
        if not boundaries:
            return 0
        max_tokens = boundaries[-1][1]
        target_bucket = (max_tokens // step_tokens) * step_tokens
        if target_bucket < step_tokens:
            return 0
        for idx, cum_tok in boundaries:
            if cum_tok >= target_bucket:
                return idx
        return 0

    def _use_native_tool_images(self, model: str) -> bool:
        """Decide whether tool-returned images use Gemini 3+ ``FunctionResponse.parts``.

        Many third-party Gemini-compatible relays forward only
        ``functionResponse.response`` and silently drop ``functionResponse.parts``.
        In ``auto`` mode (default), native ``FunctionResponse.parts`` is enabled
        only for Gemini 3+ models on official Google API hosts; custom proxy
        endpoints emit universal ``UserContent`` ``Part.from_bytes`` blocks instead.
        """
        version = re.match(r"gemini-(\d+)(?:[.-]|$)", model)
        if version is None or int(version[1]) < 3:
            return False
        cfg = getattr(self, "provider_config", None)
        raw_mode = (
            cfg.get("gm_native_tool_images", "auto")
            if isinstance(cfg, dict)
            else "auto"
        )
        if isinstance(raw_mode, bool):
            mode = "on" if raw_mode else "off"
        elif isinstance(raw_mode, str):
            norm = raw_mode.strip().lower()
            if norm in {"on", "true", "1", "yes"}:
                mode = "on"
            elif norm in {"off", "false", "0", "no"}:
                mode = "off"
            else:
                mode = "auto"
        else:
            mode = "auto"
        if mode == "on":
            return True
        if mode == "off":
            return False
        api_base = getattr(self, "api_base", None)
        if api_base is None and isinstance(cfg, dict):
            api_base = cfg.get("api_base")
        return _is_official_google_api_base(api_base)

    def _resolve_include_thoughts(self) -> bool | None:
        """Resolve opt-in ``include_thoughts`` flag for ``ThinkingConfig``.

        Defaults to ``None`` (unset) when ``gm_include_thoughts`` is ``"off"``
        or unconfigured so existing upstream behavior is preserved.

        Returns:
            ``True`` when thoughts should be included, otherwise ``None``.
        """
        raw = self.provider_config.get("gm_include_thoughts", "off")
        if isinstance(raw, bool):
            return True if raw else None
        if isinstance(raw, str):
            norm = raw.strip().lower()
            if norm in {"on", "true", "1", "yes"}:
                return True
            if norm == "auto":
                settings = getattr(self, "provider_settings", None)
                if isinstance(settings, dict) and settings.get(
                    "display_reasoning_text", False
                ):
                    return True
        return None

    @staticmethod
    def _is_cached_content_error(exc: APIError) -> bool:
        """Return True when an ``APIError`` indicates a rejected/expired cache."""
        msg = (exc.message or "").lower()
        return (
            exc.code in (404, 405, 501)
            or "cachedcontent" in msg
            or "cached_content" in msg
            or "cached content" in msg
            or (exc.code in (400, 403, 422) and "cache" in msg)
        )

    async def _resolve_explicit_cache(
        self,
        client,
        model: str,
        system_instruction: str | None,
        tool_list: list[types.Tool] | None,
        tool_config: types.ToolConfig | None,
        *,
        contents_prefix: list[types.Content] | None = None,
    ) -> tuple[str | None, tuple[str, str] | None]:
        """Resolve or create a Gemini Explicit Context Cache handle for the prefix.

        Args:
            client: Active async google-genai client.
            model: Target Gemini model identifier.
            system_instruction: Static system prompt.
            tool_list: Serialized Gemini tools.
            tool_config: Tool calling configuration.
            contents_prefix: Optional stable history prefix ``contents[0..K]``
                to bundle alongside ``system_instruction`` and ``tools``.

        Returns:
            Tuple ``(cached_content_name, cache_key)``, or ``(None, None)`` when
            explicit caching is disabled, below threshold, or negatively cached.
        """
        mode = self._explicit_cache_mode()
        if mode == "off" or client is None or not hasattr(client, "caches"):
            return None, None
        if not system_instruction and not tool_list and not contents_prefix:
            return None, None
        if client is not self.client:
            # The active client rotated while this request was being prepared.
            return None, None

        state = getattr(self, "_explicit_cache", None)
        if state is None or state.client is not client:
            state = self._explicit_cache = _ExplicitCache(client)
        if time.monotonic() < state.negative_until.get(model, 0.0):
            return None, None

        base_prefix_payload = {
            "system_instruction": system_instruction or "",
            "tools": [
                t.model_dump(exclude_none=True, mode="json") for t in (tool_list or [])
            ],
            "tool_config": (
                tool_config.model_dump(exclude_none=True, mode="json")
                if tool_config is not None
                else None
            ),
        }
        base_canonical = json.dumps(
            base_prefix_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        est_tokens = len(base_canonical.encode("utf-8")) // 4
        if contents_prefix:
            content_summaries: list[dict[str, object]] = []
            for item in contents_prefix:
                summary, item_tokens = self._summarize_content_for_cache(item)
                content_summaries.append(summary)
                est_tokens += item_tokens
            prefix_payload = {
                **base_prefix_payload,
                "contents": content_summaries,
            }
            canonical_json = json.dumps(
                prefix_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
        else:
            canonical_json = base_canonical

        raw_min = self.provider_config.get(
            "gm_explicit_cache_min_tokens", self._EXPLICIT_CACHE_MIN_EST_TOKENS
        )
        try:
            min_tokens = max(0, int(raw_min))
        except (TypeError, ValueError):
            min_tokens = self._EXPLICIT_CACHE_MIN_EST_TOKENS
        if est_tokens < min_tokens:
            return None, None

        prefix_hash = hashlib.blake2b(
            canonical_json.encode("utf-8"), key=state.secret, digest_size=20
        ).hexdigest()
        cache_key = (model, prefix_hash)
        # A request for an unrelated prefix must not queue behind a slow create.
        lock = state.locks.setdefault(cache_key, asyncio.Lock())
        async with lock:
            now = time.monotonic()
            if now < state.negative_until.get(model, 0.0):
                return None, None
            ttl_seconds = self._explicit_cache_ttl_seconds()
            margin = min(ttl_seconds * 0.1, self._EXPLICIT_CACHE_REFRESH_MARGIN_SECONDS)
            entries = state.entries
            existing = entries.get(cache_key)
            if existing is not None and now < existing[1] - margin:
                return existing[0], cache_key

            create_kwargs: dict[str, object] = {
                "system_instruction": system_instruction,
                "tools": cast(types.ToolListUnion | None, tool_list),
                "tool_config": tool_config,
                "ttl": f"{ttl_seconds}s",
            }
            if contents_prefix:
                create_kwargs["contents"] = cast(
                    types.ContentListUnion, contents_prefix
                )
            create_timeout = (
                min(
                    float(getattr(self, "timeout", 180) or 180),
                    self._EXPLICIT_CACHE_CREATE_TIMEOUT_SECONDS,
                )
                if mode == "auto"
                else None
            )
            try:
                create_coro = client.caches.create(
                    model=model,
                    config=types.CreateCachedContentConfig(**create_kwargs),
                )
                created = (
                    await asyncio.wait_for(create_coro, timeout=create_timeout)
                    if create_timeout is not None
                    else await create_coro
                )
            except Exception as exc:
                state.negative_until[model] = (
                    time.monotonic() + self._EXPLICIT_CACHE_NEGATIVE_TTL_SECONDS
                )
                log_fn = logger.info if mode == "auto" else logger.warning
                log_fn(
                    "Gemini explicit context cache unavailable (%s). Sending inline.",
                    type(exc).__name__,
                )
                return None, None

            cache_name = getattr(created, "name", None)
            if not isinstance(cache_name, str) or not cache_name:
                state.negative_until[model] = (
                    time.monotonic() + self._EXPLICIT_CACHE_NEGATIVE_TTL_SECONDS
                )
                log_fn = logger.info if mode == "auto" else logger.warning
                log_fn(
                    "Gemini explicit context cache returned no cache name. Sending inline."
                )
                return None, None

            if (
                len(entries) >= self._EXPLICIT_CACHE_MAX_ENTRIES
                and cache_key not in entries
            ):
                oldest_key = min(entries, key=lambda k: entries[k][1])
                entries.pop(oldest_key, None)
            entries[cache_key] = (cache_name, now + ttl_seconds)
            return cache_name, cache_key

    def _invalidate_explicit_cache(
        self,
        cache_key: tuple[str, str] | None,
        model: str,
        *,
        mark_negative: bool = False,
    ) -> None:
        """Remove a cached-content handle and optionally mark endpoint negative."""
        state = getattr(self, "_explicit_cache", None)
        if state is None:
            return
        if cache_key is not None:
            state.entries.pop(cache_key, None)
        if mark_negative:
            state.negative_until[model] = (
                time.monotonic() + self._EXPLICIT_CACHE_NEGATIVE_TTL_SECONDS
            )

    async def _prepare_query_config(
        self,
        payloads: dict,
        tools: ToolSet | None = None,
        tool_choice: Literal["auto", "required", "none"] = "auto",
        system_instruction: str | None = None,
        modalities: list[str] | None = None,
        conversation_id: str | None = None,
        *,
        explicit_cache_client=None,
        explicit_cache_key_out: list[tuple[str, str] | None] | None = None,
        conversation: list[types.Content] | None = None,
        explicit_cache_prefix_count_out: list[int] | None = None,
    ) -> types.GenerateContentConfig:
        """Build the shared generation config for regular and streaming requests.

        Args:
            payloads: Request messages, model, and optional generation parameters.
            tools: Function tools available to the model.
            tool_choice: Whether function calling is automatic or required.
            system_instruction: System prompt for the request.
            modalities: Requested response modalities.
            conversation_id: Conversation ID sent through request-scoped headers.

        Returns:
            SDK config with explicit generation parameters and adapter settings.

        Raises:
            ValueError: Custom parameters are not an object or contain unsupported
                fields, or the SDK rejects their values.
        """
        model = cast(str, payloads.get("model", self.get_model()))
        model_name = _normalize_gemini_model_name(model)
        is_gemini_3 = model_name.startswith("gemini-3")
        is_gemini_4 = model_name.startswith("gemini-4")
        if not modalities or is_gemini_4:
            modalities = ["TEXT"]

        # 流式输出不支持图片模态
        if (
            self.provider_settings.get("streaming_response", False)
            and "IMAGE" in modalities
        ):
            logger.warning(
                "Streaming responses do not support IMAGE modality, falling back to TEXT modality."
            )
            modalities = ["TEXT"]

        tool_list: list[types.Tool] | None = []
        native_coderunner = self.provider_config.get("gm_native_coderunner", False)
        native_search = self.provider_config.get("gm_native_search", False)
        url_context = self.provider_config.get("gm_url_context", False)

        if "gemini-2.0-lite" in model_name:
            if native_coderunner or native_search or url_context:
                logger.warning(
                    "gemini-2.0-lite does not support native code execution, search, or URL context tools. These settings will be ignored.",
                )
        else:
            if native_coderunner:
                tool_list.append(types.Tool(code_execution=types.ToolCodeExecution()))
            if native_search:
                tool_list.append(types.Tool(google_search=types.GoogleSearch()))
            if url_context:
                tool_list.append(types.Tool(url_context=types.UrlContext()))

        has_builtin_tool = bool(tool_list)
        if tools:
            func_desc = tools.get_func_desc_google_genai_style()
            tool_list.append(
                types.Tool(function_declarations=func_desc["function_declarations"]),
            )

        if not tool_list:
            tool_list = None

        tool_config = None
        has_func_decl = tool_list and any(t.function_declarations for t in tool_list)
        if has_func_decl:
            # Built-in tools + function calling on Gemini 3/4 require server-side
            # tool invocations and VALIDATED (or ANY) mode instead of AUTO.
            combines_tools = has_builtin_tool and (
                is_gemini_4 or model_name.startswith(("gemini-3-", "gemini-3."))
            )
            if tool_choice == "required":
                mode = types.FunctionCallingConfigMode.ANY
            elif tool_choice == "none":
                mode = types.FunctionCallingConfigMode.NONE
            elif combines_tools:
                mode = types.FunctionCallingConfigMode.VALIDATED
            else:
                mode = types.FunctionCallingConfigMode.AUTO
            tool_config_kwargs = {
                "function_calling_config": types.FunctionCallingConfig(mode=mode),
            }
            if combines_tools:
                # google-genai<1.68.0 lacks this field and rejects unknown kwargs.
                if (
                    "include_server_side_tool_invocations"
                    in types.ToolConfig.model_fields
                ):
                    tool_config_kwargs["include_server_side_tool_invocations"] = True
                else:
                    logger.warning(
                        "Gemini built-in tool combination with function calling "
                        "requires google-genai>=1.68.0; the installed SDK does not "
                        "support it."
                    )
            tool_config = types.ToolConfig(**tool_config_kwargs)

        extra_body = self.provider_config.get("custom_extra_body")
        if extra_body is None:
            extra_body = {}
        if not isinstance(extra_body, dict):
            raise ValueError("Gemini custom_extra_body must be a JSON object.")

        include_thoughts = self._resolve_include_thoughts()
        thinking_config = None
        req_reasoning_effort = payloads.get("reasoning_effort")
        req_thinking_budget = payloads.get("thinking_budget")
        if model_name in [
            "gemini-2.5-pro",
            "gemini-2.5-pro-preview",
            "gemini-2.5-flash",
            "gemini-2.5-flash-preview",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash-lite-preview",
            "gemini-robotics-er-1.5-preview",
            "gemini-live-2.5-flash-preview-native-audio-09-2025",
        ] or bool(_GEMINI_25_THINKING_MODEL_RE.fullmatch(model_name)):
            # The thinkingBudget parameter, introduced with the Gemini 2.5 series
            thinking_settings = self.provider_config.get("gm_thinking_config") or {}
            thinking_budget = (
                req_thinking_budget
                if req_thinking_budget not in (None, "")
                else thinking_settings.get("budget")
            )
            if (
                req_thinking_budget in (None, "")
                and isinstance(req_reasoning_effort, str)
                and req_reasoning_effort.strip().upper() in {"OFF", "NONE"}
            ):
                thinking_budget = 0
            thinking_kwargs: dict = {}
            if thinking_budget not in (None, ""):
                thinking_kwargs["thinking_budget"] = int(thinking_budget)
            if include_thoughts is True:
                thinking_kwargs["include_thoughts"] = True
            if thinking_kwargs:
                thinking_config = types.ThinkingConfig(**thinking_kwargs)
        elif is_gemini_3 or is_gemini_4:
            from_request = req_reasoning_effort is not None
            thinking_level = (
                req_reasoning_effort
                if from_request
                else extra_body.get("reasoning_effort")
            )
            model_levels, fallback_levels = (
                (GEMINI_4_THINKING_LEVELS, GEMINI_4_FALLBACK_THINKING_LEVELS)
                if is_gemini_4
                else (GEMINI_3_THINKING_LEVELS, GEMINI_3_FALLBACK_THINKING_LEVELS)
            )
            allowed_levels = next(
                (
                    levels
                    for model_id, levels in model_levels.items()
                    if model_name == model_id or model_name.startswith(f"{model_id}-")
                ),
                fallback_levels,
            )
            thinking_kwargs = {}
            if isinstance(thinking_level, str) and (
                thinking_level := thinking_level.strip().upper()
            ) not in {"", "AUTO"}:
                if thinking_level in allowed_levels:
                    thinking_kwargs["thinking_level"] = types.ThinkingLevel(
                        thinking_level
                    )
                elif from_request and thinking_level in {"OFF", "NONE", "MINIMAL"}:
                    thinking_kwargs["thinking_level"] = types.ThinkingLevel(
                        allowed_levels[0]
                    )
                else:
                    logger.warning(
                        "Invalid thinking level %s for %s, using model default",
                        thinking_level,
                        model_name,
                    )
            elif (
                req_thinking_budget not in (None, "") and int(req_thinking_budget) == 0
            ):
                thinking_kwargs["thinking_level"] = types.ThinkingLevel(
                    allowed_levels[0]
                )
            if include_thoughts is True:
                thinking_kwargs["include_thoughts"] = True
            if thinking_kwargs:
                thinking_config = types.ThinkingConfig(**thinking_kwargs)

        sdk_fields = types.GenerateContentConfig.model_fields
        legacy_aliases = {"max_output_tokens": "max_tokens", "stop_sequences": "stop"}
        generation_config = extra_body.copy()
        for name, field in sdk_fields.items():
            aliases = (name, legacy_aliases.get(name), field.alias)
            for alias in aliases[1:]:
                if alias is not None and alias != name:
                    generation_config.pop(alias, None)
            # Request values override model settings regardless of spelling.
            for source in (payloads, extra_body):
                for alias in aliases:
                    if alias is not None and alias in source:
                        generation_config[name] = source[alias]
                        break
                else:
                    continue
                break
        # Remove AstrBot-specific thinking override keys after preparing SDK config.
        generation_config.pop("reasoning_effort", None)
        generation_config.pop("thinking_budget", None)

        if "media_resolution" in sdk_fields and not generation_config.get(
            "media_resolution"
        ):
            raw_res = (
                self.provider_config.get("gm_media_resolution")
                if isinstance(self.provider_config, dict)
                else None
            )
            if isinstance(raw_res, str) and (norm_res := raw_res.strip().lower()):
                enum_name = _MEDIA_RESOLUTION_MAPPING.get(norm_res)
                enum_cls = getattr(types, "MediaResolution", None)
                enum_val = (
                    getattr(enum_cls, enum_name, None)
                    if enum_name and enum_cls is not None
                    else None
                )
                if enum_val is not None:
                    generation_config["media_resolution"] = enum_val
                else:
                    logger.warning(
                        "Invalid gm_media_resolution %r; using model default.",
                        raw_res,
                    )

        # The adapter owns transport settings and expects a parsed SDK response.
        if "should_return_http_response" in sdk_fields:
            generation_config["should_return_http_response"] = None
        if explicit_cache_prefix_count_out is not None:
            explicit_cache_prefix_count_out.clear()
        if explicit_cache_client is not None and not generation_config.get(
            "cached_content"
        ):
            prefix_count = (
                self._select_explicit_cache_history_prefix_count(
                    conversation,
                    self._explicit_cache_history_step_tokens(),
                )
                if self._explicit_cache_history_enabled() and conversation
                else 0
            )
            contents_prefix = (
                conversation[:prefix_count]
                if conversation and prefix_count > 0
                else None
            )
            cached_content_name, cache_key = await self._resolve_explicit_cache(
                explicit_cache_client,
                model,
                system_instruction,
                tool_list,
                tool_config,
                contents_prefix=contents_prefix,
            )
            if explicit_cache_key_out is not None:
                explicit_cache_key_out.clear()
                if cache_key is not None:
                    explicit_cache_key_out.append(cache_key)
            if cached_content_name is not None:
                generation_config["cached_content"] = cached_content_name
                if explicit_cache_prefix_count_out is not None and prefix_count > 0:
                    explicit_cache_prefix_count_out.append(prefix_count)

        conversation_headers = build_conversation_headers(conversation_id)
        # Gemini forbids sending system_instruction/tools alongside cached_content.
        using_explicit_cache = bool(generation_config.get("cached_content"))
        generation_config.update(
            http_options=(
                types.HttpOptions(headers=conversation_headers)
                if conversation_headers
                else None
            ),
            system_instruction=None if using_explicit_cache else system_instruction,
            response_modalities=modalities,
            tools=(
                None
                if using_explicit_cache
                else cast(types.ToolListUnion | None, tool_list)
            ),
            tool_config=None if using_explicit_cache else tool_config,
            safety_settings=self.safety_settings if self.safety_settings else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                disable=True,
            ),
        )
        # Only override custom_extra_body/request thinking_config when AstrBot
        # explicitly derived one from gm_thinking_config or reasoning_effort.
        if thinking_config is not None:
            existing_thinking = generation_config.get("thinking_config")
            if existing_thinking is not None:
                base_thinking = types.ThinkingConfig.model_validate(existing_thinking)
                update = thinking_config.model_dump(exclude_none=True)
                if "thinking_level" in update:
                    update["thinking_budget"] = None
                elif "thinking_budget" in update:
                    update["thinking_level"] = None
                thinking_config = base_thinking.model_copy(update=update)
            generation_config["thinking_config"] = thinking_config
        return types.GenerateContentConfig(**generation_config)

    async def _normalize_gemini_image_bytes(
        self,
        raw_bytes: bytes,
        mime_type: str,
    ) -> tuple[bytes, str]:
        """Transcode unsupported ``image/gif`` payloads into Gemini-compatible JPEG/PNG."""
        is_gif = (mime_type or "").lower() == "image/gif" or raw_bytes[:6] in (
            b"GIF87a",
            b"GIF89a",
        )
        if not is_gif:
            return raw_bytes, mime_type
        max_size, max_bytes = resolve_model_image_limits(
            getattr(self, "provider_settings", None)
        )
        converted_bytes, _is_montage = await asyncio.to_thread(
            _prepare_model_image_sync,
            raw_bytes,
            max_size,
            max_bytes=max_bytes,
        )
        converted_mime = (
            detect_image_mime_type(converted_bytes, default_mime_type="image/jpeg")
            or "image/jpeg"
        )
        return converted_bytes, converted_mime

    async def _normalize_gemini_image_data(
        self,
        image_data: ResolvedMediaData,
    ) -> ResolvedMediaData:
        """Transcode ``image/gif`` ``ResolvedMediaData`` into a supported image MIME type."""
        is_gif_hint = (
            image_data.mime_type or ""
        ).lower() == "image/gif" or image_data.base64_data.startswith("R0lGOD")
        if not is_gif_hint:
            return image_data
        raw_bytes = base64.b64decode(image_data.base64_data)
        converted_bytes, converted_mime = await self._normalize_gemini_image_bytes(
            raw_bytes,
            image_data.mime_type,
        )
        if converted_bytes is raw_bytes and converted_mime == image_data.mime_type:
            return image_data
        return ResolvedMediaData(
            base64_data=base64.b64encode(converted_bytes).decode("ascii"),
            mime_type=converted_mime,
        )

    async def _prepare_conversation(self, payloads: dict) -> list[types.Content]:
        """准备 Gemini SDK 的 Content 列表"""

        def create_text_part(text: str) -> types.Part:
            content_a = text if text else " "
            if not text:
                logger.warning("Text content is empty, added a space as placeholder.")
            return types.Part.from_text(text=content_a)

        async def resolve_image_url(image_url_dict: dict) -> tuple[bytes, str] | None:
            url = image_url_dict["url"]
            media_type = _media_type_for_image_ref(url)
            try:
                image_data = await resolve_media_ref_to_base64_data(
                    url,
                    media_type=media_type,
                    strict=True,
                )
                if image_data is None:
                    # Strict resolution raises instead of returning None today, so
                    # a future contract change must still skip the media rather
                    # than fail when the data is dereferenced below.
                    logger.warning(
                        "Conversation payload %s is unavailable (no data): %s",
                        media_type,
                        describe_media_ref(url),
                    )
                    return None
                raw_bytes = base64.b64decode(image_data.base64_data)
                return await self._normalize_gemini_image_bytes(
                    raw_bytes, image_data.mime_type
                )
            except Exception as exc:
                if not is_recoverable_image_error(exc):
                    raise
                # Strict resolution exposes the cause. A declared-recoverable
                # media error drops only this item, not the whole request.
                logger.warning(
                    "Conversation payload %s is unavailable (%s): %s",
                    media_type,
                    type(exc).__name__,
                    describe_media_ref(url),
                )
                return None

        async def process_audio_url(audio_url_dict: dict) -> types.Part:
            url = audio_url_dict["url"]
            audio_data = await resolve_media_ref_to_base64_data(
                url,
                media_type="audio",
                strict=True,
            )
            if audio_data is None:
                raise ValueError(
                    f"Failed to resolve Gemini history audio: {describe_media_ref(url)}"
                )
            return types.Part.from_bytes(
                data=base64.b64decode(audio_data.base64_data),
                mime_type=audio_data.mime_type,
            )

        def append_or_extend(
            contents: list[types.Content],
            part: list[types.Part],
            content_cls: type[types.Content],
        ) -> None:
            if contents and isinstance(contents[-1], content_cls):
                assert contents[-1].parts is not None
                contents[-1].parts.extend(part)
            else:
                contents.append(content_cls(parts=part))

        raw_model = payloads.get("model") or getattr(self, "model_name", "") or ""
        model = _normalize_gemini_model_name(raw_model)
        native_tool_images = self._use_native_tool_images(model)
        # Parallel calls to the same tool may lack distinct call IDs. The runner
        # records the producing response's position when it reads each image.
        tool_responses: dict[int, types.FunctionResponse] = {}
        gemini_contents: list[types.Content] = []
        tool_call_names: dict[str, str] = {}
        messages = payloads["messages"]
        for message_index, message in enumerate(messages):
            role, content = message["role"], message.get("content")

            if role == "user":
                if isinstance(content, list):
                    parts = []
                    for item in content:
                        if item["type"] == "text":
                            parts.append(types.Part.from_text(text=item["text"] or " "))
                        elif item["type"] == "image_url":
                            image_url = item["image_url"]
                            resolved_image = await resolve_image_url(image_url)
                            if resolved_image is None:
                                continue
                            data, mime_type = resolved_image
                            response = tool_responses.get(
                                image_url.get("tool_result_index")
                            )
                            if response is not None and mime_type in {
                                "image/png",
                                "image/jpeg",
                                "image/webp",
                            }:
                                if response.parts is None:
                                    response.parts = []
                                response.parts.append(
                                    types.FunctionResponsePart.from_bytes(
                                        data=data, mime_type=mime_type
                                    )
                                )
                            else:
                                parts.append(
                                    types.Part.from_bytes(
                                        data=data, mime_type=mime_type
                                    )
                                )
                        elif item["type"] == "audio_url":
                            parts.append(await process_audio_url(item["audio_url"]))
                    if not parts and not (
                        gemini_contents
                        and isinstance(gemini_contents[-1], types.UserContent)
                        and gemini_contents[-1].parts
                    ):
                        # An image-only turn whose image was skipped still needs
                        # a non-empty UserContent for a valid request.
                        parts = [types.Part.from_text(text=" ")]
                else:
                    parts = [create_text_part(content)]
                append_or_extend(gemini_contents, parts, types.UserContent)

            elif role == "assistant":
                if message.get("tool_calls"):
                    tool_call_names.clear()
                parts = []
                tool_parts: list[types.Part] = []
                if "tool_calls" in message:
                    for tool in message["tool_calls"]:
                        extra_content = tool.get("extra_content") or {}
                        google_extra = extra_content.get("google") or {}
                        function_name = tool["function"]["name"]
                        tool_id = tool.get("id")
                        if tool_id:
                            tool_call_names[tool_id] = function_name
                        # Replay server-side tool parts unchanged (with their thought signatures).
                        for server_side_part in google_extra.get("server_parts") or []:
                            try:
                                tool_parts.append(
                                    types.Part.model_validate(server_side_part)
                                )
                            except Exception as e:
                                logger.warning(
                                    "Failed to restore Gemini server-side tool part: %s",
                                    e,
                                    exc_info=True,
                                )
                        raw_args = json.loads(tool["function"]["arguments"])
                        if isinstance(raw_args, dict):
                            raw_args = json.loads(json.dumps(raw_args, sort_keys=True))
                        part = types.Part.from_function_call(
                            name=function_name,
                            args=raw_args,
                        )
                        # Legacy histories used the function name for absent IDs.
                        if (
                            tool_id
                            and tool_id != function_name
                            and part.function_call is not None
                        ):
                            part.function_call.id = tool_id
                        # we should set thought_signature back to part if exists
                        # for more info about thought_signature, see:
                        # https://ai.google.dev/gemini-api/docs/thought-signatures
                        ts_bs64 = google_extra.get("thought_signature")
                        if ts_bs64:
                            part.thought_signature = base64.b64decode(ts_bs64)
                        tool_parts.append(part)

                if isinstance(content, str):
                    if content:
                        parts.append(types.Part.from_text(text=content))
                elif isinstance(content, list):
                    thinking_signature = None
                    text = ""
                    for part in content:
                        # for most cases, assistant content only contains two parts: think and text
                        if part.get("type") == "think":
                            thinking_signature = part.get("encrypted") or None
                        else:
                            text += str(part.get("text"))

                    if thinking_signature and isinstance(thinking_signature, str):
                        try:
                            thinking_signature = base64.b64decode(thinking_signature)
                        except Exception as e:
                            logger.warning(
                                f"Failed to decode google gemini thinking signature: {e}",
                                exc_info=True,
                            )
                            thinking_signature = None

                    has_duplicate_thought_signature = bool(
                        thinking_signature
                        and any(
                            tool_part.thought_signature == thinking_signature
                            for tool_part in tool_parts
                        )
                    )
                    if has_duplicate_thought_signature:
                        # Omit duplicate thought_signature already carried by a tool/server part.
                        if text:
                            parts.append(types.Part(text=text))
                    elif text or thinking_signature:
                        parts.append(
                            types.Part(
                                text=text,
                                thought_signature=thinking_signature,
                            )
                        )

                parts.extend(tool_parts)

                if not parts:
                    parts = [types.Part.from_text(text=" ")]

                append_or_extend(gemini_contents, parts, types.ModelContent)

            elif role == "tool":
                tool_call_id = message.get("tool_call_id")
                preceding_name = tool_call_names.pop(tool_call_id, None)
                func_name = message.get("name") or preceding_name
                if not func_name:
                    # Imported histories can place the result before its call.
                    func_name = next(
                        (
                            tool["function"]["name"]
                            for later in messages[message_index + 1 :]
                            if later["role"] == "assistant"
                            for tool in later.get("tool_calls") or []
                            if tool.get("id") == tool_call_id
                        ),
                        tool_call_id,
                    )
                response = types.FunctionResponse(
                    name=func_name,
                    response={
                        "name": func_name,
                        "content": message["content"],
                    },
                )
                if tool_call_id and tool_call_id != func_name:
                    response.id = tool_call_id

                if native_tool_images:
                    tool_responses[len(tool_responses)] = response
                append_or_extend(
                    gemini_contents,
                    [types.Part(function_response=response)],
                    types.UserContent,
                )

            if role != "tool":
                tool_responses.clear()

        if gemini_contents and isinstance(gemini_contents[0], types.ModelContent):
            gemini_contents.pop(0)

        return gemini_contents

    def _extract_reasoning_content(self, candidate: types.Candidate) -> str:
        """Extract reasoning content from candidate parts"""
        if not candidate.content or not candidate.content.parts:
            return ""

        thought_buf: list[str] = [
            (p.text or "") for p in candidate.content.parts if p.thought
        ]
        return "".join(thought_buf).strip()

    def _extract_usage(
        self, usage_metadata: types.GenerateContentResponseUsageMetadata
    ) -> TokenUsage:
        """Extract usage from response metadata.

        `prompt_token_count` includes tokens served from cache, so subtract
        `cached_content_token_count` to avoid double-counting cached input
        (matching the OpenAI provider's TokenUsage accounting).
        `candidates_token_count` excludes thinking tokens, which Gemini bills
        as output, so add `thoughts_token_count` to the output.
        """
        prompt = usage_metadata.prompt_token_count
        tools = getattr(usage_metadata, "tool_use_prompt_token_count", None)
        candidates = usage_metadata.candidates_token_count
        thoughts = getattr(usage_metadata, "thoughts_token_count", None)
        total = getattr(usage_metadata, "total_token_count", None)
        usage = TokenUsage.from_report(
            input_tokens=prompt + (tools or 0) if prompt is not None else None,
            cached=usage_metadata.cached_content_token_count,
            output_tokens=(candidates or 0) + (thoughts or 0)
            if candidates is not None or thoughts is not None
            else None,
            total=total,
        )
        if (
            usage.output == 0
            and usage.reported_total is not None
            and usage.reported_input is not None
            and usage.reported_total > usage.reported_input
        ):
            usage.output = usage.reported_total - usage.reported_input
            usage.source = "derived"
        return usage

    @staticmethod
    def _merge_usage_metadata(
        prev: types.GenerateContentResponseUsageMetadata | None,
        curr: types.GenerateContentResponseUsageMetadata,
    ) -> types.GenerateContentResponseUsageMetadata:
        """Carry forward missing fields and keep cumulative usage counts monotonic."""
        if prev is None:
            return curr
        merged: dict[str, int] = {}
        for field in (
            "prompt_token_count",
            "cached_content_token_count",
            "tool_use_prompt_token_count",
            "candidates_token_count",
            "thoughts_token_count",
            "total_token_count",
        ):
            previous = getattr(prev, field, None)
            if previous is None:
                continue
            current = getattr(curr, field, None)
            if current is None or current < previous:
                merged[field] = previous
        if not merged:
            return curr
        return curr.model_copy(update=merged)

    @staticmethod
    def _is_plain_text_part(part: types.Part) -> bool:
        """Return True when ``part`` is a pure non-thought text fragment with no extra metadata."""
        if not isinstance(part, types.Part):
            return False
        if not isinstance(part.text, str) or not part.text or part.thought:
            return False
        if getattr(part, "model_extra", None):
            return False
        for field_name in type(part).model_fields:
            if field_name == "text":
                continue
            value = getattr(part, field_name, None)
            if value is not None and value is not False:
                return False
        return True

    @classmethod
    def _append_stream_parts(
        cls,
        accumulated_parts: list[types.Part],
        parts: list[types.Part],
    ) -> None:
        """Append streamed parts while coalescing adjacent pure non-thought text fragments.

        Creates a new ``types.Part`` when coalescing so caller-owned chunk parts
        are never mutated in place, and leaves parts with ``thought``,
        ``thought_signature``, tool calls, media, or server-side metadata intact.
        """
        for part in parts:
            if (
                accumulated_parts
                and cls._is_plain_text_part(accumulated_parts[-1])
                and cls._is_plain_text_part(part)
            ):
                prev_text = accumulated_parts[-1].text or ""
                accumulated_parts[-1] = types.Part.from_text(
                    text=prev_text + (part.text or "")
                )
            else:
                accumulated_parts.append(part)

    @staticmethod
    def _build_stream_raw_completion(
        final_chunk: types.GenerateContentResponse | None,
        *,
        candidate: types.Candidate | None,
        response_id: str | None,
        usage_metadata: types.GenerateContentResponseUsageMetadata | None,
    ) -> types.GenerateContentResponse | None:
        """Backfill the final candidate, response_id, and merged usage onto raw_completion."""
        if (
            final_chunk is None
            and candidate is None
            and response_id is None
            and usage_metadata is None
        ):
            return None
        updates: dict[str, object] = {}
        if candidate is not None:
            updates["candidates"] = [candidate]
        if response_id is not None:
            updates["response_id"] = response_id
        if usage_metadata is not None:
            updates["usage_metadata"] = usage_metadata
        if isinstance(final_chunk, types.GenerateContentResponse):
            return final_chunk.model_copy(update=updates) if updates else final_chunk
        return types.GenerateContentResponse.model_construct(
            candidates=(
                [candidate]
                if candidate is not None
                else getattr(final_chunk, "candidates", None)
            ),
            response_id=(
                response_id
                if response_id is not None
                else getattr(final_chunk, "response_id", None)
            ),
            usage_metadata=(
                usage_metadata
                if usage_metadata is not None
                else getattr(final_chunk, "usage_metadata", None)
            ),
        )

    @staticmethod
    def _ensure_usable_response(
        llm_response: LLMResponse,
        *,
        response_id: str | None = None,
        finish_reason: str | None = None,
    ) -> None:
        has_text_output = bool((llm_response.completion_text or "").strip())
        has_reasoning_output = bool((llm_response.reasoning_content or "").strip())
        has_tool_output = bool(llm_response.tools_call_args)
        if has_text_output or has_reasoning_output or has_tool_output:
            return
        raise EmptyModelOutputError(
            "Gemini completion has no usable output. "
            f"response_id={response_id}, finish_reason={finish_reason}"
        )

    @staticmethod
    def _check_finish_reason(finish_reason: types.FinishReason | None) -> None:
        if finish_reason == types.FinishReason.SAFETY:
            raise Exception("The model output failed Gemini platform safety checks.")

        if finish_reason in {
            types.FinishReason.PROHIBITED_CONTENT,
            types.FinishReason.SPII,
            types.FinishReason.BLOCKLIST,
        }:
            raise Exception("The model output violates Gemini platform policy.")

        # Older SDK releases do not expose IMAGE_SAFETY.
        if hasattr(types.FinishReason, "IMAGE_SAFETY"):
            if finish_reason == types.FinishReason.IMAGE_SAFETY:
                raise Exception("The model output violates Gemini platform policy.")

    def _process_content_parts(
        self,
        candidate: types.Candidate,
        llm_response: LLMResponse,
        *,
        validate_output: bool = True,
    ) -> MessageChain:
        """处理内容部分并构建消息链"""
        self._check_finish_reason(candidate.finish_reason)
        if not candidate.content:
            logger.debug("Gemini candidate has no content")
            if validate_output:
                raise EmptyModelOutputError(
                    "Gemini candidate content is empty. "
                    f"finish_reason={candidate.finish_reason}"
                )
            llm_response.result_chain = MessageChain(chain=[])
            return llm_response.result_chain

        finish_reason = candidate.finish_reason
        result_parts: list[types.Part] | None = candidate.content.parts

        if not result_parts:
            logger.debug("Gemini candidate has no parts")
            if validate_output:
                raise EmptyModelOutputError(
                    "Gemini candidate content parts are empty. "
                    f"finish_reason={candidate.finish_reason}"
                )
            llm_response.result_chain = MessageChain(chain=[])
            return llm_response.result_chain

        # 提取 reasoning content
        reasoning = self._extract_reasoning_content(candidate)
        if reasoning:
            llm_response.reasoning_content = reasoning

        chain = []
        part: types.Part

        # 暂时这样Fallback
        if all(
            part.inline_data
            and part.inline_data.mime_type
            and part.inline_data.mime_type.startswith("image/")
            for part in result_parts
        ):
            chain.append(
                Comp.Plain(
                    translate(
                        "gemini_image_fallback",
                        locale=get_config_locale(astrbot_config),
                    )
                )
            )
        server_side_parts: list[dict] = []
        call_indexes: dict[str, int] = {}
        for part in result_parts:
            # Skip thinking parts — their text is already captured via
            # _extract_reasoning_content above.  Including them here would
            # leak the model's internal reasoning into the user-facing message,
            # which also causes duplicate/triple replies on some platforms.
            if part.text and not part.thought:
                if chain and isinstance(chain[-1], Comp.Plain):
                    chain[-1].text += part.text
                else:
                    chain.append(Comp.Plain(part.text))

            if (call := part.function_call) and call.name:
                if getattr(call, "partial_args", None) or getattr(
                    call, "will_continue", False
                ):
                    raise ValueError("Incomplete Gemini tool arguments")
                tool_call_id = call.id or f"gemini_call_{uuid.uuid4().hex}"
                args = call.args or {}
                previous = call_indexes.get(tool_call_id)
                if previous is None:
                    call_indexes[tool_call_id] = len(llm_response.tools_call_ids)
                    llm_response.role = "tool"
                    llm_response.tools_call_name.append(call.name)
                    llm_response.tools_call_args.append(args)
                    llm_response.tools_call_ids.append(tool_call_id)
                elif (
                    llm_response.tools_call_name[previous] != call.name
                    or llm_response.tools_call_args[previous] != args
                ):
                    raise ValueError(
                        "Gemini reused a tool-call ID for a different call"
                    )
                if part.thought_signature:
                    ts_bs64 = base64.b64encode(part.thought_signature).decode("utf-8")
                    llm_response.tools_call_extra_content[tool_call_id] = {
                        "google": {"thought_signature": ts_bs64}
                    }

            if (
                part.inline_data
                and part.inline_data.mime_type
                and part.inline_data.mime_type.startswith("image/")
                and part.inline_data.data
            ):
                chain.append(Comp.Image.fromBytes(part.inline_data.data))

            if any(getattr(part, attr, None) for attr in _SERVER_SIDE_PART_ATTRS):
                server_side_parts.append(
                    part.model_dump(exclude_none=True, mode="json")
                )
            elif ts := part.thought_signature:
                # Only keep the last thinking signature from non-server-side parts.
                llm_response.reasoning_signature = base64.b64encode(ts).decode("utf-8")

        # Store server-side parts on the first custom tool call for replay.
        if server_side_parts and llm_response.tools_call_ids:
            google_extra = llm_response.tools_call_extra_content.setdefault(
                llm_response.tools_call_ids[0], {}
            ).setdefault("google", {})
            google_extra["server_parts"] = [
                *server_side_parts,
                *(google_extra.get("server_parts") or []),
            ]
        chain_result = MessageChain(chain=chain)
        llm_response.result_chain = chain_result
        if validate_output:
            self._ensure_usable_response(
                llm_response,
                response_id=None,
                finish_reason=str(finish_reason) if finish_reason is not None else None,
            )
        return chain_result

    async def _query(
        self,
        payloads: dict,
        tools: ToolSet | None,
        *,
        request_max_retries: int | None = None,
        conversation_id: str | None = None,
        retry_rate_limits: bool = True,
        client=None,
    ) -> LLMResponse:
        """非流式请求 Gemini API"""
        client = client if client is not None else self.client
        if client is None:
            raise RuntimeError("Gemini client is closed.")
        system_instruction = self._extract_system_instruction(payloads["messages"])

        model = payloads.get("model", self.get_model())

        modalities = ["TEXT"]
        if self.provider_config.get("gm_resp_image_modal", False):
            modalities.append("IMAGE")

        conversation = await self._prepare_conversation(payloads)
        recitation_retries = 0
        use_explicit_cache = self._explicit_cache_mode() != "off"
        result: types.GenerateContentResponse | None = None
        while True:
            cache_key_holder: list[tuple[str, str] | None] = []
            prefix_count_holder: list[int] = []
            config: types.GenerateContentConfig | None = None
            try:
                config = await self._prepare_query_config(
                    payloads,
                    tools,
                    payloads.get("tool_choice", "auto"),
                    system_instruction,
                    modalities,
                    conversation_id,
                    explicit_cache_client=client if use_explicit_cache else None,
                    explicit_cache_key_out=cache_key_holder,
                    conversation=conversation,
                    explicit_cache_prefix_count_out=prefix_count_holder,
                )
                cached_prefix_count = (
                    prefix_count_holder[0]
                    if config.cached_content and prefix_count_holder
                    else 0
                )
                active_conversation = (
                    conversation[cached_prefix_count:]
                    if cached_prefix_count > 0
                    else conversation
                )
                async with chat_request(
                    self,
                    "Gemini",
                    model,
                    lambda: client.models.generate_content(
                        model=model,
                        contents=cast(types.ContentListUnion, active_conversation),
                        config=config,
                    ),
                    conversation_id=conversation_id,
                    wire_tools=config.tools or (),
                    wire_messages=active_conversation,
                    wire_system=config.system_instruction,
                    cached_content=config.cached_content,
                    retry_rate_limits=retry_rate_limits,
                    max_attempts=request_max_retries,
                ) as (result, request):
                    if result.usage_metadata is not None:
                        request.usage = self._extract_usage(result.usage_metadata)
                    if not result.candidates:
                        raise EmptyModelOutputError("Gemini returned no candidates.")
                    if (
                        result.candidates[0].finish_reason
                        == types.FinishReason.RECITATION
                    ):
                        request.status = "error"
                        if recitation_retries >= 2:
                            raise RuntimeError(
                                "Gemini recitation persisted after two retries"
                            )
                        recitation_retries += 1
                        logger.warning(
                            "Gemini recitation detected. Retrying with unchanged generation parameters (%s/2).",
                            recitation_retries,
                        )
                        continue

                    llm_response = LLMResponse("assistant")
                    llm_response.raw_completion = result
                    llm_response.result_chain = self._process_content_parts(
                        result.candidates[0],
                        llm_response,
                    )
                    llm_response.id = result.response_id
                    if result.usage_metadata:
                        llm_response.usage = request.usage
                        # Internal thinking is billed, but its tokens are not replayed as history.
                        llm_response.context_token_usage = llm_response.usage.total - (
                            result.usage_metadata.thoughts_token_count or 0
                        )
                    return llm_response

            except APIError as e:
                if e.message is None:
                    e.message = ""
                if (
                    config is not None
                    and config.cached_content
                    and self._is_cached_content_error(e)
                ):
                    logger.info(
                        "Gemini cache rejected (status=%s). Retrying inline.",
                        e.code,
                    )
                    self._invalidate_explicit_cache(
                        cache_key_holder[0] if cache_key_holder else None,
                        model,
                        mark_negative=e.code != 404,
                    )
                    use_explicit_cache = False
                    grant_protocol_compat_retry(self)
                    continue
                if "Developer instruction is not enabled" in e.message:
                    logger.warning(
                        f"{model} does not support system prompts; removing it automatically. This may affect persona settings.",
                    )
                    system_instruction = None
                elif "Function calling is not enabled" in e.message:
                    logger.warning(
                        f"{model} does not support function calling; removing tools automatically."
                    )
                    tools = None
                elif (
                    "Multi-modal output is not supported" in e.message
                    or "Model does not support the requested response modalities"
                    in e.message
                    or "only supports text output" in e.message
                ):
                    logger.warning(
                        f"{model} does not support multimodal output; falling back to TEXT modality.",
                    )
                    modalities = ["TEXT"]
                else:
                    raise
                continue

    async def _query_stream(
        self,
        payloads: dict,
        tools: ToolSet | None,
        *,
        request_max_retries: int | None = None,
        conversation_id: str | None = None,
        retry_rate_limits: bool = True,
        client=None,
    ) -> AsyncGenerator[LLMResponse, None]:
        """流式请求 Gemini API"""
        client = client if client is not None else self.client
        if client is None:
            raise RuntimeError("Gemini client is closed.")
        system_instruction = self._extract_system_instruction(payloads["messages"])
        model = payloads.get("model", self.get_model())
        conversation = await self._prepare_conversation(payloads)

        # Only the completed batch is executable. Text deltas remain live.
        accumulated_parts: list[types.Part] = []
        response_id = None
        final_chunk = None
        finish_reason = None
        context_token_usage = None
        merged_usage_metadata: types.GenerateContentResponseUsageMetadata | None = None
        use_explicit_cache = self._explicit_cache_mode() != "off"

        async with AsyncExitStack() as request_stack:
            while True:
                cache_key_holder: list[tuple[str, str] | None] = []
                prefix_count_holder: list[int] = []
                config: types.GenerateContentConfig | None = None
                try:
                    config = await self._prepare_query_config(
                        payloads,
                        tools,
                        payloads.get("tool_choice", "auto"),
                        system_instruction,
                        conversation_id=conversation_id,
                        explicit_cache_client=client if use_explicit_cache else None,
                        explicit_cache_key_out=cache_key_holder,
                        conversation=conversation,
                        explicit_cache_prefix_count_out=prefix_count_holder,
                    )
                    cached_prefix_count = (
                        prefix_count_holder[0]
                        if config.cached_content and prefix_count_holder
                        else 0
                    )
                    active_conversation = (
                        conversation[cached_prefix_count:]
                        if cached_prefix_count > 0
                        else conversation
                    )
                    result, request = await request_stack.enter_async_context(
                        chat_request(
                            self,
                            "Gemini",
                            model,
                            lambda: client.models.generate_content_stream(
                                model=model,
                                contents=cast(
                                    types.ContentListUnion, active_conversation
                                ),
                                config=config,
                            ),
                            conversation_id=conversation_id,
                            wire_tools=config.tools or (),
                            wire_messages=active_conversation,
                            wire_system=config.system_instruction,
                            cached_content=config.cached_content,
                            retry_rate_limits=retry_rate_limits,
                            max_attempts=request_max_retries,
                            streaming=True,
                        )
                    )
                    break
                except APIError as e:
                    if e.message is None:
                        e.message = ""
                    if (
                        config is not None
                        and config.cached_content
                        and self._is_cached_content_error(e)
                    ):
                        logger.info(
                            "Gemini cache rejected (status=%s). Retrying inline.",
                            e.code,
                        )
                        self._invalidate_explicit_cache(
                            cache_key_holder[0] if cache_key_holder else None,
                            model,
                            mark_negative=e.code != 404,
                        )
                        use_explicit_cache = False
                        grant_protocol_compat_retry(self)
                        continue
                    if "Developer instruction is not enabled" in e.message:
                        logger.warning(
                            f"{model} does not support system prompts; removing it automatically. This may affect persona settings.",
                        )
                        system_instruction = None
                    elif "Function calling is not enabled" in e.message:
                        logger.warning(
                            f"{model} does not support function calling; removing tools automatically."
                        )
                        tools = None
                    else:
                        raise
                    continue

            async for chunk in result:
                request.mark_first_chunk()
                if chunk.usage_metadata is not None:
                    merged_usage_metadata = self._merge_usage_metadata(
                        merged_usage_metadata, chunk.usage_metadata
                    )
                    request.usage = self._extract_usage(merged_usage_metadata)
                    context_token_usage = request.usage.total - (
                        merged_usage_metadata.thoughts_token_count or 0
                    )
                response_id = chunk.response_id or response_id
                if not chunk.candidates:
                    continue
                final_chunk = chunk
                candidate = chunk.candidates[0]
                if candidate.finish_reason:
                    finish_reason = candidate.finish_reason
                if not candidate.content or not candidate.content.parts:
                    continue

                parts = candidate.content.parts
                self._append_stream_parts(accumulated_parts, parts)
                text = "".join(
                    part.text for part in parts if part.text and not part.thought
                )
                reasoning = self._extract_reasoning_content(candidate)
                if text.strip():
                    request.mark_first_token()
                if text or reasoning:
                    yield LLMResponse(
                        "assistant",
                        is_chunk=True,
                        id=response_id,
                        result_chain=MessageChain([Comp.Plain(text)]) if text else None,
                        reasoning_content=reasoning or None,
                    )

            # Keep final validation inside the request so a truncated stream
            # cannot be recorded as a successful, executable tool batch.
            # Defer finish_reason checks to _process_content_parts so streaming
            # matches non-streaming behavior and plugins wrapping
            # _process_content_parts (e.g. gemini_content_keeper) can inspect
            # accumulated parts alongside the final finish_reason.
            final_candidate: types.Candidate | None = None
            if accumulated_parts or finish_reason is not None:
                base_candidate = (
                    final_chunk.candidates[0]
                    if final_chunk is not None
                    and getattr(final_chunk, "candidates", None)
                    else None
                )
                content = (
                    types.Content.model_construct(role="model", parts=accumulated_parts)
                    if accumulated_parts
                    else None
                )
                if isinstance(base_candidate, types.Candidate):
                    final_candidate = base_candidate.model_copy(
                        update={
                            "content": content,
                            "finish_reason": finish_reason,
                        }
                    )
                else:
                    final_candidate = types.Candidate.model_construct(
                        content=content,
                        finish_reason=finish_reason,
                    )

            completed_response = LLMResponse(
                "assistant",
                id=response_id,
                raw_completion=self._build_stream_raw_completion(
                    final_chunk,
                    candidate=final_candidate,
                    response_id=response_id,
                    usage_metadata=merged_usage_metadata,
                ),
            )
            if final_candidate is not None:
                self._process_content_parts(
                    final_candidate, completed_response, validate_output=False
                )
            self._ensure_usable_response(
                completed_response,
                response_id=response_id,
                finish_reason=str(finish_reason) if finish_reason is not None else None,
            )

            if request.usage is not None and request.usage.output == 0:
                visible_text = completed_response.completion_text or ""
                reasoning_text = completed_response.reasoning_content or ""
                has_tool_calls = bool(completed_response.tools_call_name)
                if visible_text.strip() or reasoning_text.strip() or has_tool_calls:
                    counter = EstimateTokenCounter()
                    visible_est = counter._estimate_tokens(visible_text)
                    if has_tool_calls:
                        tool_json = json.dumps(
                            [
                                {"name": n, "args": a}
                                for n, a in zip(
                                    completed_response.tools_call_name,
                                    completed_response.tools_call_args,
                                )
                            ],
                            ensure_ascii=False,
                        )
                        visible_est += counter._estimate_tokens(tool_json)
                    reasoning_est = counter._estimate_tokens(reasoning_text)
                    estimated_output = max(1, visible_est + reasoning_est)
                    estimated_visible = (
                        max(1, visible_est)
                        if (visible_text.strip() or has_tool_calls)
                        else 0
                    )
                    request.usage.estimated_output = estimated_output
                    request.usage.output = estimated_output
                    request.usage.source = "estimated"
                    context_token_usage = request.usage.input + estimated_visible
                    logger.debug(
                        "Gemini stream relay reported 0 output tokens despite non-empty "
                        "output; estimated %d output tokens locally.",
                        estimated_output,
                    )

            if (
                request.time_to_first_chunk is not None
                and request.time_to_first_token is not None
                and (request.time_to_first_token - request.time_to_first_chunk) >= 1.0
            ):
                logger.debug(
                    "Gemini stream TTFT breakdown: first_chunk=%.2fs, first_token=%.2fs "
                    "(hidden thinking/buffer gap=%.2fs).",
                    request.time_to_first_chunk,
                    request.time_to_first_token,
                    request.time_to_first_token - request.time_to_first_chunk,
                )

            completed_response.usage = request.usage
            completed_response.context_token_usage = context_token_usage

        yield completed_response

    @share_chat_budget
    async def text_chat(
        self,
        prompt=None,
        session_id=None,
        image_urls=None,
        audio_urls=None,
        func_tool=None,
        contexts=None,
        system_prompt=None,
        tool_calls_result=None,
        model=None,
        extra_user_content_parts=None,
        tool_choice: Literal["auto", "required", "none"] = "auto",
        request_max_retries: int | None = None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
        **kwargs,
    ) -> LLMResponse:
        conversation_id = kwargs.pop("conversation_id", None)
        if contexts is None:
            contexts = []
        new_record = None
        if prompt is not None:
            new_record = await self.assemble_context(
                prompt or "",
                image_urls,
                audio_urls,
                extra_user_content_parts,
            )
        context_query = self._ensure_message_to_dicts(contexts)
        if new_record:
            context_query.append(new_record)
        if system_prompt:
            context_query.insert(0, {"role": "system", "content": system_prompt})

        for part in context_query:
            if "_no_save" in part:
                del part["_no_save"]
            content = part.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and "_no_save" in item:
                        del item["_no_save"]

        # tool calls result
        if tool_calls_result:
            if not isinstance(tool_calls_result, list):
                context_query.extend(tool_calls_result.to_openai_messages())
            else:
                for tcr in tool_calls_result:
                    context_query.extend(tcr.to_openai_messages())

        model = model or self.get_model()

        payloads = {"messages": context_query, "model": model}
        if reasoning_effort is not None:
            payloads["reasoning_effort"] = reasoning_effort
        if thinking_budget is not None:
            payloads["thinking_budget"] = thinking_budget
        if func_tool and not func_tool.empty():
            payloads["tool_choice"] = tool_choice

        retry = 10
        keys = self.api_keys.copy()

        for _ in range(retry):
            # Keep the credential and SDK client paired if another request
            # rotates the provider while this attempt is in flight.
            request_key = self.chosen_api_key
            request_client = self.client
            try:
                query_kwargs = {}
                if len(keys) > 1:
                    query_kwargs["retry_rate_limits"] = False
                if conversation_id:
                    query_kwargs["conversation_id"] = conversation_id
                return await self._query(
                    payloads,
                    func_tool,
                    request_max_retries=request_max_retries,
                    client=request_client,
                    **query_kwargs,
                )
            except APIError as e:
                if await self._handle_api_error(e, keys, request_key):
                    continue
                break

        raise Exception("Gemini request failed.")

    @share_chat_budget
    async def text_chat_stream(
        self,
        prompt=None,
        session_id=None,
        image_urls=None,
        audio_urls=None,
        func_tool=None,
        contexts=None,
        system_prompt=None,
        tool_calls_result=None,
        model=None,
        tool_choice: Literal["auto", "required", "none"] = "auto",
        request_max_retries: int | None = None,
        reasoning_effort: str | None = None,
        thinking_budget: int | None = None,
        *,
        extra_user_content_parts=None,
        **kwargs,
    ) -> AsyncGenerator[LLMResponse, None]:
        async def non_streaming() -> LLMResponse:
            return await self.text_chat(
                prompt=prompt,
                session_id=session_id,
                image_urls=image_urls,
                audio_urls=audio_urls,
                func_tool=func_tool,
                contexts=contexts,
                system_prompt=system_prompt,
                tool_calls_result=tool_calls_result,
                model=model,
                extra_user_content_parts=extra_user_content_parts,
                tool_choice=tool_choice,
                request_max_retries=request_max_retries,
                reasoning_effort=reasoning_effort,
                thinking_budget=thinking_budget,
                **kwargs,
            )

        if not self.should_use_streaming(True):
            yield await non_streaming()
            return

        conversation_id = kwargs.get("conversation_id")
        if contexts is None:
            contexts = []
        new_record = None
        if prompt is not None:
            new_record = await self.assemble_context(
                prompt or "",
                image_urls,
                audio_urls,
                extra_user_content_parts,
            )
        context_query = self._ensure_message_to_dicts(contexts)
        if new_record:
            context_query.append(new_record)
        if system_prompt:
            context_query.insert(0, {"role": "system", "content": system_prompt})

        for part in context_query:
            if "_no_save" in part:
                del part["_no_save"]
            content = part.get("content")
            if isinstance(content, list):
                for item in content:
                    if isinstance(item, dict) and "_no_save" in item:
                        del item["_no_save"]

        # tool calls result
        if tool_calls_result:
            if not isinstance(tool_calls_result, list):
                context_query.extend(tool_calls_result.to_openai_messages())
            else:
                for tcr in tool_calls_result:
                    context_query.extend(tcr.to_openai_messages())

        model = model or self.get_model()

        payloads = {"messages": context_query, "model": model}
        if reasoning_effort is not None:
            payloads["reasoning_effort"] = reasoning_effort
        if thinking_budget is not None:
            payloads["thinking_budget"] = thinking_budget
        if func_tool and not func_tool.empty():
            payloads["tool_choice"] = tool_choice

        retry = 10
        keys = self.api_keys.copy()

        for _ in range(retry):
            request_key = self.chosen_api_key
            request_client = self.client
            emitted_any = False
            completed = False
            try:
                query_kwargs = {}
                if len(keys) > 1:
                    query_kwargs["retry_rate_limits"] = False
                if conversation_id:
                    query_kwargs["conversation_id"] = conversation_id
                async with aclosing(
                    self._query_stream(
                        payloads,
                        func_tool,
                        request_max_retries=request_max_retries,
                        client=request_client,
                        **query_kwargs,
                    )
                ) as responses:
                    async for response in responses:
                        emitted_any = True
                        if not response.is_chunk:
                            completed = True
                        yield response
                if completed:
                    self.record_stream_health(empty_output=False)
                break
            except EmptyModelOutputError:
                if not emitted_any:
                    self.record_stream_health(empty_output=True)
                    if self.resolve_streaming_mode() == "auto":
                        logger.warning(
                            "Gemini stream returned empty output on %s in auto streaming "
                            "mode; retrying single request non-streaming.",
                            model,
                        )
                        yield await non_streaming()
                        return
                raise
            except APIError as e:
                if emitted_any:
                    raise
                if await self._handle_api_error(e, keys, request_key):
                    continue
                break

    async def get_models(self):
        client = self.client
        if client is None:
            raise RuntimeError("Gemini client is closed.")
        try:
            models = await retry_provider_request(
                "Gemini",
                lambda: client.models.list(),
            )
            return [
                m.name.replace("models/", "")
                for m in models
                if m.supported_actions
                and "generateContent" in m.supported_actions
                and m.name
            ]
        except APIError as e:
            raise Exception(f"Failed to fetch Gemini model list: {e.message}")

    def get_current_key(self) -> str:
        return self.chosen_api_key

    def get_keys(self) -> list[str]:
        return self.api_keys

    def set_key(self, key) -> None:
        self.chosen_api_key = key
        self._init_client()

    async def assemble_context(
        self,
        text: str,
        image_urls: list[str] | None = None,
        audio_urls: list[str] | None = None,
        extra_user_content_parts: list[ContentPart] | None = None,
    ):
        """组装上下文。"""

        async def resolve_image_part(image_url: str) -> dict | None:
            media_type = _media_type_for_image_ref(image_url)
            try:
                image_data = await resolve_media_ref_to_base64_data(
                    image_url,
                    media_type=media_type,
                )
                if not image_data:
                    logger.warning(
                        "Media preprocessing returned no data; ignoring it: %s",
                        describe_media_ref(image_url),
                    )
                    return None
                image_data = await self._normalize_gemini_image_data(image_data)
            except Exception as exc:
                if not is_recoverable_image_error(exc):
                    raise
                logger.warning(
                    "Media preprocessing failed (%s); ignoring it: %s",
                    type(exc).__name__,
                    describe_media_ref(image_url),
                )
                return None
            return {
                "type": "image_url",
                "image_url": {"url": image_data.to_data_url()},
            }

        async def resolve_audio_part(audio_path: str) -> dict | None:
            try:
                audio_data = await resolve_media_ref_to_base64_data(
                    audio_path,
                    media_type="audio",
                    strict=True,
                )
            except Exception as exc:
                logger.warning(
                    "Audio preprocessing failed; ignoring it. Error: %s", exc
                )
                return None

            if not audio_data:
                logger.warning("Audio preprocessing returned no data; ignoring it.")
                return None
            return {
                "type": "audio_url",
                "audio_url": {"url": audio_data.to_data_url()},
            }

        # 构建内容块列表
        content_blocks = []

        # 1. 用户原始发言（OpenAI 建议：用户发言在前）
        if text:
            content_blocks.append({"type": "text", "text": text})
        elif image_urls:
            # 如果没有文本但有图片，添加占位文本
            content_blocks.append({"type": "text", "text": "[Image]"})
        elif audio_urls:
            content_blocks.append({"type": "text", "text": "[Audio]"})
        elif extra_user_content_parts:
            # 如果只有额外内容块，也需要添加占位文本
            content_blocks.append({"type": "text", "text": " "})

        # 2. 额外的内容块（系统提醒、指令等）
        if extra_user_content_parts:
            for part in extra_user_content_parts:
                if isinstance(part, TextPart):
                    content_blocks.append({"type": "text", "text": part.text})
                elif isinstance(part, ImageURLPart):
                    image_part = await resolve_image_part(part.image_url.url)
                    if image_part:
                        content_blocks.append(image_part)
                elif isinstance(part, AudioURLPart):
                    audio_part = await resolve_audio_part(part.audio_url.url)
                    if audio_part:
                        content_blocks.append(audio_part)
                else:
                    raise ValueError(
                        f"Unsupported extra content part type: {type(part)}"
                    )

        # 3. 图片内容
        if image_urls:
            for image_url in image_urls:
                image_part = await resolve_image_part(image_url)
                if image_part:
                    content_blocks.append(image_part)

        if audio_urls:
            for audio_path in audio_urls:
                audio_part = await resolve_audio_part(audio_path)
                if audio_part:
                    content_blocks.append(audio_part)

        # 如果只有主文本且没有额外内容块和图片，返回简单格式以保持向后兼容
        if (
            text
            and not extra_user_content_parts
            and not image_urls
            and not audio_urls
            and len(content_blocks) == 1
            and content_blocks[0]["type"] == "text"
        ):
            return {"role": "user", "content": content_blocks[0]["text"]}

        # 否则返回多模态格式
        return {"role": "user", "content": content_blocks}

    async def encode_image_bs64(self, image_url: str) -> str:
        """将图片转换为 base64"""
        image_data = await resolve_media_ref_to_base64_data(
            image_url,
            media_type=_media_type_for_image_ref(image_url),
            strict=True,
        )
        if image_data is None:
            raise RuntimeError(
                f"Failed to encode image data: {describe_media_ref(image_url)}"
            )
        return image_data.to_data_url()

    async def _close_httpx_client(self, client: httpx.AsyncClient | None) -> None:
        """Safely close an httpx.AsyncClient, swallowing errors for idempotency."""
        if client is None:
            return
        try:
            await client.aclose()
        except Exception as e:
            # Idempotent: ignore errors from already-closed or broken clients,
            # but log at debug to aid diagnosing unexpected shutdown issues.
            logger.debug(f"[Gemini] Ignored error while closing httpx client: {e}")

    async def terminate(self) -> None:
        # Close the active Gemini client (external httpx client is managed
        # separately so genai.Client.aclose skips it).
        if self.client is not None:
            try:
                await self.client.aclose()
            except Exception:
                pass
            self.client = None

        await self._close_httpx_client(self._http_client)
        self._http_client = None
        self._explicit_cache = None
