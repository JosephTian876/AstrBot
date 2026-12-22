import json
import re
import time
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..message import AudioURLPart, ImageURLPart, Message, TextPart, ThinkPart

if TYPE_CHECKING:
    from astrbot import logger
else:
    try:
        from astrbot import logger
    except ImportError:
        import logging

        logger = logging.getLogger("astrbot")


@runtime_checkable
class TokenCounter(Protocol):
    """
    Protocol for token counters.
    Provides an interface for counting tokens in message lists.
    """

    def count_tokens(
        self, messages: list[Message], trusted_token_usage: int = 0
    ) -> int:
        """Count the total tokens in the message list.

        Args:
            messages: The message list.
            trusted_token_usage: The total token usage that LLM API returned.
                For some cases, this value is more accurate.
                But some API does not return it, so the value defaults to 0.

        Returns:
            The total token count.
        """
        ...


# 图片/音频 token 开销估算值，参考 OpenAI vision pricing:
# low-res ~85 tokens, high-res ~170 per 512px tile, 通常几百到上千。
# 这里取一个保守中位数，宁可偏高触发压缩也不要偏低导致 API 报错。
IMAGE_TOKEN_ESTIMATE = 765
AUDIO_TOKEN_ESTIMATE = 500

# An emoji costs about 2 tokens per character under common BPE tokenizers, and
# flag or zero width joiner sequences cost more. The plain text rate of 0.3
# underestimates an emoji heavy context by an order of magnitude.
EMOJI_TOKEN_ESTIMATE = 2.0

# Emoji blocks, the miscellaneous symbols and dingbats block, the variation
# selectors and the zero width joiner that build flag and multi person emoji.
EMOJI_PATTERN = re.compile("[\u200d\u2600-\u27bf\ufe00-\ufe0f\U0001f000-\U0001faff]")


class EstimateTokenCounter:
    """Estimate token counter implementation.
    Provides a simple estimation of token count based on character types.

    Supports multimodal content: images, audio, and thinking parts
    are all counted so that the context compressor can trigger in time.
    """

    # Lower-bound calibration for detecting broken relays that drop history/tool
    # payloads while avoiding false positives on high-compression tokenizers
    # (e.g. Gemini SentencePiece ~0.20 tok/char on mixed JSON/chat logs or
    # ~258 tok/image vs IMAGE_TOKEN_ESTIMATE=765).
    _UNDERREPORT_RATIO: float = 0.30
    _UNDERREPORT_IMAGE_MIN_TOKENS: int = 85
    _UNDERREPORT_AUDIO_MIN_TOKENS: int = 100
    _UNDERREPORT_MIN_TEXT_TOKENS: int = 512
    _UNDERREPORT_MIN_TOTAL_TOKENS: int = 2048
    _UNDERREPORT_WARN_INTERVAL_S: float = 60.0
    _last_underreport_warn_at: float = 0.0

    def _measure_components(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        extra_overhead_tokens: int = 0,
    ) -> tuple[int, int, int]:
        """Return ``(text_and_tool_tokens, image_count, audio_count)``."""
        text_and_tool_total = max(0, int(extra_overhead_tokens))
        image_count = 0
        audio_count = 0
        for msg in messages:
            is_mapping = isinstance(msg, Mapping)
            content = (
                msg.get("content") if is_mapping else getattr(msg, "content", None)
            )
            if isinstance(content, str):
                text_and_tool_total += self._estimate_tokens(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, TextPart):
                        text_and_tool_total += self._estimate_tokens(part.text)
                    elif isinstance(part, ThinkPart):
                        text_and_tool_total += self._estimate_tokens(part.think)
                    elif isinstance(part, ImageURLPart):
                        image_count += 1
                    elif isinstance(part, AudioURLPart):
                        audio_count += 1
                    elif isinstance(part, Mapping):
                        part_type = part.get("type")
                        if part_type == "text":
                            text = part.get("text")
                            if isinstance(text, str):
                                text_and_tool_total += self._estimate_tokens(text)
                        elif part_type in {"thinking", "think", "reasoning"}:
                            think = (
                                part.get("thinking")
                                or part.get("think")
                                or part.get("text")
                            )
                            if isinstance(think, str):
                                text_and_tool_total += self._estimate_tokens(think)
                        elif part_type in {"image_url", "image", "input_image"}:
                            image_count += 1
                        elif part_type in {"audio_url", "input_audio", "audio"}:
                            audio_count += 1

            tool_calls = (
                msg.get("tool_calls")
                if is_mapping
                else getattr(msg, "tool_calls", None)
            )
            if tool_calls:
                for tc in tool_calls:
                    tc_str = json.dumps(
                        tc if isinstance(tc, dict) else tc.model_dump(),
                        ensure_ascii=False,
                    )
                    text_and_tool_total += self._estimate_tokens(tc_str)

        return text_and_tool_total, image_count, audio_count

    def estimate_usage_bounds(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        extra_overhead_tokens: int = 0,
    ) -> tuple[int, int, bool]:
        """Estimate ``(local_est, underreport_floor, substantial_local)``.

        ``local_est`` preserves the conservative character/media estimate used
        when API usage is unavailable. ``underreport_floor`` separates media
        from text/tool estimates so legitimate high-compression tokenizers and
        lower provider image billing (e.g. 85-258 tokens/image vs 765) do not
        trip the severe-underreport guard while genuinely broken relays (e.g.
        reporting 0 or a few hundred tokens for large prompts) are still caught.
        """
        text_and_tool_total, image_count, audio_count = self._measure_components(
            messages, extra_overhead_tokens=extra_overhead_tokens
        )
        media_total = (
            image_count * IMAGE_TOKEN_ESTIMATE + audio_count * AUDIO_TOKEN_ESTIMATE
        )
        local_est = text_and_tool_total + media_total
        underreport_floor = (
            int(text_and_tool_total * self._UNDERREPORT_RATIO)
            + image_count * self._UNDERREPORT_IMAGE_MIN_TOKENS
            + audio_count * self._UNDERREPORT_AUDIO_MIN_TOKENS
        )
        substantial_local = (
            text_and_tool_total >= self._UNDERREPORT_MIN_TEXT_TOKENS
            or local_est >= self._UNDERREPORT_MIN_TOTAL_TOKENS
        )
        return local_est, underreport_floor, substantial_local

    def count_tokens(
        self,
        messages: Sequence[Message | Mapping[str, Any]],
        trusted_token_usage: int = 0,
        extra_overhead_tokens: int = 0,
        *,
        allow_underreport_guard: bool = True,
    ) -> int:
        """Count tokens in ``messages`` with a guarded floor against under-reporting.

        When an upstream provider or relay severely under-reports
        ``trusted_token_usage`` relative to the calibrated underreport floor
        (for example, counting only plain text while omitting tool calls, tool
        results, or tool schemas), fall back to ``max(trusted_token_usage,
        local_est)`` so context compaction still triggers before hitting API
        context limits.

        Args:
            messages: Conversation messages (``Message`` instances or wire dicts)
                to measure.
            trusted_token_usage: Provider-reported prompt/context token count,
                or 0 when unavailable.
            extra_overhead_tokens: Additional estimated prompt overhead not
                represented in ``messages`` (such as active tool schemas or a
                separately supplied system prompt).
            allow_underreport_guard: When ``False``, trust ``trusted_token_usage``
                directly without comparing against ``messages`` (used when
                ``messages`` is unprojected history and ``trusted_token_usage``
                was already validated against the projected wire payload).

        Returns:
            Guarded total token count estimate.
        """
        if trusted_token_usage > 0 and not allow_underreport_guard:
            return trusted_token_usage

        local_est, underreport_floor, substantial_local = self.estimate_usage_bounds(
            messages, extra_overhead_tokens=extra_overhead_tokens
        )

        if trusted_token_usage > 0:
            if substantial_local and trusted_token_usage < underreport_floor:
                now = time.monotonic()
                if (
                    now - self._last_underreport_warn_at
                    >= self._UNDERREPORT_WARN_INTERVAL_S
                ):
                    self._last_underreport_warn_at = now
                    logger.warning(
                        "Provider reported suspiciously low token usage (%d vs local estimate %d, floor %d); "
                        "using guarded lower bound %d for context tracking.",
                        trusted_token_usage,
                        local_est,
                        underreport_floor,
                        max(trusted_token_usage, local_est),
                    )
                return max(trusted_token_usage, local_est)
            return trusted_token_usage

        return local_est

    def _estimate_tokens(self, text: str) -> int:
        if text.isascii():
            return int(len(text) * 0.3)

        chinese_count = len([c for c in text if "\u4e00" <= c <= "\u9fff"])
        emoji_count = len(EMOJI_PATTERN.findall(text))
        other_count = len(text) - chinese_count - emoji_count
        return int(
            chinese_count * 0.6 + emoji_count * EMOJI_TOKEN_ESTIMATE + other_count * 0.3
        )
