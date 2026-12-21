"""Build search queries and present structured knowledge-base results."""

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from astrbot.core import astrbot_config
from astrbot.core.i18n import get_config_locale, translate

_QUOTED_PREFIX = "<Quoted Message>\n"
_QUOTED_SUFFIX = "\n</Quoted Message>"
_QUOTED_SENDER_RE = re.compile(r"^\([^()\n]{1,80}\):\s*")
_PLACEHOLDER_RE = re.compile(
    r"(?:<attachment>|<提及自己>|\[提及机器人\]|\[Empty Text\]"
    r"|\[图片\]|\[语音\]|\[音频\]|\[视频\]|\[文件\]"
    r"|\[Image unavailable\]|\[Voice unavailable\])"
)
_MAX_QUOTED_EXCERPT_CHARS = 300


def extract_retrieval_query(
    prompt: str | None,
    extra_user_content_parts: Sequence[Any] = (),
    *,
    prompt_prefix: str | None = None,
) -> str:
    """Derive clean retrieval query text from user text and optional quoted content.

    Pure placeholder tokens (such as ``<attachment>`` or ``<提及自己>``) and
    optional configured ``prompt_prefix`` wrappers are stripped so empty
    attachment/mention turns or prompt templates do not pollute vector lookups.

    Args:
        prompt: Raw or current user prompt text.
        extra_user_content_parts: Additional user parts that may contain a
            ``<Quoted Message>`` block.
        prompt_prefix: Optional configured ``prompt_prefix`` string or
            ``{{prompt}}`` template to strip from ``prompt`` before cleaning.

    Returns:
        Normalized retrieval query string, or an empty string if no substantive
        text is present.
    """
    raw_prompt = prompt if isinstance(prompt, str) else ""
    if isinstance(prompt_prefix, str) and prompt_prefix and raw_prompt:
        if "{{prompt}}" in prompt_prefix:
            before, after = prompt_prefix.split("{{prompt}}", 1)
            if not before or raw_prompt.startswith(before):
                raw_prompt = raw_prompt.removeprefix(before)
                if after and raw_prompt.endswith(after):
                    raw_prompt = raw_prompt.removesuffix(after)
        elif raw_prompt.startswith(prompt_prefix):
            raw_prompt = raw_prompt.removeprefix(prompt_prefix)
    clean_prompt = " ".join(_PLACEHOLDER_RE.sub(" ", raw_prompt).split())

    quoted_excerpt = ""
    for part in extra_user_content_parts or ():
        if isinstance(part, Mapping):
            text = part.get("text") if part.get("type") == "text" else None
        else:
            text = (
                getattr(part, "text", None)
                if getattr(part, "type", None) == "text"
                else None
            )
        if not (isinstance(text, str) and text.startswith(_QUOTED_PREFIX)):
            continue
        body = text[len(_QUOTED_PREFIX) :]
        if body.endswith(_QUOTED_SUFFIX):
            body = body[: -len(_QUOTED_SUFFIX)]
        body = _QUOTED_SENDER_RE.sub("", body.strip(), count=1)
        body = " ".join(_PLACEHOLDER_RE.sub(" ", body).split())
        if body:
            quoted_excerpt = body[:_MAX_QUOTED_EXCERPT_CHARS]
            break

    if clean_prompt and quoted_excerpt:
        return f"{clean_prompt}\n{quoted_excerpt}"
    return clean_prompt or quoted_excerpt


def relevance_score(value: object) -> float:
    """Return a finite nonnegative relevance score, or zero for invalid inputs.

    Args:
        value: A configured threshold or an upstream score.

    Returns:
        A score suitable for a positive threshold comparison.
    """
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        return 0.0
    try:
        score = float(value)
    except (ValueError, OverflowError):
        return 0.0
    return score if math.isfinite(score) and score > 0 else 0.0


def format_context(rows: list[dict], locale: str | None = None) -> str:
    """Render full and threshold-filtered results with the same locale rules.

    Args:
        rows: Structured findings in relevance order.
        locale: Optional language override.

    Returns:
        Localized results retaining each source and score.
    """
    locale = locale or get_config_locale(astrbot_config)
    lines = [translate("kb_context_header", locale=locale)]
    for index, row in enumerate(rows, 1):
        sources = [str(row.get("doc_name") or "")]
        sources.extend(
            f"{item['kb_name']} / {item['doc_name']}"
            for item in row.get("additional_sources", ())
            if item["doc_id"] != row.get("doc_id")
        )
        lines.append(
            translate(
                "kb_context_item",
                locale=locale,
                index=row.get("reference", index),
                kb_name=row.get("kb_name", ""),
                doc_name=" | ".join(dict.fromkeys(sources)),
                content=row["content"],
                score=row["score"],
            )
        )
    return "\n".join(lines)
