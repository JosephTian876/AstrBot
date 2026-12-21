"""Lossless, turn-scoped presentation of retrieved knowledge."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from astrbot.core.agent.message import Message, TextPart

from .query import format_context

if TYPE_CHECKING:
    from astrbot.core.platform.astr_message_event import AstrMessageEvent
    from astrbot.core.star.context import Context

KB_RESULTS_HEADER = "[Related Knowledge Base Results]:"
_AUTO_PREFIX = KB_RESULTS_HEADER + "\n"


class KnowledgeEvidence:
    """Index only structured results returned to this particular agent run."""

    def __init__(self, event: AstrMessageEvent, context: Context) -> None:
        self._event = event
        self._context = context
        self._audience: tuple | None = None
        self._batches: dict[str, tuple[list[dict], str]] = {}
        self._references: dict[tuple, int] = {}

    def scope(self) -> tuple:
        """Capture the current audience, persona and allowed source selection."""
        event = self._event
        config = self._context.get_config(umo=event.unified_msg_origin)
        return (
            event.unified_msg_origin,
            event.get_self_id(),
            event.get_sender_id(),
            event.role,
            event.get_extra("_api_key_allow_admin_role"),
            event.get_extra("_trace_persona_id"),
            tuple(config.get("kb_names") or ()),
        )

    def remember(
        self, scope: tuple, text: str, results: list[dict], *, notice: str = ""
    ) -> None:
        """Register a full result without rewriting the tool event or history.

        Args:
            scope: Authorization snapshot taken before retrieval.
            text: Exact rendered output, used only to recognize unchanged results.
            results: Ranked chunks including their original source identifiers.
            notice: Any partial-result warning that must survive projection.
        """
        if (
            scope != self.scope()
            or self._event.is_stopped()
            or (self._audience is not None and self._audience != scope)
        ):
            raise PermissionError("Knowledge access changed during retrieval")
        self._audience = scope
        rows = []
        if results and all(
            isinstance(row, dict)
            and all(row.get(k) for k in ("kb_id", "doc_id", "chunk_id", "content"))
            and isinstance(row.get("score"), (int, float))
            for row in results
        ):
            rows = [row.copy() for row in results]
        batch = rows, notice
        if self._batches.setdefault(text, batch) != batch:
            # Identical display text may belong to two distinct source versions.
            self._batches[text] = [], notice

    def _reference(self, row: dict) -> int:
        """Keep existing reference numbers stable when the prefix is compacted."""
        sources = tuple(
            (source["kb_id"], source["doc_id"], source["chunk_id"])
            for source in row.get("additional_sources", ())
        )
        key = (row["kb_id"], row["doc_id"], row["chunk_id"], row["content"], sources)
        return self._references.setdefault(key, len(self._references) + 1)

    def project(self, messages: list[Message] | list[dict[str, Any]]) -> list:
        """Replace repeats only when the original is in this outgoing context.

        Rebuild visibility on every request, including retries and compaction.
        Message IDs, tool-call pairs and stored text remain untouched.

        Args:
            messages: A candidate model request in conversation order.

        Returns:
            A copy-on-write request with references to still-visible originals.
        """
        if not self._batches:
            return messages
        authorized = self._audience == self.scope() and not self._event.is_stopped()
        seen: set[int] = set()
        low_gain = 0
        projected = list(messages)

        def present(text: str) -> str:
            nonlocal low_gain
            batch = self._batches.get(text)
            suffix = ""
            if batch is None:
                # The runner can append its standard same-argument reminder.
                output, marker, note = text.rpartition("\n\n[SYSTEM NOTICE] ")
                if marker:
                    batch = self._batches.get(output)
                    suffix = marker + note
            if batch is None:
                return text
            if not authorized:
                return "[Knowledge no longer available to this request.]"
            rows, notice = batch
            if not rows:
                return text
            fresh, repeated = [], []
            leading = 0
            for rank, row in enumerate(rows, 1):
                reference = self._reference(row)
                if reference not in seen:
                    seen.add(reference)
                    fresh.append({**row, "reference": f"K{reference}"})
                    leading += int(rank <= 5)
                else:
                    repeated.append(f"{rank}→K{reference} ({row['score']:.2f})")
            low_gain = (
                low_gain + 1 if leading <= 1 and len(fresh) * 4 <= len(rows) else 0
            )
            lines = [format_context(fresh)] if fresh else []
            if repeated:
                lines.append(
                    f"{len(fresh)} new, {leading} in the first {min(5, len(rows))}. "
                    "References by rank: " + ", ".join(repeated)
                )
            if low_gain == 2:
                lines.append(
                    "Most leading passages have already been supplied. Answer from "
                    "available evidence if sufficient, or search for the specific missing fact."
                )
            if notice:
                lines.append(notice)
            return "\n".join(lines) + suffix

        # Older turns, summaries and unrelated tools cannot seed references.
        start = len(messages)
        for index in range(len(messages) - 1, -1, -1):
            msg = messages[index]
            if isinstance(msg, Message):
                if (
                    msg.role == "user"
                    and not msg._turn_continuation
                    and not msg._no_save
                ):
                    start = index
                    break
            elif (
                msg.get("role") == "user"
                and not msg.get("_turn_continuation")
                and not msg.get("_no_save")
            ):
                start = index
                break
        for index in range(start if authorized else 0, len(messages)):
            msg = messages[index]
            role = msg.role if isinstance(msg, Message) else msg.get("role")
            content = msg.content if isinstance(msg, Message) else msg.get("content")
            if role == "tool" and isinstance(content, str):
                updated = present(content)
                if updated == content:
                    continue
            elif role == "user" and isinstance(content, list):
                updated = list(content)
                for position, part in enumerate(content):
                    if isinstance(part, TextPart):
                        text = part.text if part._no_save else None
                    elif isinstance(part, dict) and part.get("_no_save"):
                        text = part.get("text")
                    else:
                        continue
                    if not isinstance(text, str) or not text.startswith(_AUTO_PREFIX):
                        continue
                    value = _AUTO_PREFIX + present(text[len(_AUTO_PREFIX) :])
                    updated[position] = (
                        part.model_copy(update={"text": value})
                        if isinstance(part, TextPart)
                        else {**part, "text": value}
                    )
            else:
                continue
            projected[index] = (
                msg.model_copy(update={"content": updated})
                if isinstance(msg, Message)
                else {**msg, "content": updated}
            )
        return projected
