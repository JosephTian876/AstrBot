"""Read historical turn totals alongside the request-level chat ledger."""

from dataclasses import dataclass

from sqlalchemy import Row, literal, union_all
from sqlmodel import func, select

from astrbot.core.provider.cache_health import (
    evaluate_channel_cache_health,
    summarize_channels_cache_health,
)

from .po import ChatRequestStat, ProviderStat

__all__ = [
    "RequestReceipts",
    "chat_usage",
    "evaluate_channel_cache_health",
    "summarize_channels_cache_health",
]

# Native turns stopped writing ProviderStat when the request ledger was added.
# Historical rows retain their original per-turn measurements.
chat_usage = union_all(
    select(
        ChatRequestStat.created_at,
        ChatRequestStat.umo,
        ChatRequestStat.conversation_id,
        ChatRequestStat.plugin_id,
        ChatRequestStat.provider_id,
        ChatRequestStat.provider_model,
        ChatRequestStat.token_input_other,
        ChatRequestStat.token_input_cached,
        ChatRequestStat.token_output,
        ChatRequestStat.status,
        ChatRequestStat.duration,
        ChatRequestStat.time_to_first_token,
        ChatRequestStat.time_to_first_chunk,
        ChatRequestStat.usage_source,
        ChatRequestStat.token_input_reported,
        ChatRequestStat.token_output_reported,
        ChatRequestStat.token_output_estimated,
        ChatRequestStat.token_cache_creation,
        ChatRequestStat.wire_profile,
        literal(True).label("is_request"),
    ),
    select(
        ProviderStat.created_at,
        ProviderStat.umo,
        ProviderStat.conversation_id,
        literal(None).label("plugin_id"),
        ProviderStat.provider_id,
        ProviderStat.provider_model,
        ProviderStat.token_input_other,
        ProviderStat.token_input_cached,
        ProviderStat.token_output,
        ProviderStat.status,
        (ProviderStat.end_time - ProviderStat.start_time).label("duration"),
        func.nullif(ProviderStat.time_to_first_token, 0).label("time_to_first_token"),
        literal(None).label("time_to_first_chunk"),
        literal(None).label("usage_source"),
        literal(None).label("token_input_reported"),
        literal(None).label("token_output_reported"),
        literal(None).label("token_output_estimated"),
        literal(None).label("token_cache_creation"),
        literal(None).label("wire_profile"),
        literal(False).label("is_request"),
    ).where(ProviderStat.agent_type == "internal"),
).subquery("chat_usage")


@dataclass(slots=True)
class RequestReceipts:
    """Measurements for completed upstream attempts in a selected time range."""

    requests: int = 0
    covered: int = 0
    hits: int = 0
    covered_input: int = 0
    cached: int = 0
    writes: int | None = None
    reported_output: int | None = None
    estimated_output: int | None = None
    first_chunk_seconds: float = 0
    first_chunk_count: int = 0
    visible_seconds: float = 0
    visible_count: int = 0

    def add(self, record: Row) -> None:
        """Accumulate one completed request, keeping older unknowns out of ratios.

        Args:
            record: Row from the combined chat usage query.
        """
        self.requests += 1
        if record.usage_source is None:
            return
        inputs = record.token_input_reported
        read = record.token_input_cached
        if inputs is not None and read is not None and 0 <= read <= inputs:
            self.covered += 1
            self.hits += int(read > 0)
            self.covered_input += inputs
            self.cached += read
        if record.token_cache_creation is not None:
            self.writes = (self.writes or 0) + record.token_cache_creation
        if record.token_output_reported is not None:
            self.reported_output = (
                self.reported_output or 0
            ) + record.token_output_reported
        if record.token_output_estimated is not None:
            self.estimated_output = (
                self.estimated_output or 0
            ) + record.token_output_estimated
        if record.time_to_first_chunk is not None:
            self.first_chunk_seconds += record.time_to_first_chunk
            self.first_chunk_count += 1
        if record.time_to_first_token is not None:
            self.visible_seconds += record.time_to_first_token
            self.visible_count += 1

    def to_dict(self) -> dict[str, int | float | None]:
        """Return cache ratios and timing means with explicit measurement coverage.

        Returns:
            Null for unavailable measurements, including ratios with no denominator.
        """
        return {
            "requests": self.requests,
            "covered": self.covered,
            "hits": self.hits,
            "covered_input": self.covered_input if self.covered else None,
            "cached": self.cached if self.covered else None,
            "writes": self.writes,
            "request_hit_rate": self.hits / self.covered if self.covered else None,
            "input_hit_rate": self.cached / self.covered_input
            if self.covered_input
            else None,
            "reported_output": self.reported_output,
            "estimated_output": self.estimated_output,
            "first_chunk_ms": self.first_chunk_seconds * 1000 / self.first_chunk_count
            if self.first_chunk_count
            else None,
            "first_visible_ms": self.visible_seconds * 1000 / self.visible_count
            if self.visible_count
            else None,
        }
