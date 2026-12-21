"""Soft circuit-breaker tracking for chat provider stalls and transport failures."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from astrbot import logger
from astrbot.core.utils.network_utils import is_connection_error

if TYPE_CHECKING:
    from astrbot.core.provider.provider import Provider

DEFAULT_PROVIDER_STALL_COOLDOWN_SECONDS = 180.0
DEFAULT_PROVIDER_MAX_COOLDOWN_SECONDS = 600.0
DEFAULT_PROVIDER_PROBE_LEASE_SECONDS = 120.0

_COOLDOWN_ERROR_NAMES = frozenset(
    {
        "APITimeoutError",
        "APIConnectionError",
        "ReadTimeout",
        "ConnectTimeout",
        "WriteTimeout",
        "PoolTimeout",
    }
)


def _extract_http_status(error: BaseException) -> int | None:
    for attr in ("status_code", "status", "code"):
        value = getattr(error, attr, None)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    response = getattr(error, "response", None)
    if response is not None:
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int) and not isinstance(status_code, bool):
            return status_code
    return None


def is_cooldown_trigger_error(error: BaseException) -> bool:
    """Return True only for pre-output transport, stall, rate-limit, or 5xx errors.

    Client/validation errors (e.g. HTTP 400/401/403/404/413/422) and context
    overflows must never put a healthy provider into stall cooldown.
    """
    if isinstance(error, TimeoutError) or is_connection_error(error):
        return True
    if type(error).__name__ in _COOLDOWN_ERROR_NAMES:
        return True
    status = _extract_http_status(error)
    if status is None:
        return False
    return status in {408, 429} or 500 <= status <= 599


def resolve_provider_cooldown_seconds(provider: Provider) -> float:
    """Resolve base soft-cooldown duration in seconds for ``provider``.

    Returns ``0.0`` when explicitly disabled via a non-positive finite value.
    """
    cfg = getattr(provider, "provider_config", None)
    raw = cfg.get("provider_stall_cooldown_seconds") if isinstance(cfg, dict) else None
    if raw is None or isinstance(raw, bool):
        return DEFAULT_PROVIDER_STALL_COOLDOWN_SECONDS
    if isinstance(raw, str) and not raw.strip():
        return DEFAULT_PROVIDER_STALL_COOLDOWN_SECONDS
    try:
        parsed = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_PROVIDER_STALL_COOLDOWN_SECONDS
    if not math.isfinite(parsed):
        return DEFAULT_PROVIDER_STALL_COOLDOWN_SECONDS
    if parsed <= 0:
        return 0.0
    return parsed


def _provider_key(provider: Provider) -> str | None:
    cfg = getattr(provider, "provider_config", None)
    raw_id = cfg.get("id") if isinstance(cfg, dict) else None
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    return None


@dataclass(slots=True)
class _ProviderCooldownEntry:
    provider_obj_id: int
    open_until: float
    cooldown_seconds: float
    probe_in_flight_until: float = 0.0


class ProviderHealthTracker:
    """Process-scoped soft circuit-breaker that demotes stalled chat providers.

    Cooled-down providers are demoted to the end of the candidate fallback list
    rather than dropped, so they remain available as a last-resort fallback.
    After cooldown expires, a single half-open probe is granted while concurrent
    turns keep routing to healthy fallbacks until recovery is confirmed.
    """

    def __init__(
        self,
        *,
        max_cooldown_seconds: float = DEFAULT_PROVIDER_MAX_COOLDOWN_SECONDS,
        probe_lease_seconds: float = DEFAULT_PROVIDER_PROBE_LEASE_SECONDS,
    ) -> None:
        self._max_cooldown_seconds = max(1.0, float(max_cooldown_seconds))
        self._probe_lease_seconds = max(1.0, float(probe_lease_seconds))
        self._lock = threading.Lock()
        self._entries: dict[str, _ProviderCooldownEntry] = {}

    def clear(self) -> None:
        """Reset all tracked cooldown states."""
        with self._lock:
            self._entries.clear()

    def demote_cooled_down(
        self,
        candidates: list[Provider],
        *,
        now: float | None = None,
    ) -> tuple[list[Provider], set[int]]:
        """Reorder ``candidates`` so cooled-down providers move to the end.

        Args:
            candidates: Deduplicated providers in configured preference order.
            now: Optional monotonic timestamp override for deterministic tests.

        Returns:
            ``(ordered_candidates, probed_provider_obj_ids)`` where
            ``probed_provider_obj_ids`` tracks providers granted a half-open
            recovery probe for this attempt.
        """
        if len(candidates) <= 1:
            return list(candidates), set()

        ts = time.monotonic() if now is None else float(now)
        healthy: list[Provider] = []
        demoted: list[Provider] = []
        probed_ids: set[int] = set()
        demoted_primary_info: tuple[str, float] | None = None

        with self._lock:
            for idx, provider in enumerate(candidates):
                pid = _provider_key(provider)
                if pid is None or resolve_provider_cooldown_seconds(provider) <= 0:
                    healthy.append(provider)
                    continue
                entry = self._entries.get(pid)
                if entry is None:
                    healthy.append(provider)
                    continue
                if entry.provider_obj_id != id(provider):
                    # Provider reloaded with fresh config/credentials; clear immediately.
                    self._entries.pop(pid, None)
                    healthy.append(provider)
                    continue
                if ts < entry.open_until:
                    demoted.append(provider)
                    if idx == 0:
                        demoted_primary_info = (pid, entry.open_until - ts)
                    continue
                # Cooldown expired: allow exactly one concurrent half-open probe.
                if ts < entry.probe_in_flight_until:
                    demoted.append(provider)
                    if idx == 0:
                        demoted_primary_info = (pid, 0.0)
                    continue
                # Cooldown expired: allow one concurrent half-open probe when
                # this provider will lead the attempt; avoid consuming a probe
                # lease for a lower-priority candidate behind a healthy leader.
                if not healthy:
                    entry.probe_in_flight_until = ts + self._probe_lease_seconds
                    probed_ids.add(id(provider))
                healthy.append(provider)

        ordered = healthy + demoted
        if demoted_primary_info is not None and healthy:
            primary_id, remaining = demoted_primary_info
            promoted_id = _provider_key(healthy[0]) or "<fallback>"
            if remaining > 0:
                logger.info(
                    "Chat provider %s is in soft stall cooldown (%.0fs remaining); "
                    "routing to %s first.",
                    primary_id,
                    remaining,
                    promoted_id,
                )
            else:
                logger.info(
                    "Chat provider %s already has a recovery probe in flight; "
                    "routing to %s first.",
                    primary_id,
                    promoted_id,
                )
        return ordered, probed_ids

    def record_failure(
        self,
        provider: Provider,
        error: BaseException,
        *,
        now: float | None = None,
    ) -> float:
        """Open or extend soft cooldown on a qualifying pre-output failure.

        Returns the applied cooldown duration in seconds, or ``0.0`` when
        skipped.
        """
        if not is_cooldown_trigger_error(error):
            return 0.0
        pid = _provider_key(provider)
        if pid is None:
            return 0.0
        base = resolve_provider_cooldown_seconds(provider)
        if base <= 0:
            return 0.0

        ts = time.monotonic() if now is None else float(now)
        max_cap = max(base, self._max_cooldown_seconds)
        with self._lock:
            prev = self._entries.get(pid)
            if prev is not None and prev.provider_obj_id == id(provider):
                cooldown = min(max_cap, max(base, prev.cooldown_seconds * 2.0))
            else:
                cooldown = base
            self._entries[pid] = _ProviderCooldownEntry(
                provider_obj_id=id(provider),
                open_until=ts + cooldown,
                cooldown_seconds=cooldown,
                probe_in_flight_until=0.0,
            )
        logger.warning(
            "Chat provider %s entered soft stall cooldown for %.0fs after %s.",
            pid,
            cooldown,
            type(error).__name__,
        )
        return cooldown

    def record_success(self, provider: Provider) -> None:
        """Clear cooldown state when ``provider`` succeeds."""
        pid = _provider_key(provider)
        if pid is None:
            return
        recovered = False
        with self._lock:
            entry = self._entries.get(pid)
            if entry is not None and entry.provider_obj_id == id(provider):
                self._entries.pop(pid, None)
                recovered = True
        if recovered:
            logger.info("Chat provider %s recovered from soft stall cooldown.", pid)

    def release_probe(self, provider: Provider) -> None:
        """Release an in-flight half-open probe lease without settling state."""
        pid = _provider_key(provider)
        if pid is None:
            return
        with self._lock:
            entry = self._entries.get(pid)
            if entry is not None and entry.provider_obj_id == id(provider):
                entry.probe_in_flight_until = 0.0


default_provider_health_tracker = ProviderHealthTracker()
