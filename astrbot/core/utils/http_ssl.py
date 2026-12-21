import logging
import ssl
import sys
import threading
from typing import Any

import aiohttp

from astrbot.utils.http_ssl_common import (
    build_ssl_context_with_certifi as _build_ssl_context,
)

logger = logging.getLogger("astrbot")

_SHARED_TLS_CONTEXT: ssl.SSLContext | None = None
_SHARED_TLS_CONTEXT_LOCK = threading.Lock()


def build_ssl_context_with_certifi() -> ssl.SSLContext:
    """Build an SSL context from system trust store and add certifi CAs."""
    global _SHARED_TLS_CONTEXT

    if _SHARED_TLS_CONTEXT is not None:
        return _SHARED_TLS_CONTEXT

    with _SHARED_TLS_CONTEXT_LOCK:
        if _SHARED_TLS_CONTEXT is not None:
            return _SHARED_TLS_CONTEXT

        _SHARED_TLS_CONTEXT = _build_ssl_context(log_obj=logger)
        return _SHARED_TLS_CONTEXT


def default_happy_eyeballs_delay() -> float | None:
    """Return an OS-safe ``happy_eyeballs_delay`` value for ``aiohttp.TCPConnector``.

    On Windows, ``aiohappyeyeballs`` cancels losing staggered connect attempts
    by calling synchronous ``socket.close()`` on the event-loop thread, which
    can stall the entire loop for tens of seconds under WFP/proxy/TUN drivers.
    Returning ``None`` disables parallel staggered attempts while preserving
    normal sequential address fallback.
    """
    return None if sys.platform == "win32" else 0.25


def build_tls_connector(**kwargs: Any) -> aiohttp.TCPConnector:
    """Build an ``aiohttp.TCPConnector`` with shared certifi+OS TLS and OS-safe Happy Eyeballs."""
    if "ssl" not in kwargs and "ssl_context" not in kwargs:
        kwargs["ssl"] = build_ssl_context_with_certifi()
    if sys.platform == "win32":
        kwargs.setdefault("happy_eyeballs_delay", None)
    return aiohttp.TCPConnector(**kwargs)
