"""Report HTTP failures once, without including request or exception payloads."""

import time
from uuid import uuid4

from starlette.requests import ClientDisconnect
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from astrbot.core import logger
from astrbot.dashboard.responses import error


class DashboardHTTPDiagnostics:
    """Observe transport messages without polling or consuming the request body."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        started = time.monotonic()
        disconnected = False
        response_status = None

        async def read() -> Message:
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def write(message: Message) -> None:
            nonlocal response_status
            if message["type"] == "http.response.start":
                response_status = message["status"]
            await send(message)

        try:
            await self.app(scope, read, write)
            if response_status is None:
                raise RuntimeError("No response returned.")
        except Exception as exc:
            # Starlette's outer error handler has already attempted its 500.
            # Returning here lets Hypercorn close incomplete response streams.
            no_response = type(exc) is RuntimeError and exc.args == (
                "No response returned.",
            )
            client_gone = isinstance(exc, ClientDisconnect) or (
                disconnected and no_response
            )
            log = logger.debug if client_gone else logger.error
            route = getattr(scope.get("route"), "path", "unmatched")
            log(
                "Dashboard request=%s route=%s status=%s disconnected=%s error=%s elapsed_ms=%.1f",
                uuid4().hex[:12],
                route,
                response_status,
                disconnected or isinstance(exc, ClientDisconnect),
                "no_response" if no_response else type(exc).__name__,
                (time.monotonic() - started) * 1000,
            )
            if response_status is None and not disconnected and not client_gone:
                await JSONResponse(error("Internal server error"), 500)(
                    scope, receive, send
                )
