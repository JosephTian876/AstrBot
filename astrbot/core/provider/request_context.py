"""Request attribution shared by a runner and its upstream attempts."""

from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps
from inspect import isasyncgenfunction
from time import monotonic

from astrbot.core.utils.event_id import new_event_id


@dataclass(slots=True)
class RequestBudget:
    """A single provider's allowance across retry layers for one logical call."""

    limit: int | None = None
    used: int = 0
    deadline: float | None = None
    compat_retries_granted: int = 0

    @property
    def exhausted(self) -> bool:
        """Whether another attempt would exceed the time or attempt limit."""
        return (self.limit is not None and self.used >= self.limit) or (
            self.deadline is not None and monotonic() >= self.deadline
        )

    def grant_compat_retry(self, *, max_bonus: int = 2) -> bool:
        """Compensate one deterministic protocol-compatibility downgrade attempt.

        Stripping an optional cache hint rejected by an upstream relay or
        falling back from an unsupported explicit cache handle must not be
        blocked by a tight transport retry budget (e.g.
        ``request_max_retries=1``) or consume transport retries. Bounded by
        ``max_bonus`` to guard against runaway loops.
        """
        if self.limit is None or self.compat_retries_granted >= max_bonus:
            return False
        self.limit += 1
        self.compat_retries_granted += 1
        return True


@dataclass(slots=True)
class RequestAttribution:
    """One invocation, with the actual upstream route resolved at send time."""

    provider_id: str
    model: str
    request_id: str = field(default_factory=new_event_id)
    attempt_id: str | None = None
    candidate_tools: int | None = None
    sent_tools: int | None = None
    budget: RequestBudget = field(default_factory=RequestBudget)


current_request: ContextVar[RequestAttribution | None] = ContextVar(
    "provider_request_attribution", default=None
)


def share_chat_budget(method):
    """Keep direct adapter calls on one budget across credential and payload retries.

    Args:
        method: A chat coroutine or asynchronous generator on a provider.

    Returns:
        An adapter preserving the runner's request scope or creating a fresh one.
    """

    def scope(provider):
        provider_id = getattr(provider, "provider_config", {}).get("id") or "default"
        current = current_request.get()
        if current is not None and current.provider_id == provider_id:
            return current
        return RequestAttribution(provider_id, "")

    @wraps(method)
    async def response(self, *args, **kwargs):
        token = current_request.set(scope(self))
        try:
            return await method(self, *args, **kwargs)
        finally:
            current_request.reset(token)

    @wraps(method)
    async def stream(self, *args, **kwargs):
        attribution = scope(self)
        async with aclosing(method(self, *args, **kwargs)) as chunks:
            while True:
                token = current_request.set(attribution)
                try:
                    chunk = await anext(chunks)
                except StopAsyncIteration:
                    return
                finally:
                    # A stream consumer can issue another independent chat.
                    current_request.reset(token)
                yield chunk

    return stream if isasyncgenfunction(method) else response
