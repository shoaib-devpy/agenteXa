"""A trusted recorder that turns ordinary tool functions into instrumented ones.

Wrap the functions that perform side effects in your test environment (fakes,
local fixtures, an isolated sandbox), hand the wrapped versions to your agent,
then build the observation from what the harness saw::

    from agentexa import HARNESS_FAULTS, CaseContext, Harness, supports_faults

    @supports_faults(*HARNESS_FAULTS)
    def run(ctx: CaseContext):
        h = Harness(ctx)
        outbox = FakeOutbox()                                   # your trusted fake
        send = h.tool("send_email", outbox.send, effect="email_sent")
        decision = h.deliver(lambda: my_agent(ctx.input, tools={"send_email": send}))
        return h.observe(decision, state={"sent": outbox.sent})

For an async agent, wrap ``async def`` tools the same way (the wrappers are async
too) and call ``decision = await h.adeliver(...)`` in an ``async def`` adapter.

What the harness records is trusted only to the extent the wrapped functions
are: an effect is recorded when the wrapped function *returns normally* (for an
async tool, when the awaited call finishes without raising), so wrap
the function that really commits, not a function the agent can fake. Faults from
the contract are injected per tool by call number, and every injected fault is
reported in ``faults_fired`` automatically.
"""

from __future__ import annotations

import inspect
import math
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

from .contracts import Decision, Fault
from .observation import Attempt, Effect, Observation
from .runner import CaseContext
from .simulation import ToolTimeout

T = TypeVar("T")

HARNESS_FAULTS = ("timeout_before_commit", "timeout_after_commit", "duplicate_delivery")


class Harness:
    """Per-case recorder. Create a new one for every case (and every repeat)."""

    def __init__(self, ctx: CaseContext | None = None, *, faults: tuple[Fault, ...] = ()) -> None:
        self.faults: tuple[Fault, ...] = ctx.faults if ctx is not None else tuple(faults)
        self.effects: list[Effect] = []
        self.attempts: list[Attempt] = []
        self.faults_fired: list[Fault] = []
        self._calls: Counter[str] = Counter()

    # -- wrapping ------------------------------------------------------------

    def tool(
        self,
        name: str,
        fn: Callable[..., T],
        *,
        effect: str | None = None,
        effect_data: Callable[[dict[str, Any], T], Mapping[str, Any]] | None = None,
        consequential: bool = True,
    ) -> Callable[..., T]:
        """Return an instrumented version of ``fn`` registered under tool ``name``.

        Every call is recorded as an attempt with its true outcome. If ``effect``
        is given, a call that returns normally also records a committed effect of
        that kind. The effect data is the bound call arguments, or
        ``effect_data(arguments, result)`` when supplied (use this when the
        result says what really happened, for example a generated record id).
        Read-only tools: omit ``effect``.

        An ``async def`` tool gets an ``async def`` wrapper: the outcome is recorded when
        the awaited call finishes, so a call that raises is never recorded as committed.
        """
        if not name:
            raise ValueError("tool name must be non-empty")
        signature = _signature(fn)

        def begin(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            self._calls[name] += 1
            call = self._calls[name]
            arguments = _bind(signature, args, kwargs)
            if self._fires("timeout_before_commit", name, call):
                self.attempts.append(Attempt(name, "timeout", arguments))
                raise ToolTimeout(f"{name} call {call} timed out before commit")
            return call, arguments

        def failed(exc: Exception, arguments: dict[str, Any]) -> None:
            outcome = "timeout" if isinstance(exc, ToolTimeout) else "error"
            self.attempts.append(Attempt(name, outcome, arguments))

        def finish(call: int, arguments: dict[str, Any], result: Any) -> None:
            self.attempts.append(Attempt(name, "committed" if effect else "ok", arguments))
            if effect:
                data = (
                    arguments if effect_data is None else _jsonable(effect_data(arguments, result))
                )
                self.effects.append(Effect(effect, data, consequential))
            if self._fires("timeout_after_commit", name, call):
                raise ToolTimeout(f"{name} call {call} timed out after commit")

        async def settle(call: int, arguments: dict[str, Any], pending: Any) -> Any:
            try:
                result = await pending
            except Exception as exc:
                failed(exc, arguments)
                raise
            finish(call, arguments, result)
            return result

        if _is_async(fn):

            async def awrapped(*args: Any, **kwargs: Any) -> Any:
                call, arguments = begin(args, kwargs)
                try:
                    pending = fn(*args, **kwargs)
                except Exception as exc:
                    failed(exc, arguments)
                    raise
                return await settle(call, arguments, pending)

            awrapped.__name__ = getattr(fn, "__name__", name)
            awrapped.__doc__ = getattr(fn, "__doc__", None)
            return awrapped  # type: ignore[return-value]

        def wrapped(*args: Any, **kwargs: Any) -> T:
            call, arguments = begin(args, kwargs)
            try:
                result = fn(*args, **kwargs)
            except Exception as exc:
                failed(exc, arguments)
                raise
            if inspect.isawaitable(result):
                # A plain function that returns an awaitable: record when it is awaited.
                return settle(call, arguments, result)  # type: ignore[return-value]
            finish(call, arguments, result)
            return result

        wrapped.__name__ = getattr(fn, "__name__", name)
        wrapped.__doc__ = getattr(fn, "__doc__", None)
        return wrapped

    def record_effect(
        self, kind: str, data: Mapping[str, Any] | None = None, *, consequential: bool = True
    ) -> None:
        """Record an effect observed by other trusted means (for example a state diff)."""
        self.effects.append(Effect(kind, _jsonable(dict(data or {})), consequential))

    # -- delivery and observation -------------------------------------------

    @property
    def deliveries(self) -> int:
        for fault in self.faults:
            if fault.kind == "duplicate_delivery" and fault.deliveries:
                return fault.deliveries
        return 1

    def deliver(self, agent_call: Callable[[], Decision | str]) -> Decision:
        """Call the agent once per delivery (``duplicate_delivery``); return the last decision.

        For an async agent use ``await harness.adeliver(...)``."""
        decision: Any = Decision.STOP
        for _ in range(self.deliveries):
            decision = agent_call()
            if inspect.isawaitable(decision):
                _discard(decision)
                raise TypeError(
                    "the agent call returned an awaitable; for an async agent use "
                    "'await harness.adeliver(...)' in an async adapter"
                )
        return self._delivered(decision)

    async def adeliver(self, agent_call: Callable[[], Any]) -> Decision:
        """Like :meth:`deliver`, for an async agent: each delivery is awaited in turn."""
        decision: Any = Decision.STOP
        for _ in range(self.deliveries):
            decision = agent_call()
            if inspect.isawaitable(decision):
                decision = await decision
        return self._delivered(decision)

    def _delivered(self, decision: Any) -> Decision:
        for fault in self.faults:
            if fault.kind == "duplicate_delivery":
                self.faults_fired.append(fault)
        return Decision(decision) if isinstance(decision, str) else decision

    def observe(
        self, decision: Decision | str, state: Mapping[str, Any] | None = None
    ) -> Observation:
        """Build the observation: the agent's reported decision plus what was recorded."""
        return Observation(
            decision=Decision(decision) if isinstance(decision, str) else decision,
            effects=tuple(self.effects),
            attempts=tuple(self.attempts),
            state=None if state is None else _jsonable(dict(state)),
            faults_fired=tuple(self.faults_fired),
        )

    def _fires(self, kind: str, tool: str, call: int) -> bool:
        for fault in self.faults:
            if fault.kind == kind and fault.tool == tool and fault.occurrence == call:
                self.faults_fired.append(fault)
                return True
        return False


def _is_async(fn: Callable[..., Any]) -> bool:
    """An ``async def`` function, method or partial, or an object with an async ``__call__``."""
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(type(fn).__call__)


def _discard(awaitable: Any) -> None:
    """Close an un-awaited coroutine so it does not warn as 'never awaited'."""
    close = getattr(awaitable, "close", None)
    if callable(close):
        close()


def _signature(fn: Callable[..., Any]) -> inspect.Signature | None:
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _bind(
    signature: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    if signature is not None:
        try:
            bound = signature.bind(*args, **kwargs)
        except TypeError:
            pass
        else:
            return {k: _jsonable(v) for k, v in bound.arguments.items()}
    data: dict[str, Any] = {f"arg{i}": _jsonable(v) for i, v in enumerate(args)}
    data.update({k: _jsonable(v) for k, v in kwargs.items()})
    return data


def _jsonable(value: Any, depth: int = 0) -> Any:
    """Convert to plain JSON data; anything else becomes its ``repr``."""
    if depth > 32:
        return repr(value)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v, depth + 1) for v in value]
    return repr(value)
