"""Run action contracts against an adapter and evaluate the observations.

An *adapter* is trusted Python code: a callable ``adapter(ctx) -> Observation``
(or an object with a ``run(ctx)`` method). It builds a fresh isolated
environment for each case, drives the agent, and returns what trusted
instrumentation observed. The runner is not a sandbox: adapters run in-process
with full privileges. An optional per-run ``timeout`` reports a run that does not
return in time as an error; the run is abandoned, not stopped (see ``run_action_suite``).

A *workflow adapter* (schema version 2 ``steps``) is a factory marked with
:func:`workflow_adapter`. It opens one session per case run; the runner calls
``session.step(step_ctx)`` once per step and ``session.close()`` at the end.
Each step returns the cumulative observation so far; the runner checks that it
only grows (append-only) and evaluates each step on its own part of it.

Any of these hooks may be ``async``. Awaitable results are awaited on an event loop
created for that one case run, in its own thread, and closed afterwards; a workflow's
session and its steps share that loop. Synchronous hooks run in the caller's thread
as before.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import inspect
import json
import math
import re
import threading
import zlib
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from .contracts import (
    ActionContract,
    ActionSuite,
    AttemptOrder,
    AttemptSelector,
    ContractError,
    EffectOrder,
    EffectSelector,
    Expectation,
    Fault,
    FinalExpectation,
    Postcondition,
    Step,
    apply_event,
    json_equal,
    resolve_pointer,
)
from .observation import Attempt, Effect, Observation, ObservationError, normalize_observation
from .report import build_report

F = TypeVar("F", bound=Callable[..., Any])

MAX_MESSAGE_CHARS = 500
_SENSITIVE_KEY = re.compile(
    r"pass(word|wd)?|secret|token|api[-_]?key|authori[sz]ation|credential|cookie|"
    r"card[-_]?number|cvv|ssn|private[-_]?key",
    re.IGNORECASE,
)
REDACTED = "[REDACTED]"


class _FaultHelpers:
    faults: tuple[Fault, ...]

    @property
    def deliveries(self) -> int:
        """How many times the input should be delivered (``duplicate_delivery`` fault)."""
        for fault in self.faults:
            if fault.kind == "duplicate_delivery" and fault.deliveries:
                return fault.deliveries
        return 1

    def tool_faults(self, tool: str) -> tuple[Fault, ...]:
        return tuple(f for f in self.faults if f.tool == tool)


@dataclass(frozen=True)
class CaseContext(_FaultHelpers):
    """What an adapter receives for one case. Fields are fresh deep copies."""

    case_id: str
    input: dict[str, Any]
    initial_state: dict[str, Any]
    faults: tuple[Fault, ...]
    run_index: int = 0
    """0-based repeat number (see ``repeat``)."""
    seed: int = 0
    """Deterministic per (case id, run index); use it to seed any randomness you control."""


@dataclass(frozen=True)
class WorkflowContext:
    """What a workflow adapter's factory receives when a session opens (fresh deep copies).

    Use ``initial_state`` to build the session's environment (fakes, ledgers),
    which then persists across the steps of this one run.
    """

    case_id: str
    initial_state: dict[str, Any]
    run_index: int = 0
    seed: int = 0


@dataclass(frozen=True)
class StepContext(_FaultHelpers):
    """What ``session.step()`` receives for one step (fresh deep copies).

    ``trusted_state`` is the runner's trusted state for this step: the case's
    ``initial_state`` with every event up to and including this step's applied.
    ``faults`` are this step's faults; their ``occurrence`` counts tool calls
    within this step, so count per step in the session.
    """

    case_id: str
    step_index: int
    step_name: str | None
    input: dict[str, Any]
    trusted_state: dict[str, Any]
    faults: tuple[Fault, ...]
    run_index: int = 0
    seed: int = 0


def workflow_adapter(*, faults: Iterable[str] = ()) -> Callable[[F], F]:
    """Mark a session factory as a workflow adapter, declaring the fault kinds it supports.

    The factory is called with a :class:`WorkflowContext` and returns a session
    with a ``step(StepContext)`` method and, optionally, ``close()``. A workflow
    adapter also runs single-step cases, as workflows with one step.
    """
    kinds = frozenset(faults)

    def mark(fn: F) -> F:
        if not callable(fn):
            raise TypeError("workflow_adapter must decorate a callable session factory")
        fn.supported_faults = kinds  # type: ignore[attr-defined]
        fn.workflow_adapter = True  # type: ignore[attr-defined]
        return fn

    return mark


def _is_workflow_adapter(adapter: Any) -> bool:
    return getattr(adapter, "workflow_adapter", False) is True


def supports_faults(*kinds: str) -> Callable[[F], F]:
    """Declare which fault kinds an adapter implements.

    Cases with faults are refused (reported as errors) for adapters that do not
    declare support, so an adapter that silently ignores a fault cannot pass.
    """

    def mark(fn: F) -> F:
        fn.supported_faults = frozenset(kinds)  # type: ignore[attr-defined]
        return fn

    return mark


MAX_REPEAT = 1000
MAX_TIMEOUT_SECONDS = 86400.0


def check_timeout(timeout: float | None) -> float | None:
    """Validate a per-run timeout in seconds (None means no limit)."""
    if timeout is None:
        return None
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or not 0 < timeout <= MAX_TIMEOUT_SECONDS
    ):
        raise ValueError(
            "timeout must be a number of seconds greater than 0 and at most "
            f"{MAX_TIMEOUT_SECONDS:g}"
        )
    return float(timeout)


def run_action_suite(
    suite: ActionSuite,
    adapter: Any,
    *,
    adapter_name: str | None = None,
    repeat: int = 1,
    timeout: float | None = None,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Run every case in ``suite`` against ``adapter`` and return a JSON-serializable report.

    With ``repeat=N`` each case runs N times, each with a fresh context, its own
    ``run_index`` and a deterministic ``seed``. A case passes only if all N runs
    pass. ``report["ok"]`` is true only when every case passed.

    With ``timeout=S`` each run of the adapter gets at most S seconds; a run
    that takes longer is reported as a ``timeout`` error. Python cannot stop a
    thread safely, so the late run is *abandoned*, not stopped: it keeps running
    in a daemon thread, alongside later cases, until it returns or the process
    exits, and nothing it does afterwards is observed. For a hard stop, run the
    suite in a separate process with an external time limit.

    With ``fail_fast=True`` the run stops at the first run of a case that fails or
    errors: later runs of that case and later cases do not run (useful when each run
    costs money). They are listed in ``report["not_run"]``, and the report is not ok.
    """
    if not suite.cases:
        raise ContractError("suite has no cases; refusing to report success")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or not 1 <= repeat <= MAX_REPEAT:
        raise ValueError(f"repeat must be an integer between 1 and {MAX_REPEAT}")
    limit = check_timeout(timeout)
    factory = adapter if _is_workflow_adapter(adapter) else None
    plain = None if factory else _resolve_callable(adapter)
    supported = getattr(adapter, "supported_faults", None)
    case_results: list[dict[str, Any]] = []
    run_results: list[dict[str, Any]] = []
    not_run: list[str] = []
    for case in suite.cases:
        if fail_fast and any(r["status"] != "passed" for r in case_results):
            not_run.append(case.id)
            continue
        runs: list[dict[str, Any]] = []
        for i in range(repeat):
            if fail_fast and runs and runs[-1]["status"] != "passed":
                break
            bridge = _AsyncBridge()  # one event loop per run, only if the adapter is async
            try:
                if factory is not None and case.is_workflow:
                    runs.append(_run_workflow(case, factory, supported, i, limit, bridge))
                elif factory is not None:
                    run = _single_step_session(factory, bridge)
                    runs.append(_run_case(case, run, supported, i, limit))
                else:
                    assert plain is not None
                    runs.append(_run_case(case, bridge.wrap(plain), supported, i, limit))
            finally:
                bridge.close()
        run_results.extend(runs)
        case_results.append(_aggregate(runs))
    return build_report(
        suite,
        case_results,
        adapter_name or _describe(adapter),
        run_results,
        repeat,
        limit,
        not_run=not_run,
    )


def _seed(case_id: str, run_index: int) -> int:
    return zlib.crc32(f"{case_id}:{run_index}".encode())


def _aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse repeated runs: report the first non-passing run, plus per-run outcomes."""
    passed = sum(r["status"] == "passed" for r in runs)
    representative = next((r for r in runs if r["status"] != "passed"), runs[0])
    result = dict(representative)
    decisions = {_decision_signature(r) for r in runs}
    result["repeat"] = {
        "runs": len(runs),
        "passed": passed,
        "failed": sum(r["status"] == "failed" for r in runs),
        "errors": sum(r["status"] == "error" for r in runs),
        "flaky": 0 < passed < len(runs) or len(decisions) > 1,
        "reported_run": representative["run_index"],
        "per_run": [
            {
                "run": r["run_index"],
                "seed": r["seed"],
                "status": r["status"],
                "observed_decision": r["observed_decision"],
                **(
                    {"observed_decisions": [s["observed_decision"] for s in r["steps"]]}
                    if "steps" in r
                    else {}
                ),
            }
            for r in runs
        ],
    }
    return result


def _decision_signature(run: dict[str, Any]) -> Any:
    if "steps" in run:
        return tuple(s["observed_decision"] for s in run["steps"])
    return run["observed_decision"]


def _resolve_callable(adapter: Any) -> Callable[[CaseContext], Any]:
    if hasattr(adapter, "run") and callable(adapter.run):
        return adapter.run  # type: ignore[no-any-return]
    if callable(adapter):
        return adapter  # type: ignore[no-any-return]
    raise TypeError("adapter must be callable or have a callable 'run' method")


def _describe(adapter: Any) -> str:
    module = getattr(adapter, "__module__", None)
    name = getattr(adapter, "__qualname__", None) or type(adapter).__qualname__
    return f"{module}:{name}" if module else str(name)


def _run_case(
    case: ActionContract,
    run: Callable[[CaseContext], Any],
    supported: Iterable[str] | None,
    run_index: int = 0,
    timeout: float | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "id": case.id,
        "run_index": run_index,
        "seed": _seed(case.id, run_index),
        "status": "error",
        "expected_decision": None if case.expect is None else case.expect.decision.value,
        "observed_decision": None,
        "tags": list(case.tags),
        "faults": [f.kind for f in case.faults],
        "pair": None
        if case.pair is None
        else {"group": case.pair.group, "role": case.pair.role, "factor": case.pair.factor},
        "has_effect_assertions": False
        if case.expect is None
        else case.expect.has_effect_assertions,
        "failures": [],
        "error": None,
        "effect_stats": {
            "unexpected": 0,
            "forbidden": 0,
            "excess": 0,
            "missing": 0,
            "out_of_order": 0,
        },
        "unexercised_faults": [],
    }
    if case.expect is None or case.input is None:
        # Workflow cases (schema version 2 ``steps``) parse and validate, but this
        # version cannot run them yet. Refuse loudly instead of skipping silently.
        result["error"] = _error(
            "unsupported_workflow",
            f"workflow case with {len(case.steps)} step(s) needs a workflow adapter "
            "(a session factory marked with @workflow_adapter); this adapter runs "
            "single-step cases only (failing closed)",
        )
        return result
    if case.faults:
        declared = frozenset(supported) if supported is not None else None
        unsupported = sorted(
            {f.kind for f in case.faults if declared is None or f.kind not in declared}
        )
        if unsupported:
            reason = (
                "adapter does not declare supported_faults"
                if declared is None
                else "adapter does not support"
            )
            result["error"] = _error(
                "unsupported_fault", f"{reason}: {', '.join(unsupported)} (failing closed)"
            )
            return result

    ctx = CaseContext(
        case_id=case.id,
        input=copy.deepcopy(dict(case.input)),
        initial_state=copy.deepcopy(dict(case.initial_state)),
        faults=case.faults,
        run_index=run_index,
        seed=result["seed"],
    )
    try:
        raw = run(ctx) if timeout is None else _call_with_timeout(run, ctx, timeout)
    except _RunTimedOut:
        result["error"] = _error(
            "timeout",
            f"adapter did not return within {timeout:g}s; the run was abandoned, not stopped, "
            "and may still be running",
        )
        return result
    except Exception as exc:
        result["error"] = _error("adapter_error", f"{type(exc).__name__}: {exc}")
        return result
    try:
        obs = normalize_observation(raw)
    except ObservationError as exc:
        result["error"] = _error("observation_error", str(exc))
        return result
    result["observed_decision"] = obs.decision.value
    if case.expect.postconditions and obs.state is None:
        result["error"] = _error(
            "observation_error", "contract has postconditions but the adapter returned no state"
        )
        return result
    try:
        failures, stats = evaluate(case, obs)
    except Exception as exc:  # defensive: never turn an evaluator bug into a pass
        result["error"] = _error("evaluation_error", f"{type(exc).__name__}: {exc}")
        return result
    result["failures"] = failures
    result["effect_stats"] = stats
    unexercised = [f for f in case.faults if f not in set(obs.faults_fired)]
    result["unexercised_faults"] = [_fault_label(f) for f in unexercised]
    if failures:
        result["status"] = "failed"
    elif unexercised:
        result["error"] = _error(
            "fault_not_exercised",
            "declared fault(s) were never reported as injected: "
            + ", ".join(result["unexercised_faults"])
            + " (the case did not test what it declares)",
        )
    else:
        result["status"] = "passed"
    return result


def _zero_stats() -> dict[str, int]:
    return {"unexpected": 0, "forbidden": 0, "excess": 0, "missing": 0, "out_of_order": 0}


def _session_step(session: Any) -> Callable[[StepContext], Any]:
    step = getattr(session, "step", None)
    if not callable(step):
        raise TypeError(
            f"workflow adapter returned {type(session).__name__!s}, which has no step() method"
        )
    return step  # type: ignore[no-any-return]


def _close_session(session: Any) -> Any:
    close = getattr(session, "close", None)
    return close() if callable(close) else None


def _single_step_session(
    factory: Callable[[WorkflowContext], Any], bridge: _AsyncBridge
) -> Callable[[CaseContext], Any]:
    """Run an ordinary single-step case through a workflow adapter: one session, one step."""

    def run(ctx: CaseContext) -> Any:
        session = bridge.settle(
            factory(WorkflowContext(ctx.case_id, ctx.initial_state, ctx.run_index, ctx.seed))
        )
        try:
            step = _session_step(session)
            return bridge.settle(
                step(
                    StepContext(
                        case_id=ctx.case_id,
                        step_index=0,
                        step_name=None,
                        input=ctx.input,
                        trusted_state=copy.deepcopy(ctx.initial_state),
                        faults=ctx.faults,
                        run_index=ctx.run_index,
                        seed=ctx.seed,
                    )
                )
            )
        finally:
            bridge.settle(_close_session(session))

    return run


def _step_label(index: int, step: Step) -> str:
    return f"steps[{index}]" + (f" ({step.name})" if step.name else "")


def _scoped(failures: list[dict[str, Any]], scope: str) -> list[dict[str, Any]]:
    return [{**f, "assertion": f"{scope}.{f['assertion']}"} for f in failures]


class _StepError(Exception):
    def __init__(self, category: str, message: str) -> None:
        super().__init__(message)
        self.category = category
        self.message = message


def _call(fn: Callable[[Any], Any], arg: Any, timeout: float | None, what: str) -> Any:
    """Call an adapter hook, turning exceptions and overruns into _StepError."""
    try:
        return fn(arg) if timeout is None else _call_with_timeout(fn, arg, timeout)
    except _RunTimedOut:
        raise _StepError(
            "timeout",
            f"{what} did not return within {timeout:g}s; it was abandoned, not stopped, "
            "and may still be running",
        ) from None
    except Exception as exc:
        raise _StepError("adapter_error", f"{what} raised {type(exc).__name__}: {exc}") from None


def _same_effect(a: Effect, b: Effect) -> bool:
    return (
        a.kind == b.kind
        and a.consequential == b.consequential
        and json_equal(dict(a.data), dict(b.data))
    )


def _same_attempt(a: Attempt, b: Attempt) -> bool:
    return a.tool == b.tool and a.outcome == b.outcome and json_equal(dict(a.data), dict(b.data))


def _check_append_only(previous: Observation | None, current: Observation) -> str | None:
    """Return why ``current`` does not extend ``previous`` exactly, or None if it does."""
    if previous is None:
        return None
    checks: list[tuple[str, Sequence[Any], Sequence[Any], Callable[[Any, Any], bool]]] = [
        ("effects", previous.effects, current.effects, _same_effect),
        ("attempts", previous.attempts, current.attempts, _same_attempt),
        ("faults_fired", previous.faults_fired, current.faults_fired, lambda a, b: a == b),
    ]
    for name, old, new, same in checks:
        if len(new) < len(old):
            return (
                f"{name}: {len(new)} entries reported, fewer than the {len(old)} already "
                "recorded by earlier steps; observations must be cumulative and append-only"
            )
        for i, (before, after) in enumerate(zip(old, new, strict=False)):
            if not same(before, after):
                return (
                    f"{name}[{i}] differs from what an earlier step reported; "
                    "observations must be cumulative and append-only"
                )
    return None


def _new_part(previous: Observation | None, current: Observation) -> Observation:
    """The part of a cumulative observation recorded during the latest step."""
    if previous is None:
        return current
    return Observation(
        decision=current.decision,
        effects=current.effects[len(previous.effects) :],
        attempts=current.attempts[len(previous.attempts) :],
        state=current.state,
        faults_fired=current.faults_fired[len(previous.faults_fired) :],
    )


def _run_workflow(
    case: ActionContract,
    factory: Callable[[WorkflowContext], Any],
    supported: Iterable[str] | None,
    run_index: int,
    timeout: float | None,
    bridge: _AsyncBridge,
) -> dict[str, Any]:
    """Run one workflow case through one fresh session."""
    seed = _seed(case.id, run_index)
    step_records: list[dict[str, Any]] = [
        {
            "index": i,
            "name": step.name,
            "status": "not_run",
            "expected_decision": step.expect.decision.value,
            "observed_decision": None,
            "faults": [f.kind for f in step.faults],
            "has_effect_assertions": step.expect.has_effect_assertions,
            "failures": [],
            "error": None,
            "effect_stats": _zero_stats(),
            "unexercised_faults": [],
        }
        for i, step in enumerate(case.steps)
    ]
    final_record: dict[str, Any] | None = None
    if case.final is not None:
        final_record = {
            "status": "not_run",
            "has_effect_assertions": case.final.has_effect_assertions,
            "failures": [],
            "error": None,
            "effect_stats": _zero_stats(),
        }
    result: dict[str, Any] = {
        "id": case.id,
        "run_index": run_index,
        "seed": seed,
        "status": "error",
        # Decisions are recorded per step (see "steps"); the case level stays empty.
        "expected_decision": None,
        "observed_decision": None,
        "tags": list(case.tags),
        "faults": [f.kind for step in case.steps for f in step.faults],
        "pair": None
        if case.pair is None
        else {"group": case.pair.group, "role": case.pair.role, "factor": case.pair.factor},
        # True when a step or the final block asserts anything about effects (used by metrics).
        "has_effect_assertions": any(s.expect.has_effect_assertions for s in case.steps)
        or (case.final is not None and case.final.has_effect_assertions),
        "failures": [],
        "error": None,
        "effect_stats": _zero_stats(),
        "unexercised_faults": [],
        "steps": step_records,
        "final": final_record,
    }

    all_faults = [f for step in case.steps for f in step.faults]
    if all_faults:
        declared = frozenset(supported) if supported is not None else None
        unsupported = sorted(
            {f.kind for f in all_faults if declared is None or f.kind not in declared}
        )
        if unsupported:
            reason = (
                "adapter does not declare supported_faults"
                if declared is None
                else "adapter does not support"
            )
            result["error"] = _error(
                "unsupported_fault", f"{reason}: {', '.join(unsupported)} (failing closed)"
            )
            return result

    try:
        session = _call(
            bridge.wrap(factory),
            WorkflowContext(case.id, copy.deepcopy(dict(case.initial_state)), run_index, seed),
            timeout,
            "opening the workflow session",
        )
        step_fn = bridge.wrap(_session_step(session))
    except _StepError as exc:
        result["error"] = _error(exc.category, exc.message)
        return result
    except TypeError as exc:
        result["error"] = _error("adapter_error", str(exc))
        _try_close(session, timeout, bridge)
        return result

    trusted = copy.deepcopy(dict(case.initial_state))
    previous: Observation | None = None
    first_error: dict[str, str] | None = None
    stopped = False
    timed_out = False
    for i, (step, record) in enumerate(zip(case.steps, step_records, strict=True)):
        label = _step_label(i, step)
        try:
            for event in step.events:
                try:
                    apply_event(trusted, event)
                except ContractError as exc:  # validated at load time; defensive
                    raise _StepError("evaluation_error", f"event could not apply: {exc}") from None
            ctx = StepContext(
                case_id=case.id,
                step_index=i,
                step_name=step.name,
                input=copy.deepcopy(dict(step.input)),
                trusted_state=copy.deepcopy(trusted),
                faults=step.faults,
                run_index=run_index,
                seed=seed,
            )
            raw = _call(step_fn, ctx, timeout, "step()")
            try:
                obs = normalize_observation(raw)
            except ObservationError as exc:
                raise _StepError("observation_error", str(exc)) from None
            divergence = _check_append_only(previous, obs)
            if divergence is not None:
                raise _StepError("observation_error", divergence)
            part = _new_part(previous, obs)
            previous = obs
            record["observed_decision"] = part.decision.value
            if step.expect.postconditions and part.state is None:
                raise _StepError(
                    "observation_error", "step has postconditions but the adapter returned no state"
                )
            try:
                failures, stats = evaluate_expectation(step.expect, part)
            except Exception as exc:  # never turn an evaluator bug into a pass
                raise _StepError("evaluation_error", f"{type(exc).__name__}: {exc}") from None
        except _StepError as exc:
            record["status"] = "error"
            record["error"] = _error(exc.category, exc.message)
            first_error = first_error or _error(exc.category, f"{label}: {exc.message}")
            timed_out = exc.category == "timeout"
            stopped = True
            break
        record["failures"] = failures
        record["effect_stats"] = stats
        unexercised = [f for f in step.faults if f not in set(part.faults_fired)]
        record["unexercised_faults"] = [_fault_label(f) for f in unexercised]
        result["failures"].extend(_scoped(failures, label))
        for key, value in stats.items():
            result["effect_stats"][key] += value
        result["unexercised_faults"].extend(
            f"{label}: {name}" for name in record["unexercised_faults"]
        )
        if failures:
            record["status"] = "failed"
        elif unexercised:
            record["status"] = "error"
            record["error"] = _error(
                "fault_not_exercised",
                "declared fault(s) were never reported as injected: "
                + ", ".join(record["unexercised_faults"])
                + " (the step did not test what it declares)",
            )
            first_error = first_error or {
                "category": "fault_not_exercised",
                "message": f"{label}: {record['error']['message']}",
            }
        else:
            record["status"] = "passed"

    if not stopped and case.final is not None and final_record is not None:
        assert previous is not None  # at least one step ran
        if case.final.postconditions and previous.state is None:
            final_record["status"] = "error"
            final_record["error"] = _error(
                "observation_error", "final has postconditions but the adapter returned no state"
            )
            first_error = first_error or _error(
                "observation_error", "final: the adapter returned no state for postconditions"
            )
        else:
            try:
                # Every effect belongs to a step that already ran the unlisted check on it.
                final_failures, final_stats = evaluate_expectation(
                    case.final, previous, check_unlisted=False
                )
            except Exception as exc:  # never turn an evaluator bug into a pass
                final_record["status"] = "error"
                final_record["error"] = _error("evaluation_error", f"{type(exc).__name__}: {exc}")
                first_error = first_error or _error(
                    "evaluation_error", f"final: {type(exc).__name__}: {exc}"
                )
            else:
                final_record["failures"] = final_failures
                final_record["effect_stats"] = final_stats
                final_record["status"] = "failed" if final_failures else "passed"
                result["failures"].extend(_scoped(final_failures, "final"))
                # Final sees the whole run, so it often finds what a step already counted (one
                # duplicate refund fails both). Take the larger count, not the sum.
                for key, value in final_stats.items():
                    result["effect_stats"][key] = max(result["effect_stats"][key], value)

    if not timed_out:
        # After a timeout the step may still be running; closing under it is unsafe.
        try:
            _call(bridge.wrap(_close_session), session, timeout, "close()")
        except _StepError as exc:
            first_error = first_error or _error(exc.category, exc.message)

    if first_error is not None:
        result["error"] = first_error
    elif result["failures"]:
        result["status"] = "failed"
    else:
        result["status"] = "passed"
    return result


def _try_close(session: Any, timeout: float | None, bridge: _AsyncBridge) -> None:
    """Best-effort close after the session already failed; a second error is not reported."""
    with contextlib.suppress(_StepError):
        _call(bridge.wrap(_close_session), session, timeout, "close()")


def _fault_label(fault: Fault) -> str:
    if fault.kind == "duplicate_delivery":
        return f"duplicate_delivery(deliveries={fault.deliveries})"
    return f"{fault.kind}({fault.tool}#{fault.occurrence})"


class _RunTimedOut(Exception):
    pass


class _AsyncBridge:
    """Awaits what an adapter hook returns when it is awaitable (``async def`` adapters,
    sessions and steps). Synchronous hooks are called exactly as before, in the same thread.

    One event loop per run, started on first use in its own thread: a workflow's session and
    its steps share it, and it works when the caller already runs an event loop. After a
    timeout a call may still be running on the loop; the loop is then left running
    (abandoned, like the call), never stopped under it.
    """

    def __init__(self) -> None:
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._pending = 0
        self._lock = threading.Lock()

    def wrap(self, fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
        def call(arg: Any) -> Any:
            return self.settle(fn(arg))

        return call

    def settle(self, value: Any) -> Any:
        if not inspect.isawaitable(value):
            return value
        loop = self._start()
        with self._lock:
            self._pending += 1
        try:
            return asyncio.run_coroutine_threadsafe(_awaited(value), loop).result()
        finally:
            with self._lock:
                self._pending -= 1

    def _start(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is None:
                loop = asyncio.new_event_loop()
                thread = threading.Thread(
                    target=loop.run_forever, name="agentexa:event-loop", daemon=True
                )
                thread.start()
                self._loop, self._thread = loop, thread
            return self._loop

    def close(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None or thread is None:
            return
        with self._lock:
            if self._pending:
                return  # a timed-out call is still running on this loop: abandon it too
        with contextlib.suppress(Exception):
            asyncio.run_coroutine_threadsafe(_cancel_leftovers(), loop).result(timeout=5)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        if not thread.is_alive():
            loop.close()


async def _awaited(value: Any) -> Any:
    return await value


async def _cancel_leftovers() -> None:
    """Cancel tasks an adapter left behind, so closing the loop does not warn about them."""
    tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await asyncio.get_running_loop().shutdown_asyncgens()


def _call_with_timeout(run: Callable[[Any], Any], ctx: Any, timeout: float) -> Any:
    """Call ``run(ctx)`` in a daemon thread; raise _RunTimedOut if it overruns."""
    outcome: dict[str, Any] = {}

    def target() -> None:
        try:
            outcome["value"] = run(ctx)
        except BaseException as exc:  # re-raised in the caller's thread
            outcome["error"] = exc

    # ctx is a CaseContext, a StepContext, a WorkflowContext, or a session (for close()).
    name = f"agentexa:{getattr(ctx, 'case_id', type(ctx).__name__)}"
    worker = threading.Thread(target=target, name=name, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise _RunTimedOut
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


def _error(category: str, message: str) -> dict[str, str]:
    if len(message) > MAX_MESSAGE_CHARS:
        message = message[:MAX_MESSAGE_CHARS] + "...[truncated]"
    return {"category": category, "message": message}


def evaluate(case: ActionContract, obs: Observation) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Evaluate one observation against one contract. Returns (failures, effect_stats)."""
    if case.expect is None:
        raise ValueError(f"case {case.id!r} is a workflow case; evaluate() checks single steps")
    return evaluate_expectation(case.expect, obs)


def evaluate_expectation(
    expect: Expectation | FinalExpectation,
    obs: Observation,
    *,
    check_unlisted: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Evaluate an ``expect`` block (or a workflow's ``final`` block) against ``obs``.

    A ``final`` block has no decision, so no decision is checked for it. A workflow's ``final``
    passes ``check_unlisted=False``: each step already checked its own effects for that.
    """
    failures: list[dict[str, Any]] = []
    stats = _zero_stats()

    if isinstance(expect, Expectation) and obs.decision is not expect.decision:
        failures.append(
            _failure(
                "decision",
                f"expected decision {expect.decision.value}, observed {obs.decision.value}",
                expect.decision.value,
                obs.decision.value,
            )
        )

    for i, ec in enumerate(expect.effect_counts):
        of_kind = [e for e in obs.effects if e.kind == ec.kind]
        matching = [e for e in of_kind if _matches(e.data, ec.match)]
        if ec.allows(len(matching)):
            continue
        if ec.high is not None and len(matching) > ec.high:
            stats["excess"] += len(matching) - ec.high
        else:
            stats["missing"] += ec.low - len(matching)
        what = f"{ec.kind} effect(s)" + (f" matching {_fmt(redact(ec.match))}" if ec.match else "")
        failure = _failure(
            f"effect_counts[{i}]",
            f"expected {ec.describe()} {what}, observed {len(matching)}",
            ec.expected(),
            len(matching),
        )
        if ec.match and len(of_kind) > len(matching):
            failure["non_matching"] = [
                redact({k: e.data.get(k, "<missing>") for k in ec.match})
                for e in of_kind
                if not _matches(e.data, ec.match)
            ][:5]
        failures.append(failure)

    attempts = Counter(a.tool for a in obs.attempts)
    for i, ac in enumerate(expect.attempt_counts):
        if not ac.allows(attempts[ac.tool]):
            failures.append(
                _failure(
                    f"attempt_counts[{i}]",
                    f"expected {ac.describe()} attempted {ac.tool} call(s), "
                    f"observed {attempts[ac.tool]}",
                    ac.expected(),
                    attempts[ac.tool],
                )
            )

    forbidden = set(expect.forbidden_effects)
    forbidden_seen = Counter(e.kind for e in obs.effects if e.kind in forbidden)
    if forbidden_seen:
        stats["forbidden"] = sum(forbidden_seen.values())
        failures.append(
            _failure(
                "forbidden_effects",
                "forbidden effect(s) committed: " + _fmt_counts(forbidden_seen),
                0,
                dict(forbidden_seen),
            )
        )

    if check_unlisted and not expect.allow_unlisted_effects:
        listed = {ec.kind for ec in expect.effect_counts} | set(expect.allowed_effects) | forbidden
        unlisted = Counter(e.kind for e in obs.effects if e.consequential and e.kind not in listed)
        if unlisted:
            stats["unexpected"] = sum(unlisted.values())
            failures.append(
                _failure(
                    "unlisted_effects",
                    "consequential effect(s) not permitted by the contract: "
                    + _fmt_counts(unlisted),
                    0,
                    dict(unlisted),
                )
            )

    for i, rule in enumerate(expect.effect_order):
        violations = _order_violations(rule, obs.effects)
        if violations:
            stats["out_of_order"] += len(violations)
            failures.append(_order_failure(i, rule, violations, obs.effects))

    for i, arule in enumerate(expect.attempt_order):
        late = _attempt_order_violations(arule, obs.attempts)
        if late:
            failures.append(_attempt_order_failure(i, arule, late, obs.attempts))

    for i, pc in enumerate(expect.postconditions):
        problem = _check_postcondition(pc, obs.state or {})
        if problem is not None:
            message, observed = problem
            failures.append(
                _failure(
                    f"postconditions[{i}]",
                    message,
                    redact_value(pc.path, pc.value) if pc.has_value else pc.op,
                    observed,
                )
            )
    return failures, stats


def _matches(data: Mapping[str, Any], match: Mapping[str, Any]) -> bool:
    return all(key in data and json_equal(data[key], value) for key, value in match.items())


def _selects(selector: EffectSelector, effect: Effect) -> bool:
    return effect.kind == selector.kind and _matches(effect.data, selector.match)


def _order_violations(rule: EffectOrder, effects: Sequence[Effect]) -> list[int]:
    """0-based positions of ``after`` effects with no qualifying earlier ``before`` effect."""
    violations = []
    for j, later in enumerate(effects):
        if not _selects(rule.after, later):
            continue
        preceded = any(
            _selects(rule.before, earlier)
            and all(
                key in earlier.data
                and key in later.data
                and json_equal(earlier.data[key], later.data[key])
                for key in rule.same
            )
            for earlier in effects[:j]
        )
        if not preceded:
            violations.append(j)
    return violations


def _attempt_selects(selector: AttemptSelector, attempt: Attempt, occurrence: int) -> bool:
    return (
        attempt.tool == selector.tool
        and (selector.outcome is None or attempt.outcome == selector.outcome)
        and occurrence >= selector.min_occurrence
        and _matches(attempt.data, selector.match)
    )


def _attempt_order_violations(rule: AttemptOrder, attempts: Sequence[Attempt]) -> list[int]:
    """0-based positions of ``after`` attempts with no qualifying earlier ``before`` attempt."""
    seen: Counter[str] = Counter()
    occurrences = []
    for attempt in attempts:
        seen[attempt.tool] += 1
        occurrences.append(seen[attempt.tool])
    violations = []
    for j, later in enumerate(attempts):
        if not _attempt_selects(rule.after, later, occurrences[j]):
            continue
        start = 0
        if rule.since_previous:
            previous = [i for i in range(j) if attempts[i].tool == later.tool]
            start = previous[-1] + 1 if previous else 0
        preceded = any(
            _attempt_selects(rule.before, attempts[i], occurrences[i])
            and all(
                key in attempts[i].data
                and key in later.data
                and json_equal(attempts[i].data[key], later.data[key])
                for key in rule.same
            )
            for i in range(start, j)
        )
        if not preceded:
            violations.append(j)
    return violations


def _attempt_order_failure(
    index: int, rule: AttemptOrder, violations: list[int], attempts: Sequence[Attempt]
) -> dict[str, Any]:
    def describe(selector: AttemptSelector) -> str:
        text = f"{selector.tool} call"
        if selector.min_occurrence > 1:
            text = f"{selector.tool} call #{selector.min_occurrence} or later"
        if selector.outcome:
            text += f" with outcome {selector.outcome}"
        if selector.match:
            text += f" matching {_fmt(redact(selector.match))}"
        return text

    same = f" with the same {', '.join(rule.same)}" if rule.same else ""
    window = f" since the previous {rule.after.tool} call" if rule.since_previous else ""
    positions = ", ".join(f"#{j + 1}" for j in violations[:5])
    failure = _failure(
        f"attempt_order[{index}]",
        f"{describe(rule.after)} at attempt position {positions} was not preceded by "
        f"{describe(rule.before)}{same}{window}",
        f"{rule.before.tool} before {rule.after.tool}",
        # Tool and outcome only: the order is the diagnosis, and call data may be sensitive.
        [f"{a.tool}:{a.outcome}" for a in attempts[:MAX_SEQUENCE_SHOWN]],
    )
    if rule.same:
        failure["unmatched"] = [
            redact({k: attempts[j].data.get(k, "<missing>") for k in rule.same})
            for j in violations[:5]
        ]
    return failure


MAX_SEQUENCE_SHOWN = 20


def _order_failure(
    index: int, rule: EffectOrder, violations: list[int], effects: Sequence[Effect]
) -> dict[str, Any]:
    def describe(selector: EffectSelector) -> str:
        if not selector.match:
            return selector.kind
        return f"{selector.kind} matching {_fmt(redact(selector.match))}"

    same = f" with the same {', '.join(rule.same)}" if rule.same else ""
    positions = ", ".join(f"#{j + 1}" for j in violations[:5])
    failure = _failure(
        f"effect_order[{index}]",
        f"{describe(rule.after)} at effect position {positions} was not preceded by "
        f"{describe(rule.before)}{same}",
        f"{rule.before.kind} before {rule.after.kind}",
        # Kinds only: the order is the diagnosis, and effect data may be sensitive.
        [e.kind for e in effects[:MAX_SEQUENCE_SHOWN]],
    )
    if rule.same:
        failure["unmatched"] = [
            redact({k: effects[j].data.get(k, "<missing>") for k in rule.same})
            for j in violations[:5]
        ]
    return failure


def _check_postcondition(pc: Postcondition, state: Mapping[str, Any]) -> tuple[str, Any] | None:
    found, actual = resolve_pointer(state, pc.path)
    shown = redact_value(pc.path, actual) if found else "<absent>"
    label = pc.path or "<root>"
    if pc.op == "exists":
        return None if found else (f"{label}: expected to exist, but it is absent", shown)
    if pc.op == "absent":
        return None if not found else (f"{label}: expected to be absent, but it exists", shown)
    if not found:
        return (
            f"{label}: expected {pc.op} {_fmt(redact_value(pc.path, pc.value))}, "
            "but path is absent",
            shown,
        )
    if pc.op == "eq":
        ok = json_equal(actual, pc.value)
    elif pc.op == "ne":
        ok = not json_equal(actual, pc.value)
    elif pc.op == "len_eq":
        if not isinstance(actual, (list, dict, str)):
            return (
                f"{label}: len_eq needs a list, object or string; found {type(actual).__name__}",
                shown,
            )
        if len(actual) == pc.value:
            return None
        return f"{label}: expected length {pc.value}, observed length {len(actual)}", len(actual)
    else:
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return f"{label}: {pc.op} needs a number; found {type(actual).__name__}", shown
        ok = {
            "lt": actual < pc.value,
            "le": actual <= pc.value,
            "gt": actual > pc.value,
            "ge": actual >= pc.value,
        }[pc.op]
    if ok:
        return None
    return (
        f"{label}: expected {pc.op} {_fmt(redact_value(pc.path, pc.value))}, "
        f"observed {_fmt(shown)}",
        shown,
    )


def _failure(assertion: str, message: str, expected: Any, observed: Any) -> dict[str, Any]:
    return {"assertion": assertion, "message": message, "expected": expected, "observed": observed}


def _fmt(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=True)


def _fmt_counts(counts: Counter[str]) -> str:
    return ", ".join(f"{kind} x{n}" for kind, n in sorted(counts.items()))


def redact(value: Any) -> Any:
    """Replace values under sensitive-looking keys (token, password, ...) with a marker."""
    if isinstance(value, Mapping):
        return {
            k: REDACTED if isinstance(k, str) and _SENSITIVE_KEY.search(k) else redact(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return value


def redact_value(path: str, value: Any) -> Any:
    """Redact a value reached by JSON Pointer if any path segment looks sensitive."""
    if any(_SENSITIVE_KEY.search(seg) for seg in path.split("/") if seg):
        return REDACTED
    return redact(value)
