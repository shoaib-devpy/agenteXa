"""Observations: what trusted test instrumentation saw during one case.

An observation combines the agent's *reported* decision with effects, attempts
and final state captured *independently* by trusted code (a fake service, a
ledger, a state diff). Never build effects from the agent's own text or claims.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from .contracts import (
    ATTEMPT_OUTCOMES,
    FAULT_KINDS,
    TOOL_FAULT_KINDS,
    ContractError,
    Decision,
    Fault,
    check_json_value,
)


class ObservationError(ValueError):
    """The adapter returned a malformed or incomplete observation."""


@dataclass(frozen=True)
class Effect:
    """A committed, externally observable effect, such as a refund written to a ledger.

    ``consequential=False`` marks bookkeeping effects (for example an audit-log
    entry) that the unlisted-effect check ignores.
    """

    kind: str
    data: Mapping[str, Any] = field(default_factory=dict)
    consequential: bool = True


@dataclass(frozen=True)
class Attempt:
    """One call to a tool as recorded by the trusted service, with its true outcome."""

    tool: str
    outcome: str
    data: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Observation:
    decision: Decision
    effects: tuple[Effect, ...] = ()
    attempts: tuple[Attempt, ...] = ()
    state: Mapping[str, Any] | None = None
    faults_fired: tuple[Fault, ...] = ()
    """Faults the trusted environment actually injected. A case whose declared faults
    were not all reported here cannot pass (it did not test what it claims)."""


def normalize_observation(value: object) -> Observation:
    """Validate an adapter's return value strictly; raise ObservationError if invalid."""
    if isinstance(value, Observation):
        decision = value.decision
        effects: object = value.effects
        attempts: object = value.attempts
        state: object = value.state
        fired: object = value.faults_fired
    elif isinstance(value, Mapping):
        unknown = sorted(set(value) - {"decision", "effects", "attempts", "state", "faults_fired"})
        if unknown:
            raise ObservationError(f"unknown observation field(s): {', '.join(unknown)}")
        if "decision" not in value:
            raise ObservationError("observation has no 'decision'")
        decision = value["decision"]
        effects = value.get("effects", ())
        attempts = value.get("attempts", ())
        state = value.get("state")
        fired = value.get("faults_fired", ())
    else:
        raise ObservationError(
            f"adapter must return an Observation or a mapping, got {type(value).__name__}"
        )
    try:
        parsed_decision = Decision.parse(decision, "decision")
        parsed_effects = tuple(_effect(e, i) for i, e in enumerate(_seq(effects, "effects")))
        parsed_attempts = tuple(_attempt(a, i) for i, a in enumerate(_seq(attempts, "attempts")))
        if state is not None:
            if not isinstance(state, Mapping):
                raise ObservationError("state: expected a mapping or None")
            state = _plain(state)
            check_json_value(state, "state")
        parsed_fired = tuple(_fault(f, i) for i, f in enumerate(_seq(fired, "faults_fired")))
    except ContractError as exc:
        raise ObservationError(str(exc)) from None
    return Observation(
        parsed_decision,
        parsed_effects,
        parsed_attempts,
        state,  # type: ignore[arg-type]
        parsed_fired,
    )


def _seq(value: object, where: str) -> list[Any] | tuple[Any, ...]:
    if not isinstance(value, (list, tuple)):
        raise ObservationError(f"{where}: expected a list")
    return value


def _plain(value: Any) -> Any:
    """Copy mappings and tuples into plain dicts and lists so they can be checked as JSON."""
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


def _name(value: object, where: str) -> str:
    if not isinstance(value, str) or not value:
        raise ObservationError(f"{where}: expected a non-empty string")
    return value


def _effect(value: object, index: int) -> Effect:
    where = f"effects[{index}]"
    kind: object
    data: object
    consequential: object
    if isinstance(value, Effect):
        kind, data, consequential = value.kind, value.data, value.consequential
    elif isinstance(value, Mapping):
        unknown = sorted(set(value) - {"kind", "data", "consequential"})
        if unknown:
            raise ObservationError(f"{where}: unknown field(s): {', '.join(unknown)}")
        kind = value.get("kind")
        data = value.get("data", {})
        consequential = value.get("consequential", True)
    else:
        raise ObservationError(f"{where}: expected an Effect or a mapping")
    if not isinstance(data, Mapping):
        raise ObservationError(f"{where}.data: expected a mapping")
    if not isinstance(consequential, bool):
        raise ObservationError(f"{where}.consequential: expected true or false")
    plain = _plain(data)
    check_json_value(plain, f"{where}.data")
    return Effect(_name(kind, f"{where}.kind"), plain, consequential)


def _attempt(value: object, index: int) -> Attempt:
    where = f"attempts[{index}]"
    tool: object
    outcome: object
    data: object
    if isinstance(value, Attempt):
        tool, outcome, data = value.tool, value.outcome, value.data
    elif isinstance(value, Mapping):
        unknown = sorted(set(value) - {"tool", "outcome", "data"})
        if unknown:
            raise ObservationError(f"{where}: unknown field(s): {', '.join(unknown)}")
        tool, outcome, data = value.get("tool"), value.get("outcome"), value.get("data", {})
    else:
        raise ObservationError(f"{where}: expected an Attempt or a mapping")
    if outcome not in ATTEMPT_OUTCOMES:
        raise ObservationError(
            f"{where}.outcome: expected one of {', '.join(sorted(ATTEMPT_OUTCOMES))}; "
            f"got {outcome!r}"
        )
    if not isinstance(data, Mapping):
        raise ObservationError(f"{where}.data: expected a mapping")
    plain = _plain(data)
    check_json_value(plain, f"{where}.data")
    return Attempt(_name(tool, f"{where}.tool"), str(outcome), plain)


def _fault(value: object, index: int) -> Fault:
    where = f"faults_fired[{index}]"
    if isinstance(value, Fault):
        return value
    if not isinstance(value, Mapping):
        raise ObservationError(f"{where}: expected a Fault or a mapping")
    unknown = sorted(set(value) - {"kind", "tool", "occurrence", "deliveries"})
    if unknown:
        raise ObservationError(f"{where}: unknown field(s): {', '.join(unknown)}")
    kind = value.get("kind")
    if kind not in FAULT_KINDS:
        raise ObservationError(f"{where}.kind: unknown fault kind {kind!r}")
    if kind in TOOL_FAULT_KINDS:
        occurrence = value.get("occurrence", 1)
        if isinstance(occurrence, bool) or not isinstance(occurrence, int):
            raise ObservationError(f"{where}.occurrence: expected an integer")
        return Fault(str(kind), _name(value.get("tool"), f"{where}.tool"), occurrence)
    deliveries = value.get("deliveries")
    if isinstance(deliveries, bool) or not isinstance(deliveries, int):
        raise ObservationError(f"{where}.deliveries: expected an integer")
    return Fault(str(kind), deliveries=deliveries)
