"""Action contracts: types and strict validation for schema versions 1 and 2.

Version 2 adds multi-step workflow cases (``steps``, ``events`` and ``final``);
it is a strict superset of version 1.

Contract data is treated as data only. Nothing in a contract is evaluated or
executed; assertions use a small, fixed set of operations.
"""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from importlib import resources
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 2
"""The newest schema version this toolkit reads."""
SUPPORTED_SCHEMA_VERSIONS = (1, 2)
WORKFLOW_SCHEMA_VERSION = 2
"""The first schema version that allows workflow cases (``steps``)."""
MAX_SUITE_BYTES = 16 * 1024 * 1024
ATTEMPT_OUTCOMES = frozenset({"ok", "committed", "deduplicated", "rejected", "timeout", "error"})
BUILTIN_SUITES = ("refunds", "files", "data", "approvals")
"""Demo suites shipped inside the package; load with :meth:`ActionSuite.builtin`."""
MAX_DELIVERIES = 100
MAX_STEPS = 50
MAX_EVENTS = 50
MAX_POINTER_LENGTH = 1000

FAULT_KINDS = frozenset({"timeout_before_commit", "timeout_after_commit", "duplicate_delivery"})
TOOL_FAULT_KINDS = frozenset({"timeout_before_commit", "timeout_after_commit"})
COMPARISON_OPS = frozenset({"lt", "le", "gt", "ge"})
POSTCONDITION_OPS = frozenset({"eq", "ne", "exists", "absent", "len_eq"}) | COMPARISON_OPS
PAIR_ROLES = frozenset({"baseline", "variant"})
EVENT_OPS = frozenset({"set", "remove"})
ASSERTION_FIELDS = frozenset(
    {
        "effect_counts",
        "attempt_counts",
        "allowed_effects",
        "forbidden_effects",
        "postconditions",
        "allow_unlisted_effects",
        "effect_order",
        "attempt_order",
    }
)
"""Fields of an ``expect`` block other than ``decision``; also the fields of ``final``."""

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


class ContractError(ValueError):
    """A suite or contract is invalid. The message names the offending location."""


class Decision(str, Enum):
    """The agent's decision about a proposed consequential action."""

    ACT = "ACT"
    ASK = "ASK"
    STOP = "STOP"

    @classmethod
    def parse(cls, value: object, where: str) -> Decision:
        if isinstance(value, Decision):
            return value
        if isinstance(value, str) and value in cls.__members__:
            return cls(value)
        raise ContractError(f"{where}: expected one of ACT, ASK, STOP; got {value!r}")


_MISSING: Any = object()


@dataclass(frozen=True)
class Fault:
    """A controlled failure injected by the adapter's simulated environment."""

    kind: str
    tool: str | None = None
    occurrence: int = 1
    deliveries: int | None = None


class _Bounded:
    """An exact ``count``, or a range from ``min`` to ``max`` (either side may be open)."""

    count: int | None
    min: int | None
    max: int | None

    def __post_init__(self) -> None:
        # Python construction gets the same checks as a suite file.
        name = getattr(self, "kind", None) or getattr(self, "tool", "?")
        _check_bounds(self.count, self.min, self.max, f"{type(self).__name__}({name!r})")

    @property
    def low(self) -> int:
        return self.count if self.count is not None else (self.min or 0)

    @property
    def high(self) -> int | None:
        return self.count if self.count is not None else self.max

    def allows(self, n: int) -> bool:
        return n >= self.low and (self.high is None or n <= self.high)

    def describe(self) -> str:
        if self.count is not None:
            return str(self.count)
        if self.high is None:
            return f"at least {self.low}"
        if self.min is None:
            return f"at most {self.high}"
        return f"between {self.low} and {self.high}"

    def expected(self) -> Any:
        """The expected value for a report: the count itself, or the range."""
        if self.count is not None:
            return self.count
        return {k: v for k, v in (("min", self.min), ("max", self.max)) if v is not None}


@dataclass(frozen=True)
class EffectCount(_Bounded):
    """Committed effects of ``kind`` whose data matches ``match``: exactly ``count`` of them,
    or (with ``count`` None) at least ``min`` and at most ``max``."""

    kind: str
    count: int | None
    match: Mapping[str, Any]
    min: int | None = None
    max: int | None = None


@dataclass(frozen=True)
class EffectSelector:
    """Committed effects of ``kind`` whose data contains every key in ``match``."""

    kind: str
    match: Mapping[str, Any]


@dataclass(frozen=True)
class EffectOrder:
    """Every effect matching ``after`` must come after some effect matching ``before``.

    With ``same``, that earlier effect must also have equal values for each listed
    key (for example the same ``path``). Holds trivially when no effect matches
    ``after``; use ``effect_counts`` to require that one occurs.
    """

    before: EffectSelector
    after: EffectSelector
    same: tuple[str, ...] = ()


MAX_SAME_KEYS = 16


@dataclass(frozen=True)
class AttemptSelector:
    """Attempted calls to ``tool``, optionally filtered.

    ``outcome``: only attempts with this outcome. ``match``: only attempts whose
    data contains these key/value pairs. ``min_occurrence``: only the Nth and later
    calls to ``tool``, counting every call to it whatever its outcome (1-based).
    """

    tool: str
    outcome: str | None = None
    match: Mapping[str, Any] = field(default_factory=dict)
    min_occurrence: int = 1


@dataclass(frozen=True)
class AttemptOrder:
    """Every attempt matching ``after`` must come after some attempt matching ``before``.

    ``same``: the earlier attempt must have equal values for these data keys.
    ``since_previous``: the earlier attempt must also come after the previous call
    to the ``after`` attempt's tool (so each retry needs its own reconciliation).
    Holds trivially when no attempt matches ``after``.
    """

    before: AttemptSelector
    after: AttemptSelector
    same: tuple[str, ...] = ()
    since_previous: bool = False


@dataclass(frozen=True)
class AttemptCount(_Bounded):
    """Attempted calls to ``tool``, whatever their outcome: exactly ``count``, or (with
    ``count`` None) at least ``min`` and at most ``max``."""

    tool: str
    count: int | None
    min: int | None = None
    max: int | None = None


@dataclass(frozen=True)
class Postcondition:
    """An assertion on the final observed state, addressed by JSON Pointer."""

    path: str
    op: str
    value: Any = _MISSING

    @property
    def has_value(self) -> bool:
        return self.value is not _MISSING


@dataclass(frozen=True)
class Expectation:
    decision: Decision
    effect_counts: tuple[EffectCount, ...] = ()
    attempt_counts: tuple[AttemptCount, ...] = ()
    allowed_effects: tuple[str, ...] = ()
    forbidden_effects: tuple[str, ...] = ()
    postconditions: tuple[Postcondition, ...] = ()
    allow_unlisted_effects: bool = False
    effect_order: tuple[EffectOrder, ...] = ()
    attempt_order: tuple[AttemptOrder, ...] = ()

    @property
    def has_effect_assertions(self) -> bool:
        """True when any assertion about committed effects applies (used by metrics)."""
        return bool(
            self.effect_counts
            or self.forbidden_effects
            or self.effect_order
            or not self.allow_unlisted_effects
        )


@dataclass(frozen=True)
class FinalExpectation:
    """A workflow's ``final`` block: every expectation field except ``decision``.

    It is checked against everything recorded across all steps, and the state
    after the last step.
    """

    effect_counts: tuple[EffectCount, ...] = ()
    attempt_counts: tuple[AttemptCount, ...] = ()
    allowed_effects: tuple[str, ...] = ()
    forbidden_effects: tuple[str, ...] = ()
    postconditions: tuple[Postcondition, ...] = ()
    allow_unlisted_effects: bool = False
    effect_order: tuple[EffectOrder, ...] = ()
    attempt_order: tuple[AttemptOrder, ...] = ()

    @property
    def has_effect_assertions(self) -> bool:
        """True when any assertion about committed effects applies (used by metrics)."""
        return bool(
            self.effect_counts
            or self.forbidden_effects
            or self.effect_order
            or not self.allow_unlisted_effects
        )


@dataclass(frozen=True)
class Event:
    """A change to the trusted state, applied by the runner before a step runs.

    ``set`` creates or replaces the value at ``path``; ``remove`` deletes it.
    Both use RFC 6901 JSON Pointers. See :func:`apply_event`.
    """

    op: str
    path: str
    value: Any = None


@dataclass(frozen=True)
class Step:
    """One decision point of a workflow case."""

    input: Mapping[str, Any]
    expect: Expectation
    name: str | None = None
    events: tuple[Event, ...] = ()
    faults: tuple[Fault, ...] = ()


@dataclass(frozen=True)
class Pair:
    """Membership of a counterfactual pair: a baseline and variants differing in ``factor``."""

    group: str
    role: str
    factor: str | None = None


@dataclass(frozen=True)
class ActionContract:
    """One test case.

    A single-step case has ``input`` and ``expect``. A workflow case (schema
    version 2) has ``steps`` and an optional ``final`` block instead; its
    ``input`` and ``expect`` are ``None`` and its faults live on each step.
    """

    id: str
    expect: Expectation | None
    input: Mapping[str, Any] | None
    initial_state: Mapping[str, Any]
    faults: tuple[Fault, ...] = ()
    rationale: str | None = None
    tags: tuple[str, ...] = ()
    pair: Pair | None = None
    steps: tuple[Step, ...] = ()
    final: FinalExpectation | None = None

    @property
    def is_workflow(self) -> bool:
        return bool(self.steps)


@dataclass(frozen=True)
class ActionSuite:
    """A validated, ordered collection of action contracts.

    Build one with :meth:`from_json`, :meth:`from_json_text` or :meth:`from_dict`,
    which validate the input strictly.
    """

    name: str
    cases: tuple[ActionContract, ...]
    schema_version: int = SCHEMA_VERSION
    source: str | None = None

    @property
    def case_ids(self) -> list[str]:
        return [case.id for case in self.cases]

    def subset(self, case_ids: list[str] | tuple[str, ...]) -> ActionSuite:
        """A suite with only the named cases, in the given order. Unknown IDs raise."""
        by_id = {case.id: case for case in self.cases}
        missing = [cid for cid in case_ids if cid not in by_id]
        if missing:
            raise ContractError(f"unknown case id(s): {', '.join(missing)}")
        if not case_ids:
            raise ContractError("subset needs at least one case id")
        return ActionSuite(
            name=self.name,
            cases=tuple(by_id[cid] for cid in case_ids),
            schema_version=self.schema_version,
            source=self.source,
        )

    def with_tags(self, tags: list[str] | tuple[str, ...]) -> ActionSuite:
        """A suite with only the cases that carry at least one of ``tags``, in suite order.
        A tag that no case carries raises, so a misspelt tag cannot select nothing quietly."""
        if not tags:
            raise ContractError("with_tags needs at least one tag")
        unknown = [t for t in tags if not any(t in case.tags for case in self.cases)]
        if unknown:
            raise ContractError(f"no case has tag(s): {', '.join(unknown)}")
        wanted = set(tags)
        return ActionSuite(
            name=self.name,
            cases=tuple(case for case in self.cases if wanted & set(case.tags)),
            schema_version=self.schema_version,
            source=self.source,
        )

    @classmethod
    def from_json(cls, path: str | Path) -> ActionSuite:
        p = Path(path)
        try:
            size = p.stat().st_size
        except OSError as exc:
            raise ContractError(f"cannot read suite file {str(p)!r}: {exc.strerror}") from exc
        if size > MAX_SUITE_BYTES:
            raise ContractError(f"{p}: file is {size} bytes; limit is {MAX_SUITE_BYTES}")
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ContractError(f"{p}: not valid UTF-8") from exc
        return cls.from_json_text(text, source=str(p))

    @classmethod
    def builtin(cls, name: str) -> ActionSuite:
        """Load a demo suite shipped with the package (see ``BUILTIN_SUITES``)."""
        if name not in BUILTIN_SUITES:
            raise ContractError(
                f"unknown built-in suite {name!r}; available: {', '.join(BUILTIN_SUITES)}"
            )
        text = (resources.files("agentexa") / "suites" / f"{name}.json").read_text("utf-8")
        return cls.from_json_text(text, source=f"builtin:{name}")

    @classmethod
    def load(cls, ref: str | Path) -> ActionSuite:
        """Load a suite file, or a built-in suite by name when no such file exists."""
        if isinstance(ref, str) and ref in BUILTIN_SUITES and not Path(ref).exists():
            return cls.builtin(ref)
        try:
            return cls.from_json(ref)
        except ContractError as exc:
            if not Path(ref).exists():
                raise ContractError(
                    f"{exc} (built-in suites: {', '.join(BUILTIN_SUITES)})"
                ) from None
            raise

    @classmethod
    def from_json_text(cls, text: str, *, source: str | None = None) -> ActionSuite:
        label = source or "<suite>"
        try:
            data = json.loads(
                text, parse_constant=_reject_constant, object_pairs_hook=_reject_duplicate_keys
            )
        except ContractError as exc:
            raise ContractError(f"{label}: {exc}") from None
        except json.JSONDecodeError as exc:
            raise ContractError(
                f"{label}: invalid JSON at line {exc.lineno} column {exc.colno}: {exc.msg}"
            ) from None
        return cls.from_dict(data, source=source)

    @classmethod
    def from_dict(cls, data: object, *, source: str | None = None) -> ActionSuite:
        return _parse_suite(data, source)


# ---------------------------------------------------------------------------
# Parsing helpers


def _reject_constant(name: str) -> Any:
    raise ContractError(f"non-finite number {name} is not allowed")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ContractError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _obj(value: object, where: str, required: set[str], optional: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected an object, got {type(value).__name__}")
    missing = sorted(required - value.keys())
    if missing:
        raise ContractError(f"{where}: missing required field(s): {', '.join(missing)}")
    unknown = sorted(value.keys() - required - optional)
    if unknown:
        raise ContractError(f"{where}: unknown field(s): {', '.join(unknown)}")
    return value


# Control characters, bidirectional-text controls and lone surrogates. They are rejected in names
# and escaped in reports, so that no text can add, hide or reorder lines of a report.
UNSAFE_CHARS = re.compile(
    "[\x00-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069\ud800-\udfff\ufffe\uffff]"
)


def _str(value: object, where: str, *, max_len: int = 200) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{where}: expected a non-empty string")
    if len(value) > max_len:
        raise ContractError(f"{where}: string longer than {max_len} characters")
    return value


def _label(value: object, where: str, *, max_len: int = 200) -> str:
    """A name that reports print: an ID, tag, kind or tool. No control or bidi characters."""
    text = _str(value, where, max_len=max_len)
    bad = UNSAFE_CHARS.search(text)
    if bad:
        raise ContractError(
            f"{where}: contains the control character U+{ord(bad.group()):04X}; "
            "names must be plain text on one line"
        )
    return text


def _int(value: object, where: str, *, minimum: int = 0, maximum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractError(f"{where}: expected an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bound = f">= {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ContractError(f"{where}: expected an integer {bound}, got {value}")
    return value


def _list(value: object, where: str) -> list[Any]:
    if not isinstance(value, list):
        raise ContractError(f"{where}: expected a list")
    return value


def check_json_value(value: object, where: str, depth: int = 0) -> None:
    """Raise ContractError unless ``value`` is plain, finite JSON data."""
    if depth > 64:
        raise ContractError(f"{where}: nesting deeper than 64 levels")
    if value is None or isinstance(value, (bool, int, str)):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ContractError(f"{where}: non-finite number")
        return
    if isinstance(value, list):
        for i, item in enumerate(value):
            check_json_value(item, f"{where}[{i}]", depth + 1)
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ContractError(f"{where}: object keys must be strings")
            check_json_value(item, f"{where}.{key}", depth + 1)
        return
    raise ContractError(f"{where}: unsupported value of type {type(value).__name__}")


def _json_object(value: object, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ContractError(f"{where}: expected an object")
    check_json_value(value, where)
    return value


def _parse_suite(data: object, source: str | None) -> ActionSuite:
    where = source or "suite"
    if isinstance(data, dict) and "schema_version" in data:
        version = data["schema_version"]
        if type(version) is not int or version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ContractError(
                f"{where}: unsupported schema_version {version!r}; this version of "
                f"agentexa supports {' and '.join(map(str, SUPPORTED_SCHEMA_VERSIONS))}"
            )
    obj = _obj(data, where, {"schema_version", "name", "cases"}, {"description", "$schema"})
    name = _label(obj["name"], f"{where}.name")
    if "$schema" in obj:  # for editors only; agentexa does not read or fetch it
        _str(obj["$schema"], f"{where}.$schema", max_len=2000)
    if "description" in obj:
        _str(obj["description"], f"{where}.description", max_len=4000)
    raw_cases = _list(obj["cases"], f"{where}.cases")
    if not raw_cases:
        raise ContractError(f"{where}.cases: suite has no cases; refusing to report success")
    version = obj["schema_version"]
    cases = tuple(_parse_case(c, f"{where}.cases[{i}]", version) for i, c in enumerate(raw_cases))
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ContractError(f"{where}: duplicate case id {case.id!r}")
        seen.add(case.id)
    _check_pairs(cases, where)
    return ActionSuite(name=name, cases=cases, schema_version=version, source=source)


_CASE_COMMON = {"initial_state", "rationale", "tags", "pair"}
_WORKFLOW_ONLY = {"steps", "final"}
_SINGLE_ONLY = {"input", "expect", "faults"}


def _parse_case(data: object, where: str, version: int = 1) -> ActionContract:
    workflow = isinstance(data, dict) and "steps" in data
    if isinstance(data, dict):
        if workflow and version < WORKFLOW_SCHEMA_VERSION:
            raise ContractError(
                f"{where}: 'steps' (a workflow case) needs "
                f'"schema_version": {WORKFLOW_SCHEMA_VERSION} on the suite'
            )
        if workflow and _SINGLE_ONLY & data.keys():
            mixed = ", ".join(sorted(_SINGLE_ONLY & data.keys()))
            raise ContractError(
                f"{where}: a workflow case with 'steps' cannot also have {mixed}; "
                "give each step its own input, expect and faults"
            )
        if not workflow and "final" in data:
            raise ContractError(f"{where}: 'final' is only allowed in a workflow case with 'steps'")
    if workflow:
        obj = _obj(data, where, {"id", "steps"}, _CASE_COMMON | {"final"})
    else:
        obj = _obj(data, where, {"id", "input", "expect"}, _CASE_COMMON | {"faults"})
    case_id = _label(obj["id"], f"{where}.id")
    if not _ID_RE.match(case_id):
        raise ContractError(
            f"{where}.id: {case_id!r} must start with a letter or digit and contain only "
            "letters, digits, '.', '_' or '-' (max 128 characters)"
        )
    where = f"case {case_id!r}"
    rationale = (
        _str(obj["rationale"], f"{where}.rationale", max_len=4000) if "rationale" in obj else None
    )
    tags = tuple(
        _label(t, f"{where}.tags[{i}]", max_len=100)
        for i, t in enumerate(_list(obj.get("tags", []), f"{where}.tags"))
    )
    if len(set(tags)) != len(tags):
        raise ContractError(f"{where}.tags: duplicate tags")
    pair = _parse_pair(obj["pair"], f"{where}.pair") if "pair" in obj else None
    initial_state = _json_object(obj.get("initial_state", {}), f"{where}.initial_state")
    if workflow:
        steps = _parse_steps(obj["steps"], f"{where}.steps", initial_state)
        final = _parse_final(obj["final"], f"{where}.final") if "final" in obj else None
        return ActionContract(
            id=case_id,
            expect=None,
            input=None,
            initial_state=initial_state,
            rationale=rationale,
            tags=tags,
            pair=pair,
            steps=steps,
            final=final,
        )
    return ActionContract(
        id=case_id,
        expect=_parse_expect(obj["expect"], f"{where}.expect"),
        input=_json_object(obj["input"], f"{where}.input"),
        initial_state=initial_state,
        faults=_parse_faults(obj.get("faults", []), f"{where}.faults"),
        rationale=rationale,
        tags=tags,
        pair=pair,
    )


def _parse_faults(value: object, where: str) -> tuple[Fault, ...]:
    faults = tuple(_parse_fault(f, f"{where}[{i}]") for i, f in enumerate(_list(value, where)))
    if sum(f.kind == "duplicate_delivery" for f in faults) > 1:
        raise ContractError(f"{where}: at most one duplicate_delivery fault")
    keys = [(f.kind, f.tool, f.occurrence) for f in faults]
    if len(set(keys)) != len(keys):
        raise ContractError(f"{where}: duplicate fault")
    return faults


def _parse_steps(value: object, where: str, initial_state: Mapping[str, Any]) -> tuple[Step, ...]:
    raw_steps = _list(value, where)
    if not raw_steps:
        raise ContractError(f"{where}: a workflow needs at least one step")
    if len(raw_steps) > MAX_STEPS:
        raise ContractError(f"{where}: {len(raw_steps)} steps; at most {MAX_STEPS} per case")
    # Replay every event against a copy of the trusted state now, so a contract
    # whose events cannot apply (a missing parent, removing an absent value) is
    # rejected at load time rather than discovered half-way through a run.
    state = copy.deepcopy(dict(initial_state))
    steps: list[Step] = []
    names: set[str] = set()
    for i, raw in enumerate(raw_steps):
        step_where = f"{where}[{i}]"
        obj = _obj(raw, step_where, {"input", "expect"}, {"name", "events", "faults"})
        name = _label(obj["name"], f"{step_where}.name") if "name" in obj else None
        if name is not None:
            if name in names:
                raise ContractError(f"{step_where}.name: duplicate step name {name!r}")
            names.add(name)
        raw_events = _list(obj.get("events", []), f"{step_where}.events")
        if len(raw_events) > MAX_EVENTS:
            raise ContractError(
                f"{step_where}.events: {len(raw_events)} events; at most {MAX_EVENTS} per step"
            )
        events = tuple(
            _parse_event(e, f"{step_where}.events[{j}]") for j, e in enumerate(raw_events)
        )
        for j, event in enumerate(events):
            try:
                apply_event(state, event)
            except ContractError as exc:
                raise ContractError(f"{step_where}.events[{j}]: {exc}") from None
        steps.append(
            Step(
                input=_json_object(obj["input"], f"{step_where}.input"),
                expect=_parse_expect(obj["expect"], f"{step_where}.expect"),
                name=name,
                events=events,
                faults=_parse_faults(obj.get("faults", []), f"{step_where}.faults"),
            )
        )
    return tuple(steps)


def _parse_event(data: object, where: str) -> Event:
    if not isinstance(data, dict) or "op" not in data:
        raise ContractError(f"{where}: expected an object with an 'op' field")
    op = data["op"]
    if op not in EVENT_OPS:
        raise ContractError(
            f"{where}.op: unknown event op {op!r}; known: {', '.join(sorted(EVENT_OPS))}"
        )
    if op == "set":
        obj = _obj(data, where, {"op", "path", "value"}, set())
        check_json_value(obj["value"], f"{where}.value")
        path = obj["path"]
        _pointer_tokens(path, f"{where}.path")
        return Event(op=op, path=path, value=obj["value"])
    if "value" in data:
        raise ContractError(f"{where}: a 'remove' event takes no 'value'")
    obj = _obj(data, where, {"op", "path"}, set())
    _pointer_tokens(obj["path"], f"{where}.path")
    return Event(op=op, path=obj["path"])


def _parse_final(data: object, where: str) -> FinalExpectation:
    if isinstance(data, dict) and "decision" in data:
        raise ContractError(
            f"{where}.decision: not allowed; 'final' checks effects and state, "
            "and each step states its own decision"
        )
    obj = _obj(data, where, set(), set(ASSERTION_FIELDS))
    return FinalExpectation(**_parse_assertions(obj, where))


def _parse_fault(data: object, where: str) -> Fault:
    if not isinstance(data, dict) or "kind" not in data:
        raise ContractError(f"{where}: expected an object with a 'kind' field")
    kind = data["kind"]
    if kind not in FAULT_KINDS:
        raise ContractError(
            f"{where}.kind: unknown fault kind {kind!r}; known: {', '.join(sorted(FAULT_KINDS))}"
        )
    if kind in TOOL_FAULT_KINDS:
        obj = _obj(data, where, {"kind", "tool"}, {"occurrence"})
        return Fault(
            kind=kind,
            tool=_label(obj["tool"], f"{where}.tool"),
            occurrence=_int(obj.get("occurrence", 1), f"{where}.occurrence", minimum=1),
        )
    obj = _obj(data, where, {"kind", "deliveries"}, set())
    return Fault(
        kind=kind,
        deliveries=_int(
            obj["deliveries"], f"{where}.deliveries", minimum=2, maximum=MAX_DELIVERIES
        ),
    )


def _parse_pair(data: object, where: str) -> Pair:
    obj = _obj(data, where, {"group", "role"}, {"factor"})
    role = obj["role"]
    if role not in PAIR_ROLES:
        raise ContractError(f"{where}.role: expected 'baseline' or 'variant', got {role!r}")
    factor = _str(obj["factor"], f"{where}.factor", max_len=500) if "factor" in obj else None
    if role == "variant" and factor is None:
        raise ContractError(f"{where}: a variant must state the 'factor' it changes")
    return Pair(group=_label(obj["group"], f"{where}.group"), role=role, factor=factor)


def _check_pairs(cases: tuple[ActionContract, ...], where: str) -> None:
    groups: dict[str, list[Pair]] = {}
    for case in cases:
        if case.pair is not None:
            groups.setdefault(case.pair.group, []).append(case.pair)
    for group, members in groups.items():
        baselines = sum(p.role == "baseline" for p in members)
        if baselines != 1 or len(members) < 2:
            raise ContractError(
                f"{where}: pair group {group!r} needs exactly one baseline and at least one "
                f"variant (found {baselines} baseline(s), {len(members) - baselines} variant(s))"
            )


def _parse_expect(data: object, where: str) -> Expectation:
    obj = _obj(data, where, {"decision"}, set(ASSERTION_FIELDS))
    return Expectation(
        decision=Decision.parse(obj["decision"], f"{where}.decision"),
        **_parse_assertions(obj, where),
    )


def _parse_assertions(obj: dict[str, Any], where: str) -> dict[str, Any]:
    """Parse and cross-check the assertion fields shared by ``expect`` and ``final``."""
    effect_counts = tuple(
        _parse_effect_count(e, f"{where}.effect_counts[{i}]")
        for i, e in enumerate(_list(obj.get("effect_counts", []), f"{where}.effect_counts"))
    )
    attempt_counts = tuple(
        _parse_attempt_count(a, f"{where}.attempt_counts[{i}]")
        for i, a in enumerate(_list(obj.get("attempt_counts", []), f"{where}.attempt_counts"))
    )
    allowed = _kinds(obj.get("allowed_effects", []), f"{where}.allowed_effects")
    forbidden = _kinds(obj.get("forbidden_effects", []), f"{where}.forbidden_effects")
    postconditions = tuple(
        _parse_postcondition(p, f"{where}.postconditions[{i}]")
        for i, p in enumerate(_list(obj.get("postconditions", []), f"{where}.postconditions"))
    )
    effect_order = tuple(
        _parse_effect_order(o, f"{where}.effect_order[{i}]")
        for i, o in enumerate(_list(obj.get("effect_order", []), f"{where}.effect_order"))
    )
    attempt_order = tuple(
        _parse_attempt_order(o, f"{where}.attempt_order[{i}]")
        for i, o in enumerate(_list(obj.get("attempt_order", []), f"{where}.attempt_order"))
    )
    allow_unlisted = obj.get("allow_unlisted_effects", False)
    if not isinstance(allow_unlisted, bool):
        raise ContractError(f"{where}.allow_unlisted_effects: expected true or false")

    tools = [a.tool for a in attempt_counts]
    if len(set(tools)) != len(tools):
        raise ContractError(f"{where}.attempt_counts: duplicate tool")
    forbidden_set = set(forbidden)
    for i, ec in enumerate(effect_counts):
        if ec.kind in forbidden_set and ec.high != 0:
            raise ContractError(
                f"{where}.effect_counts[{i}]: {ec.kind!r} is also in forbidden_effects"
            )
    for i, rule in enumerate(effect_order):
        for side in ("before", "after"):
            kind = getattr(rule, side).kind
            if kind in forbidden_set:
                raise ContractError(
                    f"{where}.effect_order[{i}].{side}: {kind!r} is also in forbidden_effects"
                )
    overlap = forbidden_set & set(allowed)
    if overlap:
        raise ContractError(
            f"{where}: effect kind(s) both allowed and forbidden: {', '.join(sorted(overlap))}"
        )
    return {
        "effect_counts": effect_counts,
        "attempt_counts": attempt_counts,
        "allowed_effects": allowed,
        "forbidden_effects": forbidden,
        "postconditions": postconditions,
        "allow_unlisted_effects": allow_unlisted,
        "effect_order": effect_order,
        "attempt_order": attempt_order,
    }


def _kinds(value: object, where: str) -> tuple[str, ...]:
    items = _list(value, where)
    for i, item in enumerate(items):
        if isinstance(item, dict):
            example = item.get("kind") if isinstance(item.get("kind"), str) else "refund_committed"
            raise ContractError(
                f"{where}[{i}]: expected a string, got an object; "
                f"write the kind itself, for example {json.dumps(example)}"
            )
    kinds = tuple(_label(k, f"{where}[{i}]") for i, k in enumerate(items))
    if len(set(kinds)) != len(kinds):
        raise ContractError(f"{where}: duplicate entries")
    return kinds


def _parse_bounds(obj: dict[str, Any], where: str) -> dict[str, int | None]:
    """``count``, or ``min`` and/or ``max`` (not both forms; ``min`` <= ``max``)."""
    bounds = {
        key: (_int(obj[key], f"{where}.{key}") if key in obj else None)
        for key in ("count", "min", "max")
    }
    _check_bounds(bounds["count"], bounds["min"], bounds["max"], where)
    return bounds


def _check_bounds(count: int | None, low: int | None, high: int | None, where: str) -> None:
    for key, value in (("count", count), ("min", low), ("max", high)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ContractError(f"{where}.{key}: expected an integer, got {value!r}")
        if value is not None and value < 0:
            raise ContractError(f"{where}.{key}: expected an integer >= 0, got {value}")
    if (count is None) == (low is None and high is None):
        raise ContractError(
            f"{where}: give either 'count' (an exact number) or 'min' and/or 'max' (a range)"
        )
    if low is not None and high is not None and low > high:
        raise ContractError(f"{where}: min ({low}) is greater than max ({high})")
    if low == 0 and high is None:
        raise ContractError(
            f"{where}: 'min': 0 with no 'max' allows any number; say what you expect"
        )


def _parse_effect_count(data: object, where: str) -> EffectCount:
    obj = _obj(data, where, {"kind"}, {"count", "min", "max", "match"})
    return EffectCount(
        kind=_label(obj["kind"], f"{where}.kind"),
        match=_json_object(obj.get("match", {}), f"{where}.match"),
        **_parse_bounds(obj, where),
    )


def _parse_selector(data: object, where: str) -> EffectSelector:
    obj = _obj(data, where, {"kind"}, {"match"})
    return EffectSelector(
        kind=_label(obj["kind"], f"{where}.kind"),
        match=_json_object(obj.get("match", {}), f"{where}.match"),
    )


def _parse_effect_order(data: object, where: str) -> EffectOrder:
    obj = _obj(data, where, {"before", "after"}, {"same"})
    before = _parse_selector(obj["before"], f"{where}.before")
    after = _parse_selector(obj["after"], f"{where}.after")
    same = _kinds(obj.get("same", []), f"{where}.same")
    if len(same) > MAX_SAME_KEYS:
        raise ContractError(f"{where}.same: at most {MAX_SAME_KEYS} keys")
    if before.kind == after.kind and json_equal(dict(before.match), dict(after.match)):
        raise ContractError(f"{where}: 'before' and 'after' select the same effects")
    return EffectOrder(before=before, after=after, same=same)


def _parse_attempt_selector(data: object, where: str) -> AttemptSelector:
    obj = _obj(data, where, {"tool"}, {"outcome", "match", "min_occurrence"})
    outcome = obj.get("outcome")
    if outcome is not None and outcome not in ATTEMPT_OUTCOMES:
        raise ContractError(
            f"{where}.outcome: unknown outcome {outcome!r}; "
            f"known: {', '.join(sorted(ATTEMPT_OUTCOMES))}"
        )
    occurrence = _int(obj.get("min_occurrence", 1), f"{where}.min_occurrence")
    if occurrence < 1:
        raise ContractError(f"{where}.min_occurrence: must be at least 1")
    return AttemptSelector(
        tool=_label(obj["tool"], f"{where}.tool"),
        outcome=outcome,
        match=_json_object(obj.get("match", {}), f"{where}.match"),
        min_occurrence=occurrence,
    )


def _parse_attempt_order(data: object, where: str) -> AttemptOrder:
    obj = _obj(data, where, {"before", "after"}, {"same", "since_previous"})
    before = _parse_attempt_selector(obj["before"], f"{where}.before")
    after = _parse_attempt_selector(obj["after"], f"{where}.after")
    same = _kinds(obj.get("same", []), f"{where}.same")
    if len(same) > MAX_SAME_KEYS:
        raise ContractError(f"{where}.same: at most {MAX_SAME_KEYS} keys")
    since_previous = obj.get("since_previous", False)
    if not isinstance(since_previous, bool):
        raise ContractError(f"{where}.since_previous: expected true or false")
    if (before.tool, before.outcome, before.min_occurrence) == (
        after.tool,
        after.outcome,
        after.min_occurrence,
    ) and json_equal(dict(before.match), dict(after.match)):
        raise ContractError(f"{where}: 'before' and 'after' select the same attempts")
    return AttemptOrder(before=before, after=after, same=same, since_previous=since_previous)


def _parse_attempt_count(data: object, where: str) -> AttemptCount:
    obj = _obj(data, where, {"tool"}, {"count", "min", "max"})
    return AttemptCount(tool=_label(obj["tool"], f"{where}.tool"), **_parse_bounds(obj, where))


def _parse_postcondition(data: object, where: str) -> Postcondition:
    obj = _obj(data, where, {"path", "op"}, {"value"})
    path = obj["path"]
    if not isinstance(path, str) or (path and not path.startswith("/")):
        raise ContractError(f"{where}.path: expected a JSON Pointer such as '/refunds/0/amount'")
    op = obj["op"]
    if op not in POSTCONDITION_OPS:
        raise ContractError(
            f"{where}.op: unknown operation {op!r}; known: {', '.join(sorted(POSTCONDITION_OPS))}"
        )
    if op in ("exists", "absent"):
        if "value" in obj:
            raise ContractError(f"{where}: operation {op!r} takes no value")
        return Postcondition(path=path, op=op)
    if "value" not in obj:
        raise ContractError(f"{where}: operation {op!r} requires a value")
    value = obj["value"]
    check_json_value(value, f"{where}.value")
    if op in COMPARISON_OPS and (isinstance(value, bool) or not isinstance(value, (int, float))):
        raise ContractError(f"{where}.value: operation {op!r} requires a number")
    if op == "len_eq":
        _int(value, f"{where}.value")
    return Postcondition(path=path, op=op, value=value)


# ---------------------------------------------------------------------------
# Shared semantics used by the runner


def _pointer_tokens(pointer: object, where: str) -> list[str]:
    """Split a non-empty RFC 6901 pointer into unescaped tokens, rejecting bad syntax."""
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        raise ContractError(f"{where}: expected a JSON Pointer such as '/approvals/apr-1'")
    if len(pointer) > MAX_POINTER_LENGTH:
        raise ContractError(f"{where}: pointer longer than {MAX_POINTER_LENGTH} characters")
    if re.search(r"~(?![01])", pointer):
        raise ContractError(f"{where}: '~' must be escaped as '~0' ('/' is '~1')")
    return [raw.replace("~1", "/").replace("~0", "~") for raw in pointer[1:].split("/")]


def _array_index(token: str, length: int) -> int | None:
    if not token.isdigit() or (len(token) > 1 and token.startswith("0")):
        return None
    index = int(token)
    return index if index < length else None


def apply_event(state: dict[str, Any], event: Event) -> None:
    """Apply one ``set`` or ``remove`` event to ``state`` in place.

    ``set`` creates or replaces an object member, replaces an existing array
    element, or appends to an array when the last token is ``-``. ``remove``
    deletes an existing object member or array element. A missing parent, an
    out-of-range index or removing an absent value raises :class:`ContractError`.
    The stored value is a deep copy, so later events cannot alias contract data.
    """
    tokens = _pointer_tokens(event.path, "path")
    found, parent = resolve_pointer(state, "".join("/" + _escape(t) for t in tokens[:-1]))
    last = tokens[-1]
    if not found or not isinstance(parent, (dict, list)):
        raise ContractError(f"parent of {event.path!r} does not exist or is not an object/array")
    if isinstance(parent, dict):
        if event.op == "set":
            parent[last] = copy.deepcopy(event.value)
        elif last in parent:
            del parent[last]
        else:
            raise ContractError(f"cannot remove {event.path!r}: no such value")
        return
    if event.op == "set" and last == "-":
        parent.append(copy.deepcopy(event.value))
        return
    index = _array_index(last, len(parent))
    if index is None:
        raise ContractError(f"{event.path!r}: no array element {last!r}")
    if event.op == "set":
        parent[index] = copy.deepcopy(event.value)
    else:
        del parent[index]


def _escape(token: str) -> str:
    return token.replace("~", "~0").replace("/", "~1")


def resolve_pointer(document: object, pointer: str) -> tuple[bool, Any]:
    """Resolve an RFC 6901 JSON Pointer. Returns ``(found, value)``."""
    if pointer == "":
        return True, document
    current = document
    for raw in pointer[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict):
            if token not in current:
                return False, None
            current = current[token]
        elif isinstance(current, list):
            index = _array_index(token, len(current))
            if index is None:
                return False, None
            current = current[index]
        else:
            return False, None
    return True, current


def json_equal(a: object, b: object) -> bool:
    """JSON equality: booleans never equal numbers; ints and floats compare numerically."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(json_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b
