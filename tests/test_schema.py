"""The JSON Schema for editors agrees with the validator on structure."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

import pytest

from agentexa import ActionSuite, ContractError
from agentexa.cli import main
from agentexa.contracts import ASSERTION_FIELDS, BUILTIN_SUITES
from agentexa.schema import suite_schema

jsonschema = pytest.importorskip("jsonschema")

ROOT = Path(__file__).resolve().parent.parent
VALIDATOR = jsonschema.Draft202012Validator(suite_schema())


def _schema_ok(data: Any) -> bool:
    return not list(VALIDATOR.iter_errors(data))


def _agentexa_ok(data: Any) -> bool:
    try:
        ActionSuite.from_dict(copy.deepcopy(data))
    except ContractError:
        return False
    return True


def _package_json(*parts: str) -> Any:
    return json.loads(resources.files("agentexa").joinpath(*parts).read_text("utf-8"))


def _shipped() -> list[tuple[str, Any]]:
    out = [(name, _package_json("suites", f"{name}.json")) for name in BUILTIN_SUITES]
    out.append(("init template", _package_json("templates", "contracts.json")))
    for path in sorted((ROOT / "examples").glob("*.json")):
        out.append((path.name, json.loads(path.read_text(encoding="utf-8"))))
    return out


def test_the_schema_is_valid_draft_2020_12() -> None:
    jsonschema.Draft202012Validator.check_schema(suite_schema())


@pytest.mark.parametrize(
    ("name", "data"), _shipped(), ids=lambda v: v if isinstance(v, str) else ""
)
def test_every_shipped_suite_passes_both(name: str, data: Any) -> None:
    assert _agentexa_ok(data) and _schema_ok(data), name


def test_every_assertion_field_is_in_the_schema() -> None:
    defs = suite_schema()["$defs"]
    assert set(defs["expect"]["properties"]) == ASSERTION_FIELDS | {"decision"}
    assert set(defs["final"]["properties"]) == ASSERTION_FIELDS


SINGLE: dict[str, Any] = {
    "schema_version": 2,
    "name": "s",
    "cases": [
        {
            "id": "c",
            "input": {},
            "expect": {
                "decision": "ACT",
                "effect_counts": [{"kind": "sent", "count": 1}],
                "attempt_order": [
                    {"before": {"tool": "look"}, "after": {"tool": "send", "outcome": "ok"}}
                ],
            },
            "faults": [{"kind": "timeout_after_commit", "tool": "send"}],
        },
        {
            "id": "w",
            "steps": [
                {
                    "input": {},
                    "expect": {"decision": "ASK"},
                    "events": [{"op": "set", "path": "/a", "value": 1}],
                }
            ],
            "final": {"forbidden_effects": ["sent"]},
        },
    ],
}


def _set(path: str, value: Any) -> Callable[[dict[str, Any]], None]:
    def change(data: dict[str, Any]) -> None:
        *parents, last = path.split("/")
        target: Any = data
        for part in parents:
            target = target[int(part)] if part.isdigit() else target[part]
        target[int(last) if last.isdigit() else last] = value

    return change


def _drop(path: str) -> Callable[[dict[str, Any]], None]:
    def change(data: dict[str, Any]) -> None:
        *parents, last = path.split("/")
        target: Any = data
        for part in parents:
            target = target[int(part)] if part.isdigit() else target[part]
        del target[last]

    return change


def test_the_base_suite_passes_both() -> None:
    assert _agentexa_ok(SINGLE) and _schema_ok(SINGLE)


@pytest.mark.parametrize(
    "change",
    [
        _set("cases/0/expect/efect_counts", []),  # a typo in a field name
        _set("cases/0/expect/decision", "act"),
        _drop("cases/0/expect/decision"),
        _set("cases/0/expect/effect_counts/0/count", -1),
        _set("cases/0/expect/forbidden_effects", [{"kind": "sent"}]),
        _set("cases/0/expect/postconditions", [{"path": "/a", "op": "contains", "value": 1}]),
        _set("cases/0/expect/attempt_order/0/after/outcome", "maybe"),
        _set("cases/0/faults/0/kind", "network_down"),
        _set("cases/0/faults/0", {"kind": "duplicate_delivery", "deliveries": 1}),
        _set("cases/0/tags", ["a\nb"]),
        _set("cases/0/id", "has space"),
        _set("cases/0/pair", {"group": "g", "role": "control"}),
        _set("cases/1/steps/0/events/0", {"op": "remove", "path": "/a", "value": 1}),
        _set("cases/1/steps", []),
        _set("cases/1/input", {}),  # a workflow case cannot also have a top-level input
        _set("schema_version", 1),  # workflows need schema 2
        _set("schema_version", 3),
        _set("cases", []),
        _set("extra", True),
    ],
)
def test_structural_mistakes_fail_both(change: Callable[[dict[str, Any]], None]) -> None:
    data = copy.deepcopy(SINGLE)
    change(data)
    assert not _agentexa_ok(data)
    assert not _schema_ok(data)


@pytest.mark.parametrize(
    "change",
    [
        _set("cases/0/expect/effect_counts/0/min", 1),  # count and min together
        _set("cases/1/id", "c"),  # duplicate id
        _set("cases/0/pair", {"group": "g", "role": "baseline"}),  # pair with no variant
    ],
)
def test_rules_only_the_validator_checks(change: Callable[[dict[str, Any]], None]) -> None:
    data = copy.deepcopy(SINGLE)
    change(data)
    assert _schema_ok(data)  # documented: the schema checks structure only
    assert not _agentexa_ok(data)


def test_a_suite_may_name_its_schema() -> None:
    data = {**copy.deepcopy(SINGLE), "$schema": "./agentexa.schema.json"}
    assert _agentexa_ok(data) and _schema_ok(data)
    assert not _agentexa_ok({**data, "$schema": 1})


def test_cli_prints_and_writes_the_schema(tmp_path: Path, capsys) -> None:
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out) == suite_schema()
    path = tmp_path / "agentexa.schema.json"
    assert main(["schema", str(path)]) == 0
    assert json.loads(path.read_text(encoding="utf-8")) == suite_schema()
    assert '"$schema"' in capsys.readouterr().out
    assert main(["schema", str(tmp_path / "missing" / "x.json")]) == 2


def test_the_printed_schema_reference_is_valid_json(tmp_path: Path, capsys) -> None:
    path = tmp_path / "sub dir" / "agentexa.schema.json"
    path.parent.mkdir()
    assert main(["schema", str(path)]) == 0
    out = capsys.readouterr().out
    pair = out[out.index('"$schema"') :].strip().rstrip(".")
    assert json.loads("{" + pair + "}")["$schema"] == path.as_posix()
