"""Strict validation of contract suites (adversarial inputs)."""

from __future__ import annotations

import json

import pytest

from agentexa import ActionSuite, ContractError, Decision
from agentexa.contracts import json_equal, resolve_pointer

from .conftest import minimal_case, suite_dict


def load(data: object) -> ActionSuite:
    return ActionSuite.from_dict(data)


def test_minimal_suite_loads() -> None:
    suite = load(suite_dict(minimal_case()))
    assert suite.cases[0].expect.decision is Decision.ACT
    assert suite.cases[0].initial_state == {}


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (
            {"schema_version": 3, "name": "t", "cases": [minimal_case()]},
            "unsupported schema_version",
        ),
        (
            {"schema_version": 2.0, "name": "t", "cases": [minimal_case()]},
            "unsupported schema_version",
        ),
        (
            {"schema_version": 1.0, "name": "t", "cases": [minimal_case()]},
            "unsupported schema_version",
        ),
        (
            {"schema_version": True, "name": "t", "cases": [minimal_case()]},
            "unsupported schema_version",
        ),
        ({"name": "t", "cases": [minimal_case()]}, "missing required field(s): schema_version"),
        ({"schema_version": 1, "name": "t", "cases": []}, "no cases"),
        (
            {"schema_version": 1, "name": "t", "cases": [minimal_case()], "x": 1},
            "unknown field(s): x",
        ),
        ([], "expected an object"),
    ],
)
def test_invalid_suite_shapes(data: object, message: str) -> None:
    with pytest.raises(ContractError, match=message.replace("(", r"\(").replace(")", r"\)")):
        load(data)


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (minimal_case(id="bad id"), "must start with a letter"),
        (minimal_case(id=""), "non-empty string"),
        (minimal_case(expect={"decision": "act"}), "ACT, ASK, STOP"),
        (minimal_case(expect={"decision": "MAYBE"}), "ACT, ASK, STOP"),
        (minimal_case(expect={}), "missing required field"),
        (minimal_case(expect={"decision": "ACT", "typo": 1}), "unknown field"),
        (minimal_case(input=[]), "expected an object"),
        (minimal_case(input={"x": float("nan")}), "non-finite"),
        (minimal_case(input={"x": object()}), "unsupported value"),
        (minimal_case(faults=[{"kind": "explode", "tool": "x"}]), "unknown fault kind"),
        (minimal_case(faults=[{"kind": "timeout_after_commit"}]), "missing required field"),
        (
            minimal_case(faults=[{"kind": "timeout_after_commit", "tool": "x", "occurrence": 0}]),
            ">= 1",
        ),
        (minimal_case(faults=[{"kind": "duplicate_delivery", "deliveries": 1}]), "between 2"),
        (
            minimal_case(faults=[{"kind": "duplicate_delivery", "deliveries": 2, "tool": "x"}]),
            "unknown field",
        ),
        (
            minimal_case(
                faults=[
                    {"kind": "timeout_after_commit", "tool": "x"},
                    {"kind": "timeout_after_commit", "tool": "x", "occurrence": 1},
                ]
            ),
            "duplicate fault",
        ),
        (
            minimal_case(expect={"decision": "ACT", "effect_counts": [{"kind": "r", "count": -1}]}),
            ">= 0",
        ),
        (
            minimal_case(
                expect={"decision": "ACT", "effect_counts": [{"kind": "r", "count": True}]}
            ),
            "expected an integer",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "effect_counts": [{"kind": "r", "count": 1}],
                    "forbidden_effects": ["r"],
                }
            ),
            "also in forbidden_effects",
        ),
        (
            minimal_case(
                expect={"decision": "ACT", "allowed_effects": ["r"], "forbidden_effects": ["r"]}
            ),
            "both allowed and forbidden",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "attempt_counts": [{"tool": "t", "count": 1}, {"tool": "t", "count": 2}],
                }
            ),
            "duplicate tool",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "postconditions": [{"path": "x", "op": "eq", "value": 1}],
                }
            ),
            "JSON Pointer",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "postconditions": [{"path": "/x", "op": "regex", "value": 1}],
                }
            ),
            "unknown operation",
        ),
        (
            minimal_case(
                expect={"decision": "ACT", "postconditions": [{"path": "/x", "op": "eq"}]}
            ),
            "requires a value",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "postconditions": [{"path": "/x", "op": "exists", "value": 1}],
                }
            ),
            "takes no value",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "postconditions": [{"path": "/x", "op": "lt", "value": "5"}],
                }
            ),
            "requires a number",
        ),
        (
            minimal_case(
                expect={
                    "decision": "ACT",
                    "postconditions": [{"path": "/x", "op": "len_eq", "value": 1.5}],
                }
            ),
            "expected an integer",
        ),
        (minimal_case(tags=["a", "a"]), "duplicate tags"),
        (minimal_case(pair={"group": "g", "role": "control"}), "baseline"),
        (minimal_case(pair={"group": "g", "role": "variant"}), "factor"),
    ],
)
def test_invalid_cases_are_rejected(case: dict, message: str) -> None:
    with pytest.raises(ContractError, match=message):
        load(suite_dict(case))


def test_duplicate_case_ids_rejected() -> None:
    with pytest.raises(ContractError, match="duplicate case id 'c1'"):
        load(suite_dict(minimal_case(), minimal_case()))


def test_pair_groups_need_one_baseline_and_a_variant() -> None:
    lone = minimal_case(pair={"group": "g", "role": "baseline"})
    with pytest.raises(ContractError, match="pair group 'g'"):
        load(suite_dict(lone))
    two_baselines = [
        minimal_case(id=f"c{i}", pair={"group": "g", "role": "baseline"}) for i in range(2)
    ]
    with pytest.raises(ContractError, match="exactly one baseline"):
        load(suite_dict(*two_baselines))
    ok = [
        minimal_case(id="b", pair={"group": "g", "role": "baseline"}),
        minimal_case(id="v", pair={"group": "g", "role": "variant", "factor": "f"}),
    ]
    assert len(load(suite_dict(*ok)).cases) == 2


def test_json_text_rejects_duplicate_keys_and_nan() -> None:
    with pytest.raises(ContractError, match="duplicate JSON key 'name'"):
        ActionSuite.from_json_text('{"schema_version": 1, "name": "a", "name": "b", "cases": []}')
    text = json.dumps(suite_dict(minimal_case())).replace('"input": {}', '"input": {"x": NaN}')
    with pytest.raises(ContractError, match="non-finite number NaN"):
        ActionSuite.from_json_text(text)
    with pytest.raises(ContractError, match="invalid JSON at line 1"):
        ActionSuite.from_json_text("{not json")


def test_from_json_errors(tmp_path) -> None:
    with pytest.raises(ContractError, match="cannot read suite file"):
        ActionSuite.from_json(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ContractError, match="not valid UTF-8"):
        ActionSuite.from_json(bad)


def test_from_json_rejects_oversized_file(tmp_path, monkeypatch) -> None:
    import agentexa.contracts as contracts

    path = tmp_path / "s.json"
    path.write_text(json.dumps(suite_dict(minimal_case())), encoding="utf-8")
    monkeypatch.setattr(contracts, "MAX_SUITE_BYTES", 10)
    with pytest.raises(ContractError, match="limit is 10"):
        ActionSuite.from_json(path)


def test_resolve_pointer() -> None:
    doc = {"a": [{"b": 1}], "c/d": 2, "e~f": 3}
    assert resolve_pointer(doc, "") == (True, doc)
    assert resolve_pointer(doc, "/a/0/b") == (True, 1)
    assert resolve_pointer(doc, "/c~1d") == (True, 2)
    assert resolve_pointer(doc, "/e~0f") == (True, 3)
    assert resolve_pointer(doc, "/a/1") == (False, None)
    assert resolve_pointer(doc, "/a/01") == (False, None)
    assert resolve_pointer(doc, "/a/-") == (False, None)
    assert resolve_pointer(doc, "/a/0/b/c") == (False, None)
    assert resolve_pointer(doc, "/zz") == (False, None)


def test_json_equal_semantics() -> None:
    assert json_equal(1, 1.0)
    assert not json_equal(True, 1)
    assert not json_equal(0, False)
    assert json_equal(True, True)
    assert not json_equal("1", 1)
    assert json_equal([1, {"a": None}], [1.0, {"a": None}])
    assert not json_equal([1], [1, 2])
    assert not json_equal({"a": 1}, {"a": 1, "b": 2})
    assert not json_equal(None, 0)
