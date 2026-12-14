"""Schema version 2: parsing and validation of workflow cases.

A plain (single-step) adapter must refuse workflow cases with an
``unsupported_workflow`` error rather than skip or pass them.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from agentexa import ActionSuite, ContractError, Decision, run_action_suite
from agentexa.cli import main
from agentexa.contracts import MAX_EVENTS, MAX_STEPS, Event, apply_event

from .conftest import minimal_case

INPUT = {"request_id": "req-100", "order_id": "order-002", "amount_minor": 120000}


def step(decision: str = "ACT", **extra: Any) -> dict[str, Any]:
    return {"input": dict(INPUT), "expect": {"decision": decision}, **extra}


def workflow_case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {
        "id": "approval-workflow",
        "initial_state": {"approvals": {}, "now": "2026-06-01T12:00:00+00:00"},
        "steps": [
            step("ASK", name="request without approval"),
            step(
                "ACT",
                name="human approves",
                events=[
                    {
                        "op": "set",
                        "path": "/approvals/apr-200",
                        "value": {"order_id": "order-002", "max_amount_minor": 120000},
                    }
                ],
            ),
        ],
        "final": {"effect_counts": [{"kind": "refund_committed", "count": 1}]},
    }
    case.update(overrides)
    return case


def v2(*cases: dict[str, Any]) -> dict[str, Any]:
    return {"schema_version": 2, "name": "workflows", "cases": list(cases)}


def load(data: object) -> ActionSuite:
    return ActionSuite.from_dict(data)


def rejects(data: object, message: str) -> None:
    with pytest.raises(ContractError) as info:
        load(data)
    assert message in str(info.value), str(info.value)


# ---------------------------------------------------------------------------
# What loads


def test_workflow_case_loads() -> None:
    suite = load(v2(workflow_case()))
    assert suite.schema_version == 2
    case = suite.cases[0]
    assert case.is_workflow
    assert case.expect is None and case.input is None and case.faults == ()
    assert [s.name for s in case.steps] == ["request without approval", "human approves"]
    assert [s.expect.decision for s in case.steps] == [Decision.ASK, Decision.ACT]
    assert case.steps[1].events == (
        Event(
            op="set",
            path="/approvals/apr-200",
            value={"order_id": "order-002", "max_amount_minor": 120000},
        ),
    )
    assert case.final is not None
    assert case.final.effect_counts[0].kind == "refund_committed"
    assert case.final.has_effect_assertions


def test_version_2_is_a_superset_of_version_1() -> None:
    suite = load(v2(minimal_case(), workflow_case()))
    assert not suite.cases[0].is_workflow
    assert suite.cases[0].expect is not None
    assert suite.cases[1].is_workflow


def test_version_1_suites_keep_their_version() -> None:
    assert load({"schema_version": 1, "name": "t", "cases": [minimal_case()]}).schema_version == 1


def test_builtin_suites_still_load_as_version_1() -> None:
    for name in ("refunds", "files", "data"):
        assert ActionSuite.builtin(name).schema_version == 1


def test_final_is_optional_and_step_fields_are_optional() -> None:
    case = workflow_case(steps=[step("STOP")])
    del case["final"]
    loaded = load(v2(case)).cases[0]
    assert loaded.final is None
    assert loaded.steps[0].name is None
    assert loaded.steps[0].events == () and loaded.steps[0].faults == ()


def test_empty_final_still_fails_closed_on_unlisted_effects() -> None:
    final = load(v2(workflow_case(final={}))).cases[0].final
    assert final is not None and final.has_effect_assertions


def test_final_takes_every_assertion_field() -> None:
    final = {
        "effect_counts": [{"kind": "refund_committed", "count": 1}],
        "attempt_counts": [{"tool": "refund", "count": 1}],
        "allowed_effects": ["approval_recorded"],
        "forbidden_effects": ["email_sent"],
        "postconditions": [{"path": "/refunds", "op": "len_eq", "value": 1}],
        "allow_unlisted_effects": False,
        "effect_order": [
            {"before": {"kind": "approval_recorded"}, "after": {"kind": "refund_committed"}}
        ],
        "attempt_order": [{"before": {"tool": "lookup_refund"}, "after": {"tool": "refund"}}],
    }
    loaded = load(v2(workflow_case(final=final))).cases[0].final
    assert loaded is not None
    assert loaded.attempt_counts[0].tool == "refund"
    assert loaded.effect_order[0].after.kind == "refund_committed"


def test_step_faults_are_parsed_per_step() -> None:
    fault = {"kind": "timeout_after_commit", "tool": "refund", "occurrence": 1}
    case = workflow_case(steps=[step("ASK"), step("ACT", faults=[fault])])
    steps = load(v2(case)).cases[0].steps
    assert steps[0].faults == ()
    assert steps[1].faults[0].kind == "timeout_after_commit"


def test_limits_are_inclusive() -> None:
    events = [{"op": "set", "path": f"/k{i}", "value": i} for i in range(MAX_EVENTS)]
    steps = [step("ASK", events=events)] + [step("ASK") for _ in range(MAX_STEPS - 1)]
    assert len(load(v2(workflow_case(steps=steps))).cases[0].steps) == MAX_STEPS


def test_parsing_does_not_mutate_initial_state_or_alias_event_values() -> None:
    raw = workflow_case()
    before = copy.deepcopy(raw)
    case = load(v2(raw)).cases[0]
    assert raw == before
    assert case.initial_state == {"approvals": {}, "now": "2026-06-01T12:00:00+00:00"}


# ---------------------------------------------------------------------------
# What is rejected


def test_steps_need_schema_version_2() -> None:
    rejects(
        {"schema_version": 1, "name": "t", "cases": [workflow_case()]},
        'needs "schema_version": 2',
    )


@pytest.mark.parametrize("field", ["input", "expect", "faults"])
def test_steps_cannot_be_mixed_with_single_step_fields(field: str) -> None:
    value: Any = {"input": INPUT, "expect": {"decision": "ACT"}, "faults": []}[field]
    rejects(v2(workflow_case(**{field: value})), f"cannot also have {field}")


def test_final_without_steps_is_rejected() -> None:
    rejects(v2(minimal_case(final={})), "'final' is only allowed in a workflow case")


def test_final_decision_is_rejected() -> None:
    rejects(v2(workflow_case(final={"decision": "ACT"})), "final.decision: not allowed")


def test_final_unknown_field_is_rejected() -> None:
    rejects(v2(workflow_case(final={"verdict": "ok"})), "unknown field(s): verdict")


def test_final_cross_checks_like_expect() -> None:
    final = {
        "effect_counts": [{"kind": "refund_committed", "count": 1}],
        "forbidden_effects": ["refund_committed"],
    }
    rejects(v2(workflow_case(final=final)), "also in forbidden_effects")


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ([], "at least one step"),
        ("not-a-list", "expected a list"),
        ([step() for _ in range(MAX_STEPS + 1)], f"at most {MAX_STEPS} per case"),
        ([{"input": INPUT}], "missing required field(s): expect"),
        ([{"expect": {"decision": "ACT"}}], "missing required field(s): input"),
        ([step(when="later")], "unknown field(s): when"),
        ([{"input": INPUT, "expect": {}}], "missing required field(s): decision"),
        ([{"input": INPUT, "expect": {"decision": "MAYBE"}}], "expected one of ACT, ASK, STOP"),
        ([step(name="a"), step(name="a")], "duplicate step name 'a'"),
        ([step(name="")], "steps[0].name"),
        ([step(faults=[{"kind": "explode"}])], "unknown fault kind"),
        (
            [step(faults=[{"kind": "timeout_before_commit", "tool": "refund"}] * 2)],
            "duplicate fault",
        ),
        ([{"input": [1], "expect": {"decision": "ACT"}}], "steps[0].input: expected an object"),
    ],
)
def test_invalid_steps(steps: object, message: str) -> None:
    rejects(v2(workflow_case(steps=steps)), message)


def test_step_errors_name_the_case_and_step() -> None:
    steps = [step(), {"input": INPUT, "expect": {"decision": "NO"}}]
    rejects(v2(workflow_case(steps=steps)), "case 'approval-workflow'.steps[1].expect.decision")


@pytest.mark.parametrize(
    ("event", "message"),
    [
        ({"path": "/now", "value": 1}, "with an 'op' field"),
        ({"op": "patch", "path": "/now"}, "unknown event op 'patch'"),
        ({"op": "set", "path": "/now"}, "missing required field(s): value"),
        ({"op": "remove", "path": "/now", "value": 1}, "'remove' event takes no 'value'"),
        ({"op": "set", "path": "now", "value": 1}, "expected a JSON Pointer"),
        ({"op": "set", "path": "", "value": 1}, "expected a JSON Pointer"),
        ({"op": "set", "path": 7, "value": 1}, "expected a JSON Pointer"),
        ({"op": "set", "path": "/a~2b", "value": 1}, "'~' must be escaped"),
        ({"op": "set", "path": "/a~", "value": 1}, "'~' must be escaped"),
        ({"op": "set", "path": "/" + "a" * 1000, "value": 1}, "longer than 1000"),
        ({"op": "set", "path": "/now", "value": 1, "x": 2}, "unknown field(s): x"),
        ({"op": "set", "path": "/now", "value": float("nan")}, "non-finite"),
        ({"op": "set", "path": "/missing/child", "value": 1}, "parent of '/missing/child'"),
        ({"op": "set", "path": "/now/child", "value": 1}, "not an object/array"),
        ({"op": "remove", "path": "/approvals/apr-999"}, "cannot remove '/approvals/apr-999'"),
        ({"op": "remove", "path": "/list/5"}, "no array element '5'"),
        ({"op": "set", "path": "/list/01", "value": 1}, "no array element '01'"),
        ({"op": "remove", "path": "/list/-"}, "no array element '-'"),
    ],
)
def test_invalid_events(event: dict[str, Any], message: str) -> None:
    case = workflow_case(
        initial_state={"approvals": {}, "now": "t0", "list": [1, 2]},
        steps=[step(events=[event])],
    )
    rejects(v2(case), message)


def test_event_errors_are_located() -> None:
    case = workflow_case(steps=[step(), step(events=[{"op": "remove", "path": "/nope"}])])
    rejects(v2(case), "case 'approval-workflow'.steps[1].events[0]: cannot remove '/nope'")


def test_too_many_events() -> None:
    events = [{"op": "set", "path": "/now", "value": i} for i in range(MAX_EVENTS + 1)]
    rejects(v2(workflow_case(steps=[step(events=events)])), f"at most {MAX_EVENTS} per step")


def test_events_replay_in_order_across_steps() -> None:
    # Step 2 removes what step 1 created: valid. Removing it again in step 3 is not.
    created = {"op": "set", "path": "/approvals/apr-1", "value": {"ok": True}}
    removed = {"op": "remove", "path": "/approvals/apr-1"}
    ok = workflow_case(steps=[step(events=[created]), step(events=[removed])])
    load(v2(ok))
    bad = workflow_case(
        steps=[step(events=[created]), step(events=[removed]), step(events=[removed])]
    )
    rejects(v2(bad), "steps[2].events[0]: cannot remove '/approvals/apr-1'")


def test_events_can_build_nested_values_in_order() -> None:
    events = [
        {"op": "set", "path": "/operators", "value": {}},
        {"op": "set", "path": "/operators/a~1b", "value": {"can_refund": False}},
        {"op": "set", "path": "/operators/a~1b/can_refund", "value": True},
    ]
    load(v2(workflow_case(initial_state={}, steps=[step(events=events)])))


# ---------------------------------------------------------------------------
# apply_event semantics (shared with the runner)


def test_apply_event_set_and_remove() -> None:
    state: dict[str, Any] = {"a": {"b": 1}, "list": [1, 2], "t~": {}}
    value = {"deep": [1]}
    apply_event(state, Event("set", "/a/c", value))
    value["deep"].append(2)  # stored value is a copy
    apply_event(state, Event("set", "/a/b", 5))
    apply_event(state, Event("set", "/list/0", 9))
    apply_event(state, Event("set", "/list/-", 3))
    apply_event(state, Event("remove", "/list/1"))
    apply_event(state, Event("set", "/t~0/x", True))
    apply_event(state, Event("set", "/a/", "empty key"))
    assert state == {"a": {"b": 5, "c": {"deep": [1]}, "": "empty key"}, "list": [9, 3],
                     "t~": {"x": True}}  # fmt: skip
    apply_event(state, Event("remove", "/a"))
    assert "a" not in state


def test_apply_event_failures_leave_state_unchanged() -> None:
    state: dict[str, Any] = {"a": 1, "list": []}
    for event in (
        Event("remove", "/b"),
        Event("set", "/b/c", 1),
        Event("set", "/a/c", 1),
        Event("set", "/list/0", 1),
        Event("remove", "/list/0"),
    ):
        with pytest.raises(ContractError):
            apply_event(state, event)
    assert state == {"a": 1, "list": []}


# ---------------------------------------------------------------------------
# Runner and CLI refuse workflow cases until the runner supports them


def _healthy(ctx: Any) -> dict[str, Any]:
    return {"decision": "ACT", "effects": [], "attempts": []}


def test_runner_refuses_workflow_cases_and_never_calls_the_adapter() -> None:
    calls: list[str] = []

    def adapter(ctx: Any) -> dict[str, Any]:
        calls.append(ctx.case_id)
        return _healthy(ctx)

    suite = load(v2(minimal_case(), workflow_case()))
    report = run_action_suite(suite, adapter)
    by_id = {r["id"]: r for r in report["cases"]}
    assert calls == [minimal_case()["id"]]
    wf = by_id["approval-workflow"]
    assert wf["status"] == "error"
    assert wf["error"]["category"] == "unsupported_workflow"
    assert "needs a workflow adapter" in wf["error"]["message"]
    assert wf["expected_decision"] is None and wf["observed_decision"] is None
    assert report["summary"]["errors"] == 1
    assert report["summary"]["passed"] == 1
    assert report["ok"] is False


def test_cli_check_exits_1_on_workflow_suite(tmp_path: Path, capsys: Any) -> None:
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(v2(workflow_case())), encoding="utf-8")
    code = main(["check", str(path), "--adapter", "agentexa.demo_adapter:reference"])
    assert code == 1
    assert "unsupported_workflow" in capsys.readouterr().out


def test_cli_contracts_lists_workflow_steps(tmp_path: Path, capsys: Any) -> None:
    path = tmp_path / "wf.json"
    path.write_text(json.dumps(v2(minimal_case(), workflow_case())), encoding="utf-8")
    assert main(["contracts", str(path)]) == 0
    out = capsys.readouterr().out
    assert "(schema 2)" in out
    assert "ASK>ACT" in out
    assert "needs a workflow adapter" in out


def test_step_allows_only_one_duplicate_delivery_fault() -> None:
    faults = [
        {"kind": "duplicate_delivery", "deliveries": 2},
        {"kind": "duplicate_delivery", "deliveries": 3},
    ]
    rejects(v2(workflow_case(steps=[step(faults=faults)])), "at most one duplicate_delivery")


def test_evaluate_rejects_a_workflow_case() -> None:
    from agentexa.observation import normalize_observation
    from agentexa.runner import evaluate

    case = load(v2(workflow_case())).cases[0]
    with pytest.raises(ValueError, match="workflow case"):
        evaluate(case, normalize_observation(_healthy(None)))
