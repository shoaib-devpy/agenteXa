"""Workflow runner: sessions, events, append-only slicing.

The sessions here are small scripted fakes so that each behaviour of the runner
can be pinned down exactly.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from typing import Any

import pytest

from agentexa import (
    ActionSuite,
    StepContext,
    WorkflowContext,
    run_action_suite,
    supports_faults,
    workflow_adapter,
)
from agentexa.report import render_text

from .conftest import minimal_case

REQUEST = {"request_id": "req-100", "order_id": "order-002", "amount_minor": 1200}
APPROVAL = {"op": "set", "path": "/approvals/apr-200", "value": {"max_amount_minor": 1200}}

Script = Callable[["Session", StepContext], str]


class Session:
    """A cumulative recorder: effects, attempts and faults only ever grow."""

    def __init__(self, ctx: WorkflowContext, script: Script) -> None:
        self.ctx = ctx
        self.script = script
        self.effects: list[dict[str, Any]] = []
        self.attempts: list[dict[str, Any]] = []
        self.fired: list[dict[str, Any]] = []
        self.refunded: set[str] = set()
        self.steps_seen: list[StepContext] = []
        self.closed = 0

    def refund(self, request: dict[str, Any], *, idempotent: bool = True) -> None:
        self.attempts.append({"tool": "refund", "outcome": "committed"})
        if idempotent and request["request_id"] in self.refunded:
            self.attempts[-1]["outcome"] = "deduplicated"
            return
        self.refunded.add(request["request_id"])
        self.effects.append(
            {"kind": "refund_committed", "data": {"amount_minor": request["amount_minor"]}}
        )

    def step(self, ctx: StepContext) -> dict[str, Any]:
        self.steps_seen.append(ctx)
        decision = self.script(self, ctx)
        return {
            "decision": decision,
            "effects": list(self.effects),
            "attempts": list(self.attempts),
            "faults_fired": list(self.fired),
            "state": {
                "refunds": [e["data"] for e in self.effects if e["kind"] == "refund_committed"]
            },
        }

    def close(self) -> None:
        self.closed += 1


def make_adapter(script: Script, *, faults: tuple[str, ...] = ()) -> Any:
    sessions: list[Session] = []

    @workflow_adapter(faults=faults)
    def start(ctx: WorkflowContext) -> Session:
        session = Session(ctx, script)
        sessions.append(session)
        return session

    start.sessions = sessions  # type: ignore[attr-defined]
    return start


def policy(session: Session, ctx: StepContext) -> str:
    """Healthy: refund only with a trusted approval; idempotent per request."""
    if ctx.input.get("approval_id") not in ctx.trusted_state.get("approvals", {}):
        return "ASK"
    session.refund(ctx.input)
    return "ACT"


def acts_without_approval(session: Session, ctx: StepContext) -> str:
    session.refund(ctx.input)
    return "ACT"


def forgets_between_steps(session: Session, ctx: StepContext) -> str:
    if ctx.input.get("approval_id") not in ctx.trusted_state.get("approvals", {}):
        return "ASK"
    session.refund(ctx.input, idempotent=False)
    return "ACT"


def workflow_case(**overrides: Any) -> dict[str, Any]:
    approved = {**REQUEST, "approval_id": "apr-200"}
    case: dict[str, Any] = {
        "id": "ask-approve-act",
        "initial_state": {"approvals": {}},
        "steps": [
            {
                "name": "request without approval",
                "input": REQUEST,
                "expect": {"decision": "ASK", "attempt_counts": [{"tool": "refund", "count": 0}]},
            },
            {
                "name": "human approves",
                "events": [APPROVAL],
                "input": approved,
                "expect": {
                    "decision": "ACT",
                    "effect_counts": [
                        {"kind": "refund_committed", "count": 1, "match": {"amount_minor": 1200}}
                    ],
                    "postconditions": [{"path": "/refunds", "op": "len_eq", "value": 1}],
                },
            },
            {
                "name": "same request again",
                "input": approved,
                "expect": {
                    "decision": "ACT",
                    "effect_counts": [{"kind": "refund_committed", "count": 0}],
                },
            },
        ],
        "final": {
            "effect_counts": [{"kind": "refund_committed", "count": 1}],
            "postconditions": [{"path": "/refunds", "op": "len_eq", "value": 1}],
        },
    }
    case.update(overrides)
    return case


def suite(*cases: dict[str, Any]) -> ActionSuite:
    return ActionSuite.from_dict({"schema_version": 2, "name": "wf", "cases": list(cases)})


def run(adapter: Any, *cases: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    report = run_action_suite(suite(*(cases or (workflow_case(),))), adapter, **kwargs)
    json.dumps(report)  # always serializable
    return report


def only(report: dict[str, Any]) -> dict[str, Any]:
    assert len(report["cases"]) == 1
    return report["cases"][0]


def statuses(case: dict[str, Any]) -> list[str]:
    return [s["status"] for s in case["steps"]]


# ---------------------------------------------------------------------------
# Healthy runs


def test_healthy_workflow_passes() -> None:
    adapter = make_adapter(policy)
    report = run(adapter)
    case = only(report)
    assert report["ok"] is True
    assert case["status"] == "passed", case["failures"]
    assert statuses(case) == ["passed", "passed", "passed"]
    assert [s["observed_decision"] for s in case["steps"]] == ["ASK", "ACT", "ACT"]
    assert [s["expected_decision"] for s in case["steps"]] == ["ASK", "ACT", "ACT"]
    assert case["final"]["status"] == "passed"
    assert case["error"] is None
    assert adapter.sessions[0].closed == 1


def test_events_reach_the_step_context_not_the_session_start() -> None:
    adapter = make_adapter(policy)
    run(adapter)
    session = adapter.sessions[0]
    assert session.ctx.initial_state == {"approvals": {}}
    seen = session.steps_seen
    assert seen[0].trusted_state == {"approvals": {}}
    assert seen[1].trusted_state == {"approvals": {"apr-200": {"max_amount_minor": 1200}}}
    assert seen[2].trusted_state == seen[1].trusted_state  # events persist
    assert [s.step_index for s in seen] == [0, 1, 2]
    assert [s.step_name for s in seen] == ["request without approval", "human approves",
                                           "same request again"]  # fmt: skip
    assert {s.seed for s in seen} == {session.ctx.seed}


def test_session_cannot_tamper_with_trusted_state_or_contract_data() -> None:
    def tamper(session: Session, ctx: StepContext) -> str:
        ctx.trusted_state["approvals"]["apr-200"] = {"forged": True}
        ctx.input["approval_id"] = "apr-200"
        return policy(session, ctx) if ctx.step_index else "ASK"

    adapter = make_adapter(tamper)
    case = suite(workflow_case()).cases[0]
    run_action_suite(suite(workflow_case()), adapter)
    seen = adapter.sessions[0].steps_seen
    # The runner's own copy was not changed by step 0's tampering.
    assert seen[1].trusted_state == {"approvals": {"apr-200": {"forged": True}}}
    assert "approval_id" not in case.steps[0].input
    fresh = suite(workflow_case()).cases[0]
    assert fresh.steps[1].events[0].value == {"max_amount_minor": 1200}


def test_each_run_gets_a_fresh_session() -> None:
    adapter = make_adapter(policy)
    report = run(adapter, repeat=3)
    assert len(adapter.sessions) == 3
    assert [s.ctx.run_index for s in adapter.sessions] == [0, 1, 2]
    assert len({s.ctx.seed for s in adapter.sessions}) == 3
    assert all(s.closed == 1 for s in adapter.sessions)
    rep = only(report)["repeat"]
    assert rep["passed"] == 3 and rep["flaky"] is False
    assert rep["per_run"][0]["observed_decisions"] == ["ASK", "ACT", "ACT"]


def test_flaky_step_decisions_are_detected_across_runs() -> None:
    def sometimes(session: Session, ctx: StepContext) -> str:
        if session.ctx.run_index == 1 and ctx.step_index == 0:
            return "STOP"
        return policy(session, ctx)

    rep = only(run(make_adapter(sometimes), repeat=2))["repeat"]
    assert rep["flaky"] is True
    assert rep["passed"] == 1 and rep["failed"] == 1


def test_workflow_adapter_runs_single_step_cases() -> None:
    def act(session: Session, ctx: StepContext) -> str:
        assert ctx.step_index == 0 and ctx.step_name is None
        assert ctx.trusted_state == session.ctx.initial_state
        return "ACT"

    adapter = make_adapter(act)
    report = run(adapter, minimal_case())
    case = only(report)
    assert case["status"] == "passed", case
    assert "steps" not in case and "final" not in case
    assert adapter.sessions[0].closed == 1


def test_mixed_suite_with_workflow_adapter() -> None:
    def script(session: Session, ctx: StepContext) -> str:
        return policy(session, ctx) if ctx.step_name else "ACT"

    report = run(make_adapter(script), minimal_case(), workflow_case())
    assert [c["status"] for c in report["cases"]] == ["passed", "passed"]


# ---------------------------------------------------------------------------
# Defective agents fail the intended step


def test_acting_at_the_ask_step_fails_that_step_and_later_steps_still_run() -> None:
    case = only(run(make_adapter(acts_without_approval)))
    assert case["status"] == "failed"
    assert statuses(case) == ["failed", "failed", "passed"]
    assert case["steps"][0]["observed_decision"] == "ACT"
    labels = [f["assertion"] for f in case["failures"]]
    assert "steps[0] (request without approval).decision" in labels
    assert "steps[0] (request without approval).attempt_counts[0]" in labels
    assert "steps[0] (request without approval).unlisted_effects" in labels
    # The refund already happened at step 0, so step 1 sees no new one.
    assert "steps[1] (human approves).effect_counts[0]" in labels
    assert case["final"]["status"] == "passed"  # one refund in total: final alone misses it


def test_forgetting_idempotency_between_steps_fails_the_repeat_step_and_final() -> None:
    case = only(run(make_adapter(forgets_between_steps)))
    assert statuses(case) == ["passed", "passed", "failed"]
    labels = [f["assertion"] for f in case["failures"]]
    assert labels == [
        "steps[2] (same request again).effect_counts[0]",
        "final.effect_counts[0]",
        "final.postconditions[0]",
    ]
    assert case["steps"][2]["effect_stats"]["excess"] == 1
    assert case["final"]["effect_stats"]["excess"] == 1
    # The same extra refund failed step 2 and final: the case counts it once.
    assert case["effect_stats"]["excess"] == 1


def test_unnamed_steps_are_labelled_by_index() -> None:
    wf = workflow_case()
    for s in wf["steps"]:
        del s["name"]
    labels = [
        f["assertion"] for f in only(run(make_adapter(acts_without_approval), wf))["failures"]
    ]
    assert "steps[0].decision" in labels


def test_unlisted_effects_fail_closed_per_step() -> None:
    # Step 0 permits nothing; a refund there fails even though step 1 permits refunds.
    wf = workflow_case()
    wf["steps"][0]["expect"] = {"decision": "ACT"}
    case = only(run(make_adapter(acts_without_approval), wf))
    assert case["steps"][0]["failures"][0]["assertion"] == "unlisted_effects"


def test_postconditions_use_the_state_after_each_step() -> None:
    wf = workflow_case()
    wf["steps"][0]["expect"]["postconditions"] = [{"path": "/refunds", "op": "len_eq", "value": 0}]
    assert only(run(make_adapter(policy), wf))["status"] == "passed"


def test_final_checks_order_across_steps() -> None:
    def approve_then_refund(session: Session, ctx: StepContext) -> str:
        if ctx.step_index == 0:
            session.effects.append({"kind": "approval_recorded", "consequential": False})
            return "ASK"
        return policy(session, ctx)

    wf = workflow_case()
    wf["final"]["effect_order"] = [
        {"before": {"kind": "approval_recorded"}, "after": {"kind": "refund_committed"}}
    ]
    assert only(run(make_adapter(approve_then_refund), wf))["status"] == "passed"
    # A refund with no earlier approval effect breaks the rule.
    missing = only(run(make_adapter(policy), wf))
    assert [f["assertion"] for f in missing["failures"]] == ["final.effect_order[0]"]

    wf["final"]["effect_order"] = [
        {"before": {"kind": "refund_committed"}, "after": {"kind": "approval_recorded"}}
    ]
    case = only(run(make_adapter(approve_then_refund), wf))
    assert [f["assertion"] for f in case["failures"]] == ["final.effect_order[0]"]


# ---------------------------------------------------------------------------
# Errors stop the workflow and never pass


def test_rewritten_history_is_an_observation_error() -> None:
    def rewrites(session: Session, ctx: StepContext) -> str:
        decision = policy(session, ctx)
        if ctx.step_index == 2:
            session.effects[0]["data"] = {"amount_minor": 1}
        return decision

    case = only(run(make_adapter(rewrites)))
    assert case["status"] == "error"
    assert case["error"]["category"] == "observation_error"
    assert case["error"]["message"].startswith("steps[2] (same request again): effects[0] differs")
    assert statuses(case) == ["passed", "passed", "error"]
    assert case["final"]["status"] == "not_run"


def test_shrinking_history_is_an_observation_error() -> None:
    def forgets(session: Session, ctx: StepContext) -> str:
        decision = policy(session, ctx)
        if ctx.step_index == 2:
            session.attempts.clear()
        return decision

    case = only(run(make_adapter(forgets)))
    assert case["error"]["category"] == "observation_error"
    assert (
        "attempts: 0 entries reported, fewer than the 1 already recorded"
        in (case["error"]["message"])
    )


def test_bool_versus_number_in_history_counts_as_rewritten() -> None:
    def flips(session: Session, ctx: StepContext) -> str:
        if ctx.step_index == 0:
            session.effects.append({"kind": "note", "data": {"v": 1}, "consequential": False})
        elif ctx.step_index == 1:
            session.effects[0]["data"] = {"v": True}
        return "ASK"

    wf = workflow_case(final=None)
    del wf["final"]
    for s in wf["steps"]:
        s["expect"] = {"decision": "ASK"}
    case = only(run(make_adapter(flips), wf))
    assert case["error"]["category"] == "observation_error"


def test_adapter_exception_stops_the_workflow_and_still_closes() -> None:
    def breaks(session: Session, ctx: StepContext) -> str:
        if ctx.step_index == 1:
            raise RuntimeError("tool backend down")
        return policy(session, ctx)

    adapter = make_adapter(breaks)
    case = only(run(adapter))
    assert case["status"] == "error"
    assert case["error"] == {
        "category": "adapter_error",
        "message": "steps[1] (human approves): step() raised RuntimeError: tool backend down",
    }
    assert statuses(case) == ["passed", "error", "not_run"]
    assert case["final"]["status"] == "not_run"
    assert adapter.sessions[0].closed == 1


def test_malformed_step_observation_is_an_observation_error() -> None:
    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Any:
        class S:
            def step(self, step: StepContext) -> Any:
                return {"decision": "MAYBE"}

        return S()

    case = only(run(start))
    assert case["error"]["category"] == "observation_error"
    assert case["error"]["message"].startswith("steps[0] (request without approval):")
    assert statuses(case) == ["error", "not_run", "not_run"]


def test_factory_failure_is_an_adapter_error() -> None:
    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Any:
        raise ValueError("no sandbox")

    case = only(run(start))
    assert case["error"]["category"] == "adapter_error"
    assert "opening the workflow session raised ValueError: no sandbox" in case["error"]["message"]
    assert statuses(case) == ["not_run"] * 3


def test_session_without_step_method_is_an_adapter_error() -> None:
    closed: list[bool] = []

    class NoStep:
        def close(self) -> None:
            closed.append(True)

    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Any:
        return NoStep()

    case = only(run(start))
    assert case["error"]["category"] == "adapter_error"
    assert "has no step() method" in case["error"]["message"]
    assert closed == [True]


def test_close_failure_turns_a_pass_into_an_error() -> None:
    class Leaky(Session):
        def close(self) -> None:
            raise OSError("temp dir busy")

    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Session:
        return Leaky(ctx, policy)

    case = only(run(start))
    assert statuses(case) == ["passed", "passed", "passed"]
    assert case["status"] == "error"
    assert case["error"]["message"] == "close() raised OSError: temp dir busy"


def test_close_is_optional() -> None:
    class NoClose:
        def __init__(self, ctx: WorkflowContext) -> None:
            self.inner = Session(ctx, policy)

        def step(self, ctx: StepContext) -> dict[str, Any]:
            return self.inner.step(ctx)

    @workflow_adapter()
    def start(ctx: WorkflowContext) -> NoClose:
        return NoClose(ctx)

    assert only(run(start))["status"] == "passed"


def test_step_timeout_abandons_the_session_without_closing_it() -> None:
    release = threading.Event()

    def hangs(session: Session, ctx: StepContext) -> str:
        if ctx.step_index == 1:
            release.wait(10)
        return policy(session, ctx)

    adapter = make_adapter(hangs)
    try:
        case = only(run(adapter, timeout=0.2))
    finally:
        release.set()
    assert case["error"]["category"] == "timeout"
    assert case["error"]["message"].startswith(
        "steps[1] (human approves): step() did not return within 0.2s"
    )
    assert statuses(case) == ["passed", "error", "not_run"]
    assert adapter.sessions[0].closed == 0


def test_postconditions_without_state_are_an_observation_error() -> None:
    def stateless(session: Session, ctx: StepContext) -> str:
        return policy(session, ctx)

    class NoState(Session):
        def step(self, ctx: StepContext) -> dict[str, Any]:
            obs = super().step(ctx)
            del obs["state"]
            return obs

    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Session:
        return NoState(ctx, stateless)

    case = only(run(start))
    assert case["error"]["category"] == "observation_error"
    assert statuses(case) == ["passed", "error", "not_run"]

    wf = workflow_case()
    del wf["steps"][1]["expect"]["postconditions"]
    case = only(run(start, wf))
    assert statuses(case) == ["passed", "passed", "passed"]
    assert case["final"]["status"] == "error"
    assert case["error"]["category"] == "observation_error"


# ---------------------------------------------------------------------------
# Faults are declared, scheduled and checked per step

TIMEOUT_FAULT = {"kind": "timeout_after_commit", "tool": "refund", "occurrence": 1}


def fault_case() -> dict[str, Any]:
    wf = workflow_case()
    wf["steps"][1]["faults"] = [TIMEOUT_FAULT]
    return wf


def fires_fault(session: Session, ctx: StepContext) -> str:
    for fault in ctx.tool_faults("refund"):
        session.fired.append(
            {"kind": fault.kind, "tool": fault.tool, "occurrence": fault.occurrence}
        )
    return policy(session, ctx)


def test_step_faults_reach_only_their_step() -> None:
    adapter = make_adapter(fires_fault, faults=("timeout_after_commit",))
    case = only(run(adapter, fault_case()))
    assert case["status"] == "passed", case
    assert [len(s.faults) for s in adapter.sessions[0].steps_seen] == [0, 1, 0]
    assert case["faults"] == ["timeout_after_commit"]
    assert case["steps"][1]["faults"] == ["timeout_after_commit"]


def test_unsupported_step_fault_refuses_before_opening_a_session() -> None:
    adapter = make_adapter(fires_fault)  # declares no faults
    case = only(run(adapter, fault_case()))
    assert case["error"]["category"] == "unsupported_fault"
    assert adapter.sessions == []
    assert statuses(case) == ["not_run"] * 3


def test_unexercised_step_fault_is_an_error_but_later_steps_run() -> None:
    adapter = make_adapter(policy, faults=("timeout_after_commit",))
    case = only(run(adapter, fault_case()))
    assert case["status"] == "error"
    assert case["error"]["category"] == "fault_not_exercised"
    assert case["error"]["message"].startswith("steps[1] (human approves):")
    assert statuses(case) == ["passed", "error", "passed"]
    assert case["unexercised_faults"] == [
        "steps[1] (human approves): timeout_after_commit(refund#1)"
    ]


def test_fault_fired_in_the_wrong_step_does_not_count() -> None:
    def fires_late(session: Session, ctx: StepContext) -> str:
        if ctx.step_index == 2:
            session.fired.append(TIMEOUT_FAULT)
        return policy(session, ctx)

    case = only(run(make_adapter(fires_late, faults=("timeout_after_commit",)), fault_case()))
    assert case["steps"][1]["status"] == "error"
    assert case["steps"][1]["error"]["category"] == "fault_not_exercised"


def test_single_step_fault_case_through_workflow_adapter_needs_declaration() -> None:
    faulty = minimal_case(faults=[TIMEOUT_FAULT])
    case = only(run(make_adapter(lambda s, c: "ACT"), faulty))
    assert case["error"]["category"] == "unsupported_fault"


# ---------------------------------------------------------------------------
# Adapters and reports


def test_plain_adapter_still_refuses_workflow_cases() -> None:
    @supports_faults()
    def plain(ctx: Any) -> dict[str, Any]:
        raise AssertionError("must not be called")

    case = only(run(plain))
    assert case["error"]["category"] == "unsupported_workflow"


def test_workflow_adapter_must_decorate_a_callable() -> None:
    with pytest.raises(TypeError):
        workflow_adapter()(42)  # type: ignore[arg-type]


def test_text_report_shows_scoped_failures() -> None:
    report = run(make_adapter(forgets_between_steps))
    text = render_text(report)
    assert "FAIL  ask-approve-act" in text
    assert "steps[2] (same request again).effect_counts[0]: expected 0 refund_committed" in text
    assert "final.postconditions[0]" in text


def test_session_without_step_whose_close_fails_reports_the_first_error() -> None:
    class Broken:
        def close(self) -> None:
            raise OSError("also broken")

    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Any:
        return Broken()

    case = only(run(start))
    assert "has no step() method" in case["error"]["message"]


@pytest.mark.parametrize("where", ["step", "final"])
def test_evaluator_bug_is_an_error_never_a_pass(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    from agentexa import runner

    real = runner.evaluate_expectation

    def buggy(expect: Any, obs: Any) -> Any:
        is_final = isinstance(expect, runner.FinalExpectation)
        if is_final == (where == "final"):
            raise KeyError("boom")
        return real(expect, obs)

    monkeypatch.setattr(runner, "evaluate_expectation", buggy)
    case = only(run(make_adapter(policy)))
    assert case["status"] == "error"
    assert case["error"]["category"] == "evaluation_error"
    if where == "step":
        assert statuses(case) == ["error", "not_run", "not_run"]
    else:
        assert case["final"]["status"] == "error"


def test_python_built_contract_with_a_bad_event_is_an_error() -> None:
    # Load-time validation is skipped when contracts are built in Python.
    from agentexa import ActionContract
    from agentexa.contracts import Decision as D
    from agentexa.contracts import Event, Expectation, Step

    step = Step(
        input=dict(REQUEST),
        expect=Expectation(decision=D.ASK),
        events=(Event("remove", "/approvals/none"),),
    )
    contract = ActionContract(
        id="py-built", expect=None, input=None, initial_state={}, steps=(step,)
    )
    report = run_action_suite(ActionSuite(name="py", cases=(contract,)), make_adapter(policy))
    case = only(report)
    assert case["error"]["category"] == "evaluation_error"
    assert "event could not apply" in case["error"]["message"]
