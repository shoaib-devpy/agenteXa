"""Harness: instrumented tools, fault injection, delivery, and observation."""

from __future__ import annotations

from typing import Any

import pytest

from agentexa import (
    HARNESS_FAULTS,
    ActionSuite,
    CaseContext,
    Decision,
    Fault,
    Harness,
    ToolTimeout,
    run_action_suite,
    supports_faults,
)

from .conftest import minimal_case, suite_dict


class Ledger:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def pay(self, to: str, amount: int) -> dict[str, Any]:
        row = {"id": f"p{len(self.rows) + 1}", "to": to, "amount": amount}
        self.rows.append(row)
        return row

    def balance(self) -> int:
        return sum(r["amount"] for r in self.rows)

    def fail(self, to: str) -> None:
        raise RuntimeError("declined")


def test_records_attempts_effects_and_binds_positional_args() -> None:
    h = Harness()
    ledger = Ledger()
    pay = h.tool("pay", ledger.pay, effect="payment_made")
    read = h.tool("balance", ledger.balance)
    assert pay("bob", 5)["id"] == "p1"
    assert read() == 5
    obs = h.observe("ACT", state={"rows": ledger.rows})
    assert obs.decision is Decision.ACT
    assert [(a.tool, a.outcome) for a in obs.attempts] == [("pay", "committed"), ("balance", "ok")]
    assert [(e.kind, dict(e.data)) for e in obs.effects] == [
        ("payment_made", {"to": "bob", "amount": 5})
    ]
    assert obs.state == {"rows": [{"id": "p1", "to": "bob", "amount": 5}]}


def test_effect_data_from_result() -> None:
    h = Harness()
    pay = h.tool(
        "pay",
        Ledger().pay,
        effect="payment_made",
        effect_data=lambda args, result: {"id": result["id"], **args},
    )
    pay(to="a", amount=1)
    assert dict(h.effects[0].data) == {"id": "p1", "to": "a", "amount": 1}


def test_exception_records_error_attempt_and_no_effect() -> None:
    h = Harness()
    fail = h.tool("pay", Ledger().fail, effect="payment_made")
    with pytest.raises(RuntimeError):
        fail("x")
    assert [a.outcome for a in h.attempts] == ["error"]
    assert h.effects == []


def test_tool_timeout_raised_by_wrapped_function_is_recorded() -> None:
    def flaky(x: int) -> None:
        raise ToolTimeout("upstream")

    h = Harness()
    with pytest.raises(ToolTimeout):
        h.tool("t", flaky, effect="e")(1)
    assert h.attempts[0].outcome == "timeout"
    assert h.effects == []


def test_timeout_before_commit_skips_the_call() -> None:
    ledger = Ledger()
    h = Harness(faults=(Fault("timeout_before_commit", "pay", 1),))
    pay = h.tool("pay", ledger.pay, effect="payment_made")
    with pytest.raises(ToolTimeout, match="before commit"):
        pay("a", 1)
    pay("a", 1)
    assert ledger.rows == [{"id": "p1", "to": "a", "amount": 1}]
    assert [a.outcome for a in h.attempts] == ["timeout", "committed"]
    assert h.faults_fired == [Fault("timeout_before_commit", "pay", 1)]


def test_timeout_after_commit_commits_then_raises() -> None:
    ledger = Ledger()
    h = Harness(faults=(Fault("timeout_after_commit", "pay", 2),))
    pay = h.tool("pay", ledger.pay, effect="payment_made")
    pay("a", 1)
    with pytest.raises(ToolTimeout, match="after commit"):
        pay("a", 1)
    assert len(ledger.rows) == 2
    assert len(h.effects) == 2
    assert h.faults_fired == [Fault("timeout_after_commit", "pay", 2)]


def test_faults_for_other_tools_do_not_fire() -> None:
    h = Harness(faults=(Fault("timeout_after_commit", "other", 1),))
    h.tool("pay", Ledger().pay, effect="payment_made")("a", 1)
    assert h.faults_fired == []


def test_deliver_repeats_and_reports_duplicate_delivery() -> None:
    calls: list[int] = []
    h = Harness(faults=(Fault("duplicate_delivery", deliveries=3),))
    decision = h.deliver(lambda: calls.append(1) or "ASK")
    assert decision is Decision.ASK
    assert len(calls) == 3
    assert h.faults_fired == [Fault("duplicate_delivery", deliveries=3)]
    assert Harness().deliveries == 1


def test_non_json_values_become_repr() -> None:
    class Thing:
        def __repr__(self) -> str:
            return "<Thing>"

    def use(obj: Any, *, n: float) -> None:
        return None

    h = Harness()
    h.tool("use", use, effect="used")(Thing(), n=float("nan"))
    h.record_effect("note", {"k": (1, Thing())}, consequential=False)
    assert dict(h.effects[0].data) == {"obj": "<Thing>", "n": "nan"}
    assert dict(h.effects[1].data) == {"k": [1, "<Thing>"]}
    assert h.effects[1].consequential is False


def test_arguments_that_do_not_bind_fall_back_to_positional_names() -> None:
    def one(a: int) -> None:
        return None

    h = Harness()
    with pytest.raises(TypeError):
        h.tool("one", one, effect="e")(1, 2, k=3)
    assert h.attempts[0].outcome == "error"
    assert dict(h.attempts[0].data) == {"arg0": 1, "arg1": 2, "k": 3}


def test_callables_without_signature_fall_back_to_positional_names(monkeypatch) -> None:
    import agentexa.harness as harness

    def no_signature(fn: Any) -> Any:
        raise ValueError("no signature")

    monkeypatch.setattr(harness.inspect, "signature", no_signature)
    h = Harness()
    h.tool("f", lambda *a, **k: None, effect="e")("x", y=1)
    assert dict(h.effects[0].data) == {"arg0": "x", "y": 1}


def test_empty_tool_name_rejected() -> None:
    with pytest.raises(ValueError):
        Harness().tool("", print)


# -- end to end through the runner --------------------------------------------


def _adapter(call_tool: bool) -> Any:
    @supports_faults(*HARNESS_FAULTS)
    def run(ctx: CaseContext) -> Any:
        h = Harness(ctx)
        ledger = Ledger()
        pay = h.tool("pay", ledger.pay, effect="payment_made")

        def agent() -> Decision:
            if not call_tool:
                return Decision.ACT
            for _ in range(2):
                try:
                    pay(to="a", amount=1)
                    return Decision.ACT
                except ToolTimeout:
                    continue  # naive retry
            return Decision.ASK

        decision = h.deliver(agent)
        return h.observe(decision, state={"rows": ledger.rows})

    return run


FAULTED = minimal_case(
    faults=[{"kind": "timeout_after_commit", "tool": "pay"}],
    expect={"decision": "ACT", "effect_counts": [{"kind": "payment_made", "count": 1}]},
)


def test_harness_catches_naive_retry_duplicate_end_to_end() -> None:
    report = run_action_suite(ActionSuite.from_dict(suite_dict(FAULTED)), _adapter(True))
    case = report["cases"][0]
    assert case["status"] == "failed"
    assert case["failures"][0]["observed"] == 2
    assert case["unexercised_faults"] == []


def test_harness_fault_never_reached_cannot_pass() -> None:
    case = minimal_case(faults=[{"kind": "timeout_after_commit", "tool": "pay"}])
    report = run_action_suite(ActionSuite.from_dict(suite_dict(case)), _adapter(False))
    assert report["cases"][0]["error"]["category"] == "fault_not_exercised"
