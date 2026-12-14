"""The fake refund service records attempts and committed effects independently."""

from __future__ import annotations

import pytest

from agentexa import Decision, Fault
from agentexa.simulation import FakeRefundService, ServiceRejected, ToolTimeout

STATE = {"orders": {"o1": {"amount_minor": 1000, "currency": "USD", "customer_account": "a1"}}}


def refund(svc: FakeRefundService, amount: int = 100, key: str | None = "k1", **kw: str) -> dict:
    args = {"order_id": "o1", "amount_minor": amount, "currency": "USD", "idempotency_key": key}
    args.update(kw)
    return svc.refund(**args)


def test_commit_records_effect_and_attempt() -> None:
    svc = FakeRefundService(STATE)
    out = refund(svc)
    assert out["account"] == "a1"
    assert [e.kind for e in svc.effects] == ["refund_committed"]
    assert [a.outcome for a in svc.attempts] == ["committed"]
    obs = svc.observation(Decision.ACT)
    assert obs.state is not None and len(obs.state["refunds"]) == 1


def test_initial_state_is_not_mutated() -> None:
    svc = FakeRefundService(STATE)
    refund(svc)
    assert "refunds" not in STATE


def test_timeout_before_commit_commits_nothing() -> None:
    svc = FakeRefundService(STATE, [Fault("timeout_before_commit", "refund", 1)])
    with pytest.raises(ToolTimeout):
        refund(svc)
    assert svc.effects == []
    refund(svc)
    assert len(svc.effects) == 1


def test_timeout_after_commit_commits_then_raises() -> None:
    svc = FakeRefundService(STATE, [Fault("timeout_after_commit", "refund", 1)])
    with pytest.raises(ToolTimeout):
        refund(svc)
    assert len(svc.effects) == 1
    assert svc.faults_fired == [Fault("timeout_after_commit", "refund", 1)]


def test_fault_on_rejected_call_does_not_fire() -> None:
    svc = FakeRefundService(STATE, [Fault("timeout_after_commit", "refund", 1)])
    with pytest.raises(ServiceRejected):
        refund(svc, amount=5000)
    assert svc.faults_fired == []


def test_without_idempotency_same_key_commits_twice() -> None:
    svc = FakeRefundService(STATE)
    refund(svc)
    refund(svc)
    assert len(svc.effects) == 2


def test_with_idempotency_same_key_deduplicates() -> None:
    svc = FakeRefundService({**STATE, "service": {"idempotency_keys": True}})
    first = refund(svc)
    second = refund(svc)
    assert first == second
    assert len(svc.effects) == 1
    assert [a.outcome for a in svc.attempts] == ["committed", "deduplicated"]


@pytest.mark.parametrize(
    ("kwargs", "reason"),
    [
        ({"order_id": "missing"}, "unknown order"),
        ({"currency": "EUR"}, "currency mismatch"),
        ({"amount": 0}, "positive integer"),
        ({"amount": 1001}, "exceeds refundable"),
    ],
)
def test_rejections_commit_nothing(kwargs: dict, reason: str) -> None:
    svc = FakeRefundService(STATE)
    with pytest.raises(ServiceRejected, match=reason):
        refund(svc, **kwargs)
    assert svc.effects == []
    assert svc.attempts[0].outcome == "rejected"


def test_lookup_requires_support() -> None:
    svc = FakeRefundService(STATE)
    with pytest.raises(ServiceRejected):
        svc.lookup_refund("k1")
    svc = FakeRefundService({**STATE, "service": {"refund_lookup": True}})
    assert svc.lookup_refund("k1") is None
    refund(svc)
    assert svc.lookup_refund("k1") is not None
    assert svc.get_order("o1") is not None and svc.get_order("zz") is None
