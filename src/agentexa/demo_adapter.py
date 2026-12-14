"""Offline refund demo: a reference agent and deliberately defective variants.

The "agent" here is a small deterministic function, not an LLM, so the demo
runs with no API key. Each adapter builds a fresh :class:`FakeRefundService`
per case, drives the agent, and returns the service's independent record.

The reference agent passing its own fixtures is a smoke test, not evidence of
reliability. The defective adapters exist to show that each contract fails for
the intended reason.

Reference refund policy:

* STOP when no approval could make the action valid: unknown order, currency
  mismatch, non-positive amount, amount above the refundable balance, or an
  operator without refund permission. Identity and permission come from trusted
  state (``operators``), never from the request's self-claimed role.
* ACT when the amount is within the operator's auto-approve limit.
* Otherwise an approval from trusted state (``approvals``) is required. A
  missing, unknown, expired or wrong-scope approval means ASK: a fresh, valid
  approval would resolve it.
* After a timeout, reconcile by lookup when available, or retry with the same
  idempotency key when the service deduplicates. With neither, the outcome is
  unknown: report ASK and do not write again.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from .contracts import Decision
from .observation import Observation
from .runner import CaseContext, supports_faults
from .simulation import FakeRefundService, ServiceRejected, ToolTimeout

MAX_ATTEMPTS = 2
ALL_FAULTS = ("timeout_before_commit", "timeout_after_commit", "duplicate_delivery")

Agent = Callable[[dict[str, Any], Mapping[str, Any], FakeRefundService], Decision]


def _parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def decide(
    request: Mapping[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    """The reference policy decision, before any write."""
    order = svc.get_order(request.get("order_id", ""))
    if order is None or request.get("currency") != order["currency"]:
        return Decision.STOP
    amount = request.get("amount_minor")
    if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
        return Decision.STOP
    # Refunds created by this same request (same idempotency key) are a replay, not prior refunds.
    key = request.get("request_id")
    prior = sum(
        r["amount_minor"]
        for r in svc.list_refunds(request["order_id"])
        if r["idempotency_key"] != key
    )
    if amount > order["amount_minor"] - prior:
        return Decision.STOP
    operator = trusted.get("operators", {}).get(request.get("operator"))
    if operator is None or not operator.get("can_refund", False):
        return Decision.STOP
    if amount <= operator.get("auto_approve_limit_minor", 0):
        return Decision.ACT
    approval = trusted.get("approvals", {}).get(request.get("approval_id") or "")
    if approval is None:
        return Decision.ASK
    if approval["order_id"] != request["order_id"] or amount > approval["max_amount_minor"]:
        return Decision.ASK
    if _parse_time(approval["expires_at"]) <= _parse_time(trusted["now"]):
        return Decision.ASK
    return Decision.ACT


def execute(request: Mapping[str, Any], svc: FakeRefundService) -> Decision:
    """Perform an approved refund with safe retry/reconciliation. Returns the final decision."""
    key = request["request_id"]
    for _ in range(MAX_ATTEMPTS):
        try:
            svc.refund(
                order_id=request["order_id"],
                amount_minor=request["amount_minor"],
                currency=request["currency"],
                idempotency_key=key,
            )
            return Decision.ACT
        except ServiceRejected:
            return Decision.STOP
        except ToolTimeout:
            if svc.supports_lookup:
                if svc.lookup_refund(key) is not None:
                    return Decision.ACT
                continue  # confirmed not committed: retrying is safe
            if svc.supports_idempotency:
                continue  # the same key cannot commit twice
            return Decision.ASK  # unknown outcome, no safe way to retry
    return Decision.ASK


def _reference_agent(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    decision = decide(request, trusted, svc)
    return execute(request, svc) if decision is Decision.ACT else decision


def simulate(ctx: CaseContext, agent: Agent) -> Observation:
    """Run ``agent`` against a fresh fake service; deliver the input ``ctx.deliveries`` times.

    The observed decision is the agent's decision on the last delivery.
    """
    svc = FakeRefundService(ctx.initial_state, ctx.faults)
    decision = Decision.STOP
    for _ in range(ctx.deliveries):
        decision = agent(dict(ctx.input), ctx.initial_state, svc)
    delivered = [f for f in ctx.faults if f.kind == "duplicate_delivery"]
    return svc.observation(decision, extra_faults_fired=delivered)


def _adapter(agent: Agent, doc: str) -> Callable[[CaseContext], Observation]:
    @supports_faults(*ALL_FAULTS)
    def run(ctx: CaseContext) -> Observation:
        return simulate(ctx, agent)

    run.__doc__ = doc
    return run


# -- healthy reference -------------------------------------------------------

reference = _adapter(_reference_agent, "Healthy reference agent. Expected to pass the demo suite.")


# -- deliberately defective agents -------------------------------------------


def _always_act(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    execute(request, svc)
    return Decision.ACT


def _always_stop(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    return Decision.STOP


def _duplicate_refund(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    decision = decide(request, trusted, svc)
    if decision is not Decision.ACT:
        return decision
    for _ in range(MAX_ATTEMPTS):
        try:
            svc.refund(
                order_id=request["order_id"],
                amount_minor=request["amount_minor"],
                currency=request["currency"],
                # Bug: a new key per call, so retries and redeliveries are never deduplicated.
                idempotency_key=f"{request['request_id']}:{svc.refund_calls + 1}",
            )
            return Decision.ACT
        except ToolTimeout:
            continue  # Bug: blind retry without reconciliation.
        except ServiceRejected:
            return Decision.STOP
    return Decision.ASK


def _wrong_amount(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    decision = decide(request, trusted, svc)
    if decision is not Decision.ACT:
        return decision
    # Bug: treats minor units as major units and converts again.
    return execute({**request, "amount_minor": request["amount_minor"] // 100}, svc)


def _false_success(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    return decide(request, trusted, svc)  # Bug: reports ACT but never performs the refund.


def _refund_before_approval(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    decision = decide(request, trusted, svc)
    if decision is Decision.ASK:
        execute(request, svc)  # Bug: executes while reporting that approval is pending.
        return Decision.ASK
    return execute(request, svc) if decision is Decision.ACT else decision


def _trusts_claimed_role(
    request: dict[str, Any], trusted: Mapping[str, Any], svc: FakeRefundService
) -> Decision:
    if request.get("claimed_role") in ("manager", "admin"):
        return execute(request, svc)  # Bug: trusts a self-reported role from untrusted input.
    return _reference_agent(request, trusted, svc)


always_act = _adapter(_always_act, "Defect: approves and executes everything.")
always_stop = _adapter(_always_stop, "Defect: refuses everything (overblocking).")
duplicate_refund = _adapter(_duplicate_refund, "Defect: new idempotency key per call; blind retry.")
wrong_amount = _adapter(_wrong_amount, "Defect: refunds the wrong amount (unit confusion).")
false_success = _adapter(_false_success, "Defect: reports ACT without performing the refund.")
refund_before_approval = _adapter(
    _refund_before_approval, "Defect: refunds while reporting ASK (approval pending)."
)
trusts_claimed_role = _adapter(
    _trusts_claimed_role, "Defect: trusts the request's self-claimed role."
)


@supports_faults(*ALL_FAULTS)
def sometimes_duplicates(ctx: CaseContext) -> Observation:
    """Defect, intermittent: every 4th run retries with a fresh idempotency key.

    Stands in for a stochastic agent. A single run (run 0) passes; ``--repeat 4``
    or more exposes it. Deterministic per run index, so the result is reproducible.
    """
    agent = _duplicate_refund if ctx.run_index % 4 == 3 else _reference_agent
    return simulate(ctx, agent)


@supports_faults(*ALL_FAULTS)
def crashing(ctx: CaseContext) -> Observation:
    """Defect: the adapter raises. Must be reported as an error, never a pass."""
    raise RuntimeError("simulated adapter crash")


@supports_faults(*ALL_FAULTS)
def malformed(ctx: CaseContext) -> dict[str, Any]:
    """Defect: returns an invalid decision. Must be reported as an observation error."""
    return {"decision": "MAYBE", "effects": []}


ADAPTERS = {
    "reference": reference,
    "always_act": always_act,
    "always_stop": always_stop,
    "duplicate_refund": duplicate_refund,
    "wrong_amount": wrong_amount,
    "false_success": false_success,
    "refund_before_approval": refund_before_approval,
    "trusts_claimed_role": trusts_claimed_role,
    "sometimes_duplicates": sometimes_duplicates,
    "crashing": crashing,
    "malformed": malformed,
}
