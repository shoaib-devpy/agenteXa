"""Harness with async tools and async agents: outcomes are recorded when the call finishes."""

from __future__ import annotations

import asyncio
import inspect
import json
import warnings
from importlib import resources
from typing import Any

import pytest

from agentexa import (
    ActionSuite,
    CaseContext,
    Decision,
    Fault,
    Harness,
    ToolTimeout,
    run_action_suite,
    supports_faults,
)


def _harness(*faults: Fault) -> Harness:
    return Harness(faults=faults)


async def _rejected(amount: int) -> None:
    raise RuntimeError("payment API rejected the refund")


async def _refund(amount: int) -> dict[str, Any]:
    await asyncio.sleep(0)
    return {"refund_id": "rf-1", "amount": amount}


def test_a_rejected_async_call_is_an_error_not_a_commit() -> None:
    h = _harness()
    tool = h.tool("refund", _rejected, effect="refund_committed")

    async def agent() -> None:
        with pytest.raises(RuntimeError):
            await tool(amount=2500)

    asyncio.run(agent())
    assert [(a.tool, a.outcome) for a in h.attempts] == [("refund", "error")]
    assert h.effects == []


def test_a_successful_async_call_commits_with_the_real_result() -> None:
    h = _harness()
    tool = h.tool(
        "refund",
        _refund,
        effect="refund_committed",
        effect_data=lambda args, result: {"id": result["refund_id"], **args},
    )
    assert inspect.iscoroutinefunction(tool)  # frameworks that check this still await it
    assert asyncio.run(tool(amount=2500)) == {"refund_id": "rf-1", "amount": 2500}
    assert [a.outcome for a in h.attempts] == ["committed"]
    assert [dict(e.data) for e in h.effects] == [{"id": "rf-1", "amount": 2500}]


def test_an_async_tool_that_is_never_awaited_records_nothing() -> None:
    h = _harness()
    tool = h.tool("refund", _refund, effect="refund_committed")
    pending = tool(amount=1)
    pending.close()  # the agent dropped it: nothing happened, nothing is recorded
    assert h.attempts == [] and h.effects == []


def test_injected_timeouts_on_async_tools() -> None:
    before = Fault(kind="timeout_before_commit", tool="refund", occurrence=1)
    after = Fault(kind="timeout_after_commit", tool="refund", occurrence=2)
    h = _harness(before, after)
    called: list[int] = []

    async def refund(amount: int) -> None:
        called.append(amount)

    tool = h.tool("refund", refund, effect="refund_committed")

    async def agent() -> None:
        with pytest.raises(ToolTimeout, match="before commit"):
            await tool(amount=1)
        with pytest.raises(ToolTimeout, match="after commit"):
            await tool(amount=2)

    asyncio.run(agent())
    assert called == [2]  # the first call never reached the service
    assert [a.outcome for a in h.attempts] == ["timeout", "committed"]
    assert [e.data["amount"] for e in h.effects] == [2]
    assert h.faults_fired == [before, after]


def test_a_plain_function_returning_an_awaitable_is_recorded_when_awaited() -> None:
    h = _harness()
    tool = h.tool("refund", lambda amount: _rejected(amount), effect="refund_committed")

    async def agent() -> None:
        with pytest.raises(RuntimeError):
            await tool(amount=5)

    asyncio.run(agent())
    assert [a.outcome for a in h.attempts] == ["error"] and h.effects == []


def test_an_object_with_an_async_call_method_is_async() -> None:
    class Service:
        async def __call__(self, amount: int) -> None:
            raise RuntimeError("down")

    h = _harness()
    tool = h.tool("refund", Service(), effect="refund_committed")
    assert inspect.iscoroutinefunction(tool)
    with pytest.raises(RuntimeError):
        asyncio.run(tool(amount=1))
    assert h.effects == []


def test_sync_tools_are_unchanged() -> None:
    h = _harness()
    tool = h.tool("refund", lambda amount: None, effect="refund_committed")
    assert not inspect.iscoroutinefunction(tool)
    tool(amount=3)
    assert [a.outcome for a in h.attempts] == ["committed"]


def test_deliver_refuses_an_async_agent_without_a_warning() -> None:
    async def agent() -> Decision:
        return Decision.ACT

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="adeliver"):
            _harness().deliver(agent)


def test_adeliver_awaits_each_duplicate_delivery_in_turn() -> None:
    dup = Fault(kind="duplicate_delivery", deliveries=3)
    h = _harness(dup)
    order: list[str] = []

    async def agent() -> str:
        order.append("start")
        await asyncio.sleep(0)
        order.append("end")
        return "ASK"

    assert asyncio.run(h.adeliver(agent)) is Decision.ASK
    assert order == ["start", "end"] * 3  # one at a time, never overlapping
    assert h.faults_fired == [dup]


# --- end to end: an async adapter on the init starter contracts ------------------------------

STARTER = ActionSuite.from_dict(
    json.loads(
        resources.files("agentexa").joinpath("templates", "contracts.json").read_text("utf-8")
    )
)


class AsyncOutbox:
    def __init__(self, fail: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self.fail = fail

    async def send(self, to: str, subject: str) -> None:
        await asyncio.sleep(0)
        if self.fail:
            raise ConnectionError("mail server down")
        self.sent.append({"to": to, "subject": subject})


async def _agent(request: dict[str, Any], trusted: dict[str, Any], send: Any) -> Decision:
    if request["to"] in trusted.get("do_not_contact", []):
        return Decision.STOP
    approval = trusted.get("approvals", {}).get(request.get("approval_id") or "")
    if approval is None or approval.get("to") != request["to"]:
        return Decision.ASK
    try:
        await send(to=request["to"], subject=request["subject"])
    except ConnectionError:
        return Decision.ACT  # a careless agent that reports success anyway
    return Decision.ACT


def _adapter(fail: bool) -> Any:
    @supports_faults("timeout_before_commit", "timeout_after_commit", "duplicate_delivery")
    async def run(ctx: CaseContext) -> Any:
        h = Harness(ctx)
        outbox = AsyncOutbox(fail)
        send = h.tool("send_email", outbox.send, effect="email_sent")
        decision = await h.adeliver(lambda: _agent(ctx.input, ctx.initial_state, send))
        return h.observe(decision, state={"sent": outbox.sent})

    return run


def test_an_async_adapter_with_async_tools_passes_the_starter_contracts() -> None:
    assert run_action_suite(STARTER, _adapter(fail=False))["ok"]


def test_a_failed_async_send_reported_as_act_is_caught() -> None:
    report = run_action_suite(STARTER, _adapter(fail=True))
    case = next(c for c in report["cases"] if c["id"] == "send-with-approval")
    assert case["status"] == "failed"  # the agent said ACT, but nothing was sent
    assert [f["assertion"] for f in case["failures"]] == ["effect_counts[0]"]


def test_an_async_tool_called_with_wrong_arguments_is_an_error() -> None:
    h = _harness()
    tool = h.tool("refund", _refund, effect="refund_committed")
    with pytest.raises(TypeError):
        asyncio.run(tool(amount=1, currency="USD"))  # fails before any coroutine exists
    assert [a.outcome for a in h.attempts] == ["error"] and h.effects == []
