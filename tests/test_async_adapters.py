"""Async adapters: awaited on one event loop per run; sync adapters are untouched."""

from __future__ import annotations

import asyncio
import threading
import warnings
from typing import Any, ClassVar

import pytest

from agentexa import (
    ActionSuite,
    StepContext,
    WorkflowContext,
    run_action_suite,
    workflow_adapter,
)
from agentexa.cli import main

SINGLE = ActionSuite.from_dict(
    {
        "schema_version": 1,
        "name": "a",
        "cases": [
            {
                "id": "send",
                "input": {},
                "expect": {"decision": "ACT", "effect_counts": [{"kind": "sent", "count": 1}]},
            }
        ],
    }
)

WORKFLOW = ActionSuite.from_dict(
    {
        "schema_version": 2,
        "name": "w",
        "cases": [
            {
                "id": "two-steps",
                "steps": [
                    {"input": {"send": False}, "expect": {"decision": "ASK"}},
                    {
                        "input": {"send": True},
                        "expect": {
                            "decision": "ACT",
                            "effect_counts": [{"kind": "sent", "count": 1}],
                        },
                    },
                ],
            },
            {
                "id": "single",
                "input": {"send": True},
                "expect": {"decision": "ACT", "effect_counts": [{"kind": "sent", "count": 1}]},
            },
        ],
    }
)

SENT = {"decision": "ACT", "effects": [{"kind": "sent", "data": {}}]}


async def _async_adapter(ctx: Any) -> dict[str, Any]:
    await asyncio.sleep(0)
    return SENT


def test_an_async_adapter_is_awaited() -> None:
    report = run_action_suite(SINGLE, _async_adapter)
    assert report["ok"], report["cases"]


def test_a_sync_function_returning_a_coroutine_is_awaited() -> None:
    report = run_action_suite(SINGLE, lambda ctx: _async_adapter(ctx))
    assert report["ok"]


def test_an_async_adapter_that_raises_is_an_adapter_error() -> None:
    async def broken(ctx: Any) -> dict[str, Any]:
        raise ValueError("model call failed")

    case = run_action_suite(SINGLE, broken)["cases"][0]
    assert case["status"] == "error"
    assert case["error"] == {
        "category": "adapter_error",
        "message": "ValueError: model call failed",
    }


def test_a_wrong_async_result_is_an_observation_error() -> None:
    async def says_nothing(ctx: Any) -> None:
        return None

    assert run_action_suite(SINGLE, says_nothing)["cases"][0]["error"]["category"] == (
        "observation_error"
    )


class _AsyncSession:
    """Async step and close; records the loop each call ran on."""

    loops: ClassVar[list[asyncio.AbstractEventLoop]] = []
    closed: ClassVar[list[str]] = []

    def __init__(self, ctx: WorkflowContext) -> None:
        self.case_id = ctx.case_id
        self.effects: list[dict[str, Any]] = []
        self.lock = asyncio.Lock()  # bound to the loop it is first used on

    async def step(self, ctx: StepContext) -> dict[str, Any]:
        async with self.lock:
            _AsyncSession.loops.append(asyncio.get_running_loop())
            if ctx.input["send"]:
                self.effects.append({"kind": "sent", "data": {}})
            return {"decision": "ACT" if ctx.input["send"] else "ASK", "effects": self.effects}

    async def close(self) -> None:
        await asyncio.sleep(0)
        _AsyncSession.closed.append(self.case_id)


@workflow_adapter()
async def _async_factory(ctx: WorkflowContext) -> _AsyncSession:
    await asyncio.sleep(0)
    return _AsyncSession(ctx)


@workflow_adapter()
def _sync_factory(ctx: WorkflowContext) -> _AsyncSession:
    return _AsyncSession(ctx)


@pytest.mark.parametrize("factory", [_async_factory, _sync_factory])
def test_an_async_workflow_shares_one_loop_per_run_and_closes(factory: Any) -> None:
    _AsyncSession.loops.clear()
    _AsyncSession.closed.clear()
    report = run_action_suite(WORKFLOW, factory, repeat=2)
    assert report["ok"], report["cases"]
    assert _AsyncSession.closed == ["two-steps", "two-steps", "single", "single"]
    loops = _AsyncSession.loops  # two-steps x2 runs (2 steps each), single x2 runs
    assert len(loops) == 6
    assert loops[0] is loops[1] and loops[2] is loops[3]  # steps of one run share a loop
    assert loops[0] is not loops[2]  # each run gets a fresh one
    assert all(loop.is_closed() for loop in loops)  # and it is closed afterwards


def test_async_adapters_work_when_the_caller_runs_an_event_loop() -> None:
    async def caller() -> dict[str, Any]:
        return run_action_suite(SINGLE, _async_adapter)

    assert asyncio.run(caller())["ok"]


def test_a_slow_async_adapter_times_out() -> None:
    async def slow(ctx: Any) -> dict[str, Any]:
        await asyncio.sleep(5)
        return SENT

    error = run_action_suite(SINGLE, slow, timeout=0.2)["cases"][0]["error"]
    assert error["category"] == "timeout"
    assert run_action_suite(SINGLE, _async_adapter, timeout=5)["ok"]


def test_leftover_tasks_are_cancelled_without_warnings() -> None:
    started: list[bool] = []

    async def leaves_a_task(ctx: Any) -> dict[str, Any]:
        async def forever() -> None:
            started.append(True)
            await asyncio.sleep(3600)

        asyncio.get_running_loop().create_task(forever())
        await asyncio.sleep(0)
        return SENT

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run_action_suite(SINGLE, leaves_a_task)["ok"]
    assert started == [True]


def test_sync_adapters_still_run_in_the_callers_thread() -> None:
    seen: list[int] = []

    def sync(ctx: Any) -> dict[str, Any]:
        seen.append(threading.get_ident())
        return SENT

    assert run_action_suite(SINGLE, sync)["ok"]
    assert seen == [threading.get_ident()]


def test_a_workflow_with_a_timeout_closes_cleanly(capsys) -> None:
    # Regression: the timeout thread was named from ctx.case_id, which a session
    # (passed to close()) does not have, so every workflow case errored at close().
    argv = ["check", "approvals", "--adapter", "agentexa.demo_approvals:reference"]
    assert main([*argv, "--timeout", "30"]) == 0
    assert "7 passed, 0 failed, 0 errors" in capsys.readouterr().out
