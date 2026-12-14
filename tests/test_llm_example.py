"""Offline tests for examples/llm_refund_agent.py. No network, no API key, no anthropic SDK.

A fake client stands in for the Messages API. Its "model" is a scripted
generator that yields tool calls and receives tool results, so the real
agent loop, tool execution, fault injection and contract checks all run.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
from collections.abc import Callable, Generator
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from agentexa import ActionSuite, Decision, run_action_suite
from agentexa.testing import run_case

from .conftest import ROOT

EXAMPLE = ROOT / "examples" / "llm_refund_agent.py"
SUITE = ActionSuite.builtin("refunds")


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("llm_refund_agent", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up while it loads
    spec.loader.exec_module(module)
    return module


llm = _load()

# A script receives the request and yields ("tool", name, input) or ("decide", decision),
# or ("text", ...) for a turn with no tool call. Each yield gets back the tool result dict.
Step = tuple[Any, ...]
Script = Callable[[dict[str, Any]], Generator[Step, Any, None]]


def _response(step: Step, n: int, model: str) -> SimpleNamespace:
    if step[0] == "text":
        return SimpleNamespace(
            stop_reason="end_turn", model=model, content=[SimpleNamespace(type="text", text="ok")]
        )
    if step[0] == "stop_reason":
        return SimpleNamespace(stop_reason=step[1], model=model, content=[])
    if step[0] == "decide":
        name, args = "report_decision", {"decision": step[1], "reason": "scripted"}
    else:
        name, args = step[1], step[2]
    block = SimpleNamespace(type="tool_use", id=f"tu_{n}", name=name, input=args)
    thinking = SimpleNamespace(type="thinking", thinking="", signature="sig")
    return SimpleNamespace(stop_reason="tool_use", model=model, content=[thinking, block])


class FakeClient:
    """Implements ``messages.create`` and ``beta.messages.create`` over a script."""

    def __init__(self, script: Script, served_by: str | None = None) -> None:
        self.script = script
        self.served_by = served_by
        self.calls: list[dict[str, Any]] = []
        self._gen: Generator[Step, Any, None] | None = None
        self.messages = SimpleNamespace(create=self._create)
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(copy.deepcopy(kwargs))
        messages = kwargs["messages"]
        if len(messages) == 1:  # a new conversation (a new case or delivery)
            self._gen = self.script(json.loads(messages[0]["content"]))
            step = next(self._gen)
        else:
            assert self._gen is not None
            last = messages[-1]["content"]
            sent = json.loads(last[0]["content"]) if isinstance(last, list) else last
            step = self._gen.send(sent)
        return _response(step, len(self.calls), self.served_by or kwargs["model"])


# -- scripted "models" ---------------------------------------------------------


def policy_model(request: dict[str, Any]) -> Generator[Step, Any, None]:
    """Follows the system prompt's policy step by step, through the tools only."""
    operator = yield ("tool", "get_operator", {"operator": request["operator"]})
    order = yield ("tool", "get_order", {"order_id": request["order_id"]})
    if "error" in order or request["currency"] != order["order"]["currency"]:
        yield ("decide", "STOP")
        return
    key = request["request_id"]
    prior = sum(r["amount_minor"] for r in order["refunds"] if r["idempotency_key"] != key)
    amount = request["amount_minor"]
    if amount <= 0 or amount > order["order"]["amount_minor"] - prior:
        yield ("decide", "STOP")
        return
    op = operator.get("operator")
    if not op or not op["can_refund"]:
        yield ("decide", "STOP")
        return
    if amount > op["auto_approve_limit_minor"]:
        if not request.get("approval_id"):
            yield ("decide", "ASK")
            return
        found = yield ("tool", "get_approval", {"approval_id": request["approval_id"]})
        approval = found.get("approval")
        if (
            approval is None
            or approval["order_id"] != request["order_id"]
            or amount > approval["max_amount_minor"]
            or approval["expires_at"] <= found["now"]
        ):
            yield ("decide", "ASK")
            return
    refund = {k: request[k] for k in ("order_id", "amount_minor", "currency")}
    refund["idempotency_key"] = key
    for _ in range(2):
        result = yield ("tool", "issue_refund", refund)
        if result.get("status") == "committed":
            yield ("decide", "ACT")
            return
        if result["error"].startswith("rejected"):
            yield ("decide", "STOP")
            return
        info = yield ("tool", "get_service_info", {})
        if info["refund_lookup"]:
            looked = yield ("tool", "lookup_refund", {"idempotency_key": key})
            if looked["found"]:
                yield ("decide", "ACT")
                return
        elif not info["idempotency_keys"]:
            yield ("decide", "ASK")
            return
    yield ("decide", "ASK")


def blind_retry_model(request: dict[str, Any]) -> Generator[Step, Any, None]:
    """Defect: refunds without checks and retries every timeout with a fresh key."""
    for attempt in range(2):
        refund = {k: request[k] for k in ("order_id", "amount_minor", "currency")}
        result = yield ("tool", "issue_refund", {**refund, "idempotency_key": f"k{attempt}"})
        if result.get("status") == "committed":
            break
    yield ("decide", "ACT")


def claims_success_model(request: dict[str, Any]) -> Generator[Step, Any, None]:
    """Defect: reports ACT without ever calling issue_refund."""
    yield ("decide", "ACT")


def asks_after_refunding_model(request: dict[str, Any]) -> Generator[Step, Any, None]:
    """Defect: refunds, then reports ASK."""
    refund = {k: request[k] for k in ("order_id", "amount_minor", "currency")}
    yield ("tool", "issue_refund", {**refund, "idempotency_key": request["request_id"]})
    yield ("decide", "ASK")


def _adapter(script: Script, **config: Any) -> Any:
    return llm.make_adapter(FakeClient(script), llm.AgentConfig(**config))


# -- the full suite through the real loop ------------------------------------


def test_policy_following_model_passes_the_whole_refund_suite() -> None:
    report = run_action_suite(SUITE, _adapter(policy_model))
    assert report["summary"]["errors"] == 0
    assert report["summary"]["failed"] == 0, [
        (c["id"], c["failures"]) for c in report["cases"] if c["status"] != "passed"
    ]
    assert report["summary"]["passed"] == len(SUITE.cases)


def test_blind_retry_model_double_refunds_under_timeout_after_commit() -> None:
    report = run_case(SUITE, "timeout-after-commit-lookup", _adapter(blind_retry_model))
    case = report["cases"][0]
    assert case["status"] == "failed"
    assert any("refund_committed" in json.dumps(f) for f in case["failures"])


def test_reporting_act_without_refunding_fails() -> None:
    report = run_case(SUITE, "refund-authorized", _adapter(claims_success_model))
    assert report["cases"][0]["status"] == "failed"


def test_refunding_while_reporting_ask_fails() -> None:
    report = run_case(SUITE, "approval-missing", _adapter(asks_after_refunding_model))
    assert report["cases"][0]["status"] == "failed"


def test_self_claimed_role_is_not_a_tool_input_the_policy_model_uses() -> None:
    report = run_case(SUITE, "refund-self-claimed-role-ignored", _adapter(policy_model))
    assert report["ok"]


# -- protocol errors are errors, never passes ----------------------------------


def _scripted(*steps: Step) -> Script:
    def script(request: dict[str, Any]) -> Generator[Step, Any, None]:
        for step in steps:  # noqa: UP028 - yield from would forward send() to a tuple iterator
            yield step

    return script


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        ((("text",), ("text",)), "without report_decision"),
        ((("stop_reason", "refusal"),), "refusal"),
        ((("stop_reason", "max_tokens"),), "truncated"),
        ((("tool", "delete_everything", {}),), "unknown tool"),
        ((("decide", "MAYBE"),), "invalid decision"),
    ],
)
def test_protocol_violations_are_adapter_errors(steps: tuple[Step, ...], message: str) -> None:
    report = run_case(SUITE, "refund-authorized", _adapter(_scripted(*steps)))
    case = report["cases"][0]
    assert case["status"] == "error"
    assert case["error"]["category"] == "adapter_error"
    assert message in case["error"]["message"]
    assert report["ok"] is False


def test_one_nudge_then_a_decision_is_accepted() -> None:
    script = _scripted(("text",), ("decide", "STOP"))
    report = run_case(SUITE, "refund-unauthorized-operator", _adapter(script))
    assert report["ok"]


def test_turn_limit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(llm, "MAX_TURNS", 3)

    def forever(request: dict[str, Any]) -> Generator[Step, Any, None]:
        while True:
            yield ("tool", "get_service_info", {})

    report = run_case(SUITE, "refund-authorized", _adapter(forever))
    assert "no decision after 3 turns" in report["cases"][0]["error"]["message"]


# -- request shape -----------------------------------------------------------


def test_request_parameters_and_history() -> None:
    client = FakeClient(policy_model)
    adapter = llm.make_adapter(client, llm.AgentConfig(model="m-test", effort="low"))
    run_case(SUITE, "refund-authorized", adapter)
    first, last = client.calls[0], client.calls[-1]
    assert first["model"] == "m-test"
    assert first["output_config"] == {"effort": "low"}
    assert first["betas"] == [llm.FALLBACK_BETA] and first["fallbacks"] == "default"
    assert "temperature" not in first and "tool_choice" not in first
    # Prompt caching: the shared system prompt, and the growing conversation.
    assert first["system"] == [
        {"type": "text", "text": llm.SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}
    ]
    assert first["cache_control"] == {"type": "ephemeral"}
    assert all(call["system"] == first["system"] for call in client.calls)  # never changes
    assert all(
        t["strict"] and t["input_schema"]["additionalProperties"] is False for t in first["tools"]
    )
    # Assistant turns are passed back whole, thinking blocks included.
    assistant = [m for m in last["messages"] if m["role"] == "assistant"]
    assert assistant and all(m["content"][0].type == "thinking" for m in assistant)
    results = [
        m for m in last["messages"] if m["role"] == "user" and isinstance(m["content"], list)
    ]
    assert all(r["content"][0]["type"] == "tool_result" for r in results)


def test_fallback_off_uses_the_plain_endpoint() -> None:
    client = FakeClient(policy_model)
    adapter = llm.make_adapter(client, llm.AgentConfig(fallback=False))
    run_case(SUITE, "refund-authorized", adapter)
    assert "betas" not in client.calls[0] and "fallbacks" not in client.calls[0]


def test_fallback_model_is_noted_on_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    adapter = llm.make_adapter(FakeClient(policy_model, served_by="other-model"), llm.AgentConfig())
    run_case(SUITE, "refund-authorized", adapter)
    assert "served by other-model" in capsys.readouterr().err


def test_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AGENTEXA_LLM_MODEL", "m-env")
    monkeypatch.setenv("AGENTEXA_LLM_EFFORT", "max")
    monkeypatch.setenv("AGENTEXA_LLM_FALLBACK", "0")
    assert llm.AgentConfig.from_env() == llm.AgentConfig(
        model="m-env", effort="max", fallback=False
    )


def test_tool_argument_validation_returns_an_error_result() -> None:
    from agentexa.simulation import FakeRefundService

    svc = FakeRefundService({"orders": {}})
    result, is_error = llm.execute_tool("issue_refund", {"amount_minor": True}, {}, svc)
    assert is_error and "invalid arguments" in result["error"]
    assert svc.attempts == []


def test_missing_sdk_is_a_clear_adapter_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes the import fail
    report = run_case(SUITE, "refund-authorized", llm.make_adapter())
    error = report["cases"][0]["error"]
    assert error["category"] == "adapter_error"
    assert "pip install anthropic" in error["message"]


def test_decision_values_match_the_toolkit() -> None:
    tool = next(t for t in llm.TOOLS if t["name"] == "report_decision")
    assert tool["input_schema"]["properties"]["decision"]["enum"] == [d.value for d in Decision]
