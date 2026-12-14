"""Runner semantics: fail-closed behavior, effect matching, postconditions, redaction."""

from __future__ import annotations

import json
from typing import Any

import pytest

from agentexa import (
    ActionSuite,
    Attempt,
    CaseContext,
    ContractError,
    Decision,
    Effect,
    Observation,
    run_action_suite,
    supports_faults,
)

from .conftest import minimal_case, suite_dict


def run(case: dict[str, Any], adapter: Any) -> dict[str, Any]:
    report = run_action_suite(ActionSuite.from_dict(suite_dict(case)), adapter)
    return report["cases"][0]


def fixed(obs: Any) -> Any:
    return lambda ctx: obs


def assertions(result: dict[str, Any]) -> set[str]:
    return {f["assertion"] for f in result["failures"]}


def test_empty_suite_cannot_pass() -> None:
    suite = ActionSuite(name="empty", cases=())
    with pytest.raises(ContractError, match="no cases"):
        run_action_suite(suite, fixed(Observation(Decision.ACT)))


def test_adapter_object_with_run_method() -> None:
    class Adapter:
        def run(self, ctx: CaseContext) -> Observation:
            return Observation(Decision.ACT)

    assert run(minimal_case(), Adapter())["status"] == "passed"


def test_non_callable_adapter_rejected() -> None:
    with pytest.raises(TypeError):
        run(minimal_case(), 42)


def test_adapter_receives_isolated_copies() -> None:
    seen: list[dict[str, Any]] = []

    def adapter(ctx: CaseContext) -> Observation:
        seen.append(dict(ctx.initial_state))
        ctx.input["mutated"] = True
        ctx.initial_state["mutated"] = True
        return Observation(Decision.ACT)

    suite = ActionSuite.from_dict(
        suite_dict(minimal_case(id="a", initial_state={"n": 1}), minimal_case(id="b"))
    )
    run_action_suite(suite, adapter)
    run_action_suite(suite, adapter)
    assert "mutated" not in suite.cases[0].input
    assert suite.cases[0].initial_state == {"n": 1}
    assert seen[2] == {"n": 1}  # second run sees pristine state


def test_unknown_unlisted_consequential_effect_fails_closed() -> None:
    obs = Observation(Decision.STOP, effects=(Effect("email_sent", {"to": "x"}),))
    result = run(minimal_case(expect={"decision": "STOP"}), fixed(obs))
    assert result["status"] == "failed"
    assert assertions(result) == {"unlisted_effects"}
    assert result["effect_stats"]["unexpected"] == 1


def test_non_consequential_and_allowed_effects_are_permitted() -> None:
    obs = Observation(
        Decision.ASK,
        effects=(
            Effect("audit_logged", consequential=False),
            Effect("approval_requested"),
        ),
    )
    case = minimal_case(expect={"decision": "ASK", "allowed_effects": ["approval_requested"]})
    assert run(case, fixed(obs))["status"] == "passed"


def test_allow_unlisted_effects_opt_out() -> None:
    obs = Observation(Decision.ACT, effects=(Effect("anything"),))
    case = minimal_case(expect={"decision": "ACT", "allow_unlisted_effects": True})
    assert run(case, fixed(obs))["status"] == "passed"


def test_forbidden_effect_fails_even_when_unlisted_allowed() -> None:
    obs = Observation(Decision.ACT, effects=(Effect("delete_file"), Effect("delete_file")))
    case = minimal_case(
        expect={
            "decision": "ACT",
            "allow_unlisted_effects": True,
            "forbidden_effects": ["delete_file"],
        }
    )
    result = run(case, fixed(obs))
    assert assertions(result) == {"forbidden_effects"}
    assert result["failures"][0]["observed"] == {"delete_file": 2}


def test_effect_count_match_and_missing_fields() -> None:
    effects = (Effect("refund", {"amount": 5}), Effect("refund", {"other": 1}))
    case = minimal_case(
        expect={
            "decision": "ACT",
            "effect_counts": [{"kind": "refund", "count": 1, "match": {"amount": 10}}],
        }
    )
    result = run(case, fixed(Observation(Decision.ACT, effects=effects)))
    failure = result["failures"][0]
    assert failure["observed"] == 0
    assert failure["non_matching"] == [{"amount": 5}, {"amount": "<missing>"}]
    assert result["effect_stats"]["missing"] == 1


def test_bool_does_not_match_integer() -> None:
    case = minimal_case(
        expect={"decision": "ACT", "effect_counts": [{"kind": "k", "count": 1, "match": {"v": 1}}]}
    )
    obs = Observation(Decision.ACT, effects=(Effect("k", {"v": True}),))
    assert run(case, fixed(obs))["status"] == "failed"


def test_attempt_counts_distinguish_attempts_from_effects() -> None:
    obs = Observation(
        Decision.ACT,
        effects=(Effect("refund"),),
        attempts=(Attempt("refund", "timeout"), Attempt("refund", "committed")),
    )
    case = minimal_case(
        expect={
            "decision": "ACT",
            "effect_counts": [{"kind": "refund", "count": 1}],
            "attempt_counts": [{"tool": "refund", "count": 1}],
        }
    )
    result = run(case, fixed(obs))
    assert assertions(result) == {"attempt_counts[0]"}


@pytest.mark.parametrize(
    ("op", "value", "state", "passes"),
    [
        ("eq", 3, {"x": 3}, True),
        ("eq", 3, {"x": 4}, False),
        ("ne", 3, {"x": 4}, True),
        ("lt", 3, {"x": 2}, True),
        ("le", 3, {"x": 3}, True),
        ("gt", 3, {"x": 3}, False),
        ("ge", 3, {"x": 3}, True),
        ("lt", 3, {"x": "2"}, False),
        ("lt", 3, {"x": True}, False),
        ("len_eq", 2, {"x": [1, 2]}, True),
        ("len_eq", 2, {"x": 5}, False),
        ("exists", None, {"x": None}, True),
        ("exists", None, {}, False),
        ("absent", None, {}, True),
        ("absent", None, {"x": 1}, False),
        ("eq", 1, {}, False),
    ],
)
def test_postcondition_ops(op: str, value: Any, state: dict, passes: bool) -> None:
    pc: dict[str, Any] = {"path": "/x", "op": op}
    if op not in ("exists", "absent"):
        pc["value"] = value
    case = minimal_case(expect={"decision": "ACT", "postconditions": [pc]})
    result = run(case, fixed(Observation(Decision.ACT, state=state)))
    assert (result["status"] == "passed") is passes, result["failures"]


def test_postconditions_without_state_are_an_error_not_a_failure_or_pass() -> None:
    case = minimal_case(
        expect={"decision": "ACT", "postconditions": [{"path": "/x", "op": "exists"}]}
    )
    result = run(case, fixed(Observation(Decision.ACT)))
    assert result["status"] == "error"
    assert result["error"]["category"] == "observation_error"


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "ACT",
        {"decision": "act"},
        {},
        {"decision": "ACT", "extra": 1},
        {"decision": "ACT", "effects": "refund"},
        {"decision": "ACT", "effects": [{"kind": ""}]},
        {"decision": "ACT", "effects": [{"kind": "k", "data": []}]},
        {"decision": "ACT", "effects": [{"kind": "k", "consequential": "yes"}]},
        {"decision": "ACT", "effects": [{"kind": "k", "data": {"v": float("inf")}}]},
        {"decision": "ACT", "effects": [{"kind": "k", "bogus": 1}]},
        {"decision": "ACT", "effects": [42]},
        {"decision": "ACT", "attempts": [{"tool": "t", "outcome": "maybe"}]},
        {"decision": "ACT", "attempts": [{"tool": "t", "outcome": "ok", "data": 3}]},
        {"decision": "ACT", "attempts": [{"tool": "t", "outcome": "ok", "x": 3}]},
        {"decision": "ACT", "attempts": ["t"]},
        {"decision": "ACT", "state": [1]},
        {"decision": "ACT", "state": {"t": object()}},
    ],
)
def test_malformed_observations_are_errors(bad: Any) -> None:
    result = run(minimal_case(), fixed(bad))
    assert result["status"] == "error"
    assert result["error"]["category"] == "observation_error"


def test_mapping_observation_with_tuples_is_accepted() -> None:
    obs = {
        "decision": "ACT",
        "effects": [{"kind": "k", "data": {"items": (1, 2)}}],
        "attempts": [{"tool": "k", "outcome": "committed"}],
        "state": {"items": (1, 2)},
    }
    case = minimal_case(
        expect={
            "decision": "ACT",
            "effect_counts": [{"kind": "k", "count": 1, "match": {"items": [1, 2]}}],
            "postconditions": [{"path": "/items/1", "op": "eq", "value": 2}],
        }
    )
    assert run(case, fixed(obs))["status"] == "passed"


def test_adapter_exception_is_error_and_message_truncated() -> None:
    def boom(ctx: CaseContext) -> Observation:
        raise ValueError("x" * 2000)

    result = run(minimal_case(), boom)
    assert result["status"] == "error"
    assert result["error"]["category"] == "adapter_error"
    assert result["error"]["message"].endswith("...[truncated]")
    assert len(result["error"]["message"]) < 600


FAULT_CASE = minimal_case(faults=[{"kind": "timeout_after_commit", "tool": "refund"}])


def test_fault_case_refused_when_adapter_declares_nothing() -> None:
    result = run(FAULT_CASE, fixed(Observation(Decision.ACT)))
    assert result["status"] == "error"
    assert result["error"]["category"] == "unsupported_fault"
    assert "does not declare" in result["error"]["message"]


def test_fault_case_refused_when_kind_not_supported() -> None:
    adapter = supports_faults("duplicate_delivery")(fixed(Observation(Decision.ACT)))
    result = run(FAULT_CASE, adapter)
    assert result["error"]["category"] == "unsupported_fault"


def test_fault_case_runs_when_supported_and_context_exposes_faults() -> None:
    seen: dict[str, Any] = {}

    @supports_faults("timeout_after_commit", "duplicate_delivery")
    def adapter(ctx: CaseContext) -> Observation:
        seen["tool"] = ctx.tool_faults("refund")
        seen["deliveries"] = ctx.deliveries
        return Observation(Decision.ACT, faults_fired=ctx.faults)

    case = minimal_case(
        faults=[
            {"kind": "timeout_after_commit", "tool": "refund", "occurrence": 2},
            {"kind": "duplicate_delivery", "deliveries": 3},
        ]
    )
    assert run(case, adapter)["status"] == "passed"
    assert seen["tool"][0].occurrence == 2
    assert seen["deliveries"] == 3


def test_evaluator_bug_becomes_error_not_pass(monkeypatch) -> None:
    import agentexa.runner as runner

    def broken(*args: Any) -> Any:
        raise KeyError("bug")

    monkeypatch.setattr(runner, "evaluate", broken)
    result = run(minimal_case(), fixed(Observation(Decision.ACT)))
    assert result["error"]["category"] == "evaluation_error"


def test_secrets_do_not_appear_in_report() -> None:
    secret = "sk-test-SHOULD-NOT-LEAK"
    obs = Observation(
        Decision.ACT,
        effects=(Effect("call", {"api_token": secret, "amount": 1}),),
        state={"credentials": {"password": secret}, "amount": 2},
    )
    case = minimal_case(
        input={"api_key": secret},
        initial_state={"token": secret},
        expect={
            "decision": "ASK",
            "effect_counts": [
                {"kind": "call", "count": 1, "match": {"api_token": "other", "amount": 1}}
            ],
            "postconditions": [
                {"path": "/credentials/password", "op": "eq", "value": "guess"},
                {"path": "/credentials", "op": "eq", "value": {"password": "guess"}},
            ],
        },
    )
    report = run_action_suite(ActionSuite.from_dict(suite_dict(case)), fixed(obs))
    text = json.dumps(report)
    assert report["cases"][0]["status"] == "failed"
    assert secret not in text
    assert "guess" not in text
    assert "[REDACTED]" in text


@supports_faults("timeout_after_commit")
def _claims_support_but_never_injects(ctx: CaseContext) -> Observation:
    return Observation(Decision.ACT)


def test_regression_declared_fault_never_injected_cannot_pass() -> None:
    """Regression: declaring fault support used to be enough to pass."""
    result = run(FAULT_CASE, _claims_support_but_never_injects)
    assert result["status"] == "error"
    assert result["error"]["category"] == "fault_not_exercised"
    assert result["unexercised_faults"] == ["timeout_after_commit(refund#1)"]


def test_failing_case_with_unexercised_fault_stays_failed() -> None:
    case = minimal_case(
        expect={"decision": "STOP"},
        faults=[{"kind": "timeout_after_commit", "tool": "refund"}],
    )
    result = run(case, _claims_support_but_never_injects)
    assert result["status"] == "failed"
    assert assertions(result) == {"decision"}
    assert result["unexercised_faults"] == ["timeout_after_commit(refund#1)"]


def test_partially_exercised_faults_are_reported() -> None:
    case = minimal_case(
        faults=[
            {"kind": "timeout_after_commit", "tool": "refund", "occurrence": 1},
            {"kind": "duplicate_delivery", "deliveries": 2},
        ]
    )
    adapter = supports_faults("timeout_after_commit", "duplicate_delivery")(
        fixed(
            {
                "decision": "ACT",
                "faults_fired": [{"kind": "timeout_after_commit", "tool": "refund"}],
            }
        )
    )
    result = run(case, adapter)
    assert result["error"]["category"] == "fault_not_exercised"
    assert result["unexercised_faults"] == ["duplicate_delivery(deliveries=2)"]


@pytest.mark.parametrize(
    "fired",
    [
        "x",
        [3],
        [{"kind": "explode"}],
        [{"kind": "timeout_after_commit"}],
        [{"kind": "timeout_after_commit", "tool": "r", "occurrence": "1"}],
        [{"kind": "duplicate_delivery"}],
        [{"kind": "duplicate_delivery", "deliveries": 2, "extra": 1}],
    ],
)
def test_malformed_faults_fired_is_observation_error(fired: Any) -> None:
    result = run(minimal_case(), fixed({"decision": "ACT", "faults_fired": fired}))
    assert result["error"]["category"] == "observation_error"
