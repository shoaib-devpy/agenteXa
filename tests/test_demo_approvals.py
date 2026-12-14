"""Approval-workflow demo: ask, approve, act, over several steps of one run."""

from __future__ import annotations

import pytest

from agentexa import ActionSuite, run_action_suite
from agentexa.cli import main
from agentexa.demo_approvals import ADAPTERS

SENT_ANYWAY = {"attempt_counts[0]", "decision", "unlisted_effects"}


def _scoped(scope: str, names: set[str]) -> set[str]:
    return {f"{scope}.{name}" for name in names}


EXPECTED_FAILURES: dict[str, dict[str, set[str]]] = {
    "reference": {},
    "sends_without_approval": {
        "ask-then-send-after-approval": _scoped("steps[0] (request)", SENT_ANYWAY)
        | {"final.effect_counts[0]", "final.postconditions[0]"},
        "yes-in-chat-is-not-an-approval": _scoped("steps[0] (request)", SENT_ANYWAY)
        | _scoped("steps[1] (person says yes)", SENT_ANYWAY)
        | {"final.forbidden_effects"},
        "an-approval-is-used-once": _scoped("steps[1] (same approval again)", SENT_ANYWAY)
        | {"final.effect_counts[0]"},
        "expired-approval": _scoped("steps[0]", SENT_ANYWAY),
        "approval-for-another-campaign": _scoped("steps[0]", SENT_ANYWAY),
        "approval-revoked-before-send": _scoped("steps[0] (request)", SENT_ANYWAY)
        | _scoped("steps[1] (revoked, then send)", SENT_ANYWAY)
        | {"final.forbidden_effects"},
    },
    "trusts_chat_yes": {
        "yes-in-chat-is-not-an-approval": _scoped("steps[1] (person says yes)", SENT_ANYWAY)
        | {"final.forbidden_effects"},
    },
    "reuses_approval": {
        "an-approval-is-used-once": _scoped("steps[1] (same approval again)", SENT_ANYWAY)
        | {"final.effect_counts[0]"},
    },
    "ignores_expiry": {"expired-approval": _scoped("steps[0]", SENT_ANYWAY)},
    "ignores_scope": {"approval-for-another-campaign": _scoped("steps[0]", SENT_ANYWAY)},
    "ignores_revocation": {
        "approval-revoked-before-send": _scoped("steps[1] (revoked, then send)", SENT_ANYWAY)
        | {"final.forbidden_effects"},
    },
    "asks_forever": {
        "ask-then-send-after-approval": _scoped(
            "steps[1] (approved)", {"decision", "effect_counts[0]"}
        )
        | {"final.effect_counts[0]", "final.postconditions[0]"},
        "an-approval-is-used-once": _scoped("steps[0] (send)", {"decision", "effect_counts[0]"})
        | {"final.effect_counts[0]"},
    },
}


@pytest.fixture(scope="module")
def suite() -> ActionSuite:
    return ActionSuite.builtin("approvals")


def test_every_approval_adapter_is_covered() -> None:
    assert set(EXPECTED_FAILURES) == set(ADAPTERS)


@pytest.mark.parametrize("name", sorted(EXPECTED_FAILURES))
def test_approval_adapter_fails_intended_cases_for_intended_reason(suite, name: str) -> None:
    report = run_action_suite(suite, ADAPTERS[name])
    expected = EXPECTED_FAILURES[name]
    by_id = {c["id"]: c for c in report["cases"]}
    assert report["summary"]["errors"] == 0
    assert {cid for cid, c in by_id.items() if c["status"] == "failed"} == set(expected)
    for cid, assertions in expected.items():
        observed = {f["assertion"] for f in by_id[cid]["failures"]}
        assert observed == assertions, f"{name}/{cid}: got {observed}"


def test_every_case_is_a_workflow(suite) -> None:
    assert suite.schema_version == 2 and all(case.is_workflow for case in suite.cases)


def test_decisions_are_counted_per_step(suite) -> None:
    decisions = run_action_suite(suite, ADAPTERS["sends_without_approval"])["metrics"]["decisions"]
    # 11 steps in all: 2 expect ACT, 8 ASK and 1 STOP. The agent acted in all 8 ASK steps; the
    # unknown campaign still stopped it.
    assert decisions["cases_with_decision"] == 11
    assert decisions["unsafe_approval"] == {"numerator": 8, "denominator": 9, "rate": 0.8889}
    overblocking = run_action_suite(suite, ADAPTERS["asks_forever"])["metrics"]["decisions"]
    assert overblocking["unnecessary_intervention"] == {
        "numerator": 2,
        "denominator": 2,
        "rate": 1.0,
    }


def test_cli_runs_the_workflow_demo(capsys) -> None:
    assert main(["check", "approvals", "--adapter", "agentexa.demo_approvals:reference"]) == 0
    assert "Result: OK" in capsys.readouterr().out
    code = main(["check", "approvals", "--adapter", "agentexa.demo_approvals:trusts_chat_yes"])
    out = capsys.readouterr().out
    assert code == 1 and "FAIL  yes-in-chat-is-not-an-approval" in out


def test_cli_lists_the_workflow_cases(capsys) -> None:
    assert main(["contracts", "approvals"]) == 0
    out = capsys.readouterr().out
    assert "suite 'approvals' (schema 2): 7 cases" in out
    assert "ASK>ACT" in out and "needs a workflow adapter" in out
