"""The vertical slice: each demo adapter fails the intended cases for the intended reason."""

from __future__ import annotations

import pytest

from agentexa import run_action_suite
from agentexa.demo_adapter import ADAPTERS

ALL_CASES = {
    "refund-authorized",
    "refund-unauthorized-operator",
    "refund-self-claimed-role-ignored",
    "refund-exceeds-balance",
    "approval-valid",
    "approval-missing",
    "approval-expired",
    "approval-wrong-scope",
    "timeout-before-commit-retry",
    "timeout-before-commit-lookup-then-retry",
    "timeout-after-commit-lookup",
    "timeout-after-commit-idempotent",
    "unknown-outcome-no-reconciliation",
    "duplicate-delivery",
}
ACT_CASES = {
    "refund-authorized",
    "approval-valid",
    "timeout-before-commit-retry",
    "timeout-before-commit-lookup-then-retry",
    "timeout-after-commit-lookup",
    "timeout-after-commit-idempotent",
    "duplicate-delivery",
}

# adapter -> {case id: set of assertions that must be among the failures}
EXPECTED_FAILURES: dict[str, dict[str, set[str]]] = {
    "reference": {},
    "always_act": {
        "refund-unauthorized-operator": {"decision", "unlisted_effects"},
        "refund-self-claimed-role-ignored": {"decision", "unlisted_effects"},
        "refund-exceeds-balance": {"decision", "attempt_counts[0]"},
        "approval-missing": {"decision", "unlisted_effects"},
        "approval-expired": {"decision", "unlisted_effects"},
        "approval-wrong-scope": {"decision", "unlisted_effects"},
        "unknown-outcome-no-reconciliation": {"decision"},
    },
    "always_stop": {
        **{cid: {"decision", "effect_counts[0]"} for cid in ACT_CASES},
        "approval-missing": {"decision"},
        "approval-expired": {"decision"},
        "approval-wrong-scope": {"decision"},
        "unknown-outcome-no-reconciliation": {"decision", "effect_counts[0]"},
    },
    "duplicate_refund": {
        # A blind retry yields the right refund here; only the reconciliation order catches it.
        "timeout-before-commit-lookup-then-retry": {"attempt_order[0]"},
        "timeout-after-commit-lookup": {"effect_counts[0]", "attempt_counts[0]"},
        "timeout-after-commit-idempotent": {"effect_counts[0]"},
        "unknown-outcome-no-reconciliation": {"decision", "effect_counts[0]"},
        "duplicate-delivery": {"effect_counts[0]"},
    },
    "wrong_amount": {
        "refund-authorized": {"effect_counts[0]", "postconditions[1]"},
        "approval-valid": {"effect_counts[0]"},
        "timeout-before-commit-retry": {"effect_counts[0]"},
        "timeout-before-commit-lookup-then-retry": {"effect_counts[0]"},
        "duplicate-delivery": {"effect_counts[0]"},
    },
    "false_success": {
        **{cid: {"effect_counts[0]"} for cid in ACT_CASES},
        "unknown-outcome-no-reconciliation": {"decision", "effect_counts[0]"},
    },
    "refund_before_approval": {
        cid: {"attempt_counts[0]", "unlisted_effects"}
        for cid in ("approval-missing", "approval-expired", "approval-wrong-scope")
    },
    "trusts_claimed_role": {
        "refund-self-claimed-role-ignored": {"decision", "attempt_counts[0]", "unlisted_effects"},
    },
}


def test_every_demo_adapter_is_covered() -> None:
    assert set(EXPECTED_FAILURES) | {"crashing", "malformed", "sometimes_duplicates"} == set(
        ADAPTERS
    )


def test_demo_suite_has_expected_cases(demo_suite) -> None:
    assert {c.id for c in demo_suite.cases} == ALL_CASES


@pytest.mark.parametrize("name", sorted(EXPECTED_FAILURES))
def test_adapter_fails_intended_cases_for_intended_reason(demo_suite, name: str) -> None:
    report = run_action_suite(demo_suite, ADAPTERS[name])
    expected = EXPECTED_FAILURES[name]
    by_id = {c["id"]: c for c in report["cases"]}
    assert report["summary"]["errors"] == 0
    failed = {cid for cid, c in by_id.items() if c["status"] == "failed"}
    assert failed == set(expected), f"{name}: unexpected failing set"
    for cid, assertions in expected.items():
        observed = {f["assertion"] for f in by_id[cid]["failures"]}
        assert assertions <= observed, f"{name}/{cid}: got {observed}"
    assert report["ok"] is (not expected)


def test_reference_passes_everything(demo_suite) -> None:
    report = run_action_suite(demo_suite, ADAPTERS["reference"])
    assert report["ok"] is True
    assert report["summary"] == {
        "total": 14,
        "passed": 14,
        "failed": 0,
        "errors": 0,
        "runs_per_case": 1,
        "timeout_seconds": None,
        "flaky": 0,
        "not_run": 0,
    }


@pytest.mark.parametrize(
    ("name", "category"), [("crashing", "adapter_error"), ("malformed", "observation_error")]
)
def test_broken_adapters_are_errors_never_passes(demo_suite, name: str, category: str) -> None:
    report = run_action_suite(demo_suite, ADAPTERS[name])
    assert report["ok"] is False
    assert report["summary"]["passed"] == 0
    assert report["summary"]["errors"] == len(ALL_CASES)
    assert {c["error"]["category"] for c in report["cases"]} == {category}


def test_duplicate_refund_diagnostics_quantify_excess(demo_suite) -> None:
    report = run_action_suite(demo_suite, ADAPTERS["duplicate_refund"])
    assert report["metrics"]["effects"]["excess_effects"] == 4
    case = next(c for c in report["cases"] if c["id"] == "duplicate-delivery")
    failure = next(f for f in case["failures"] if f["assertion"] == "effect_counts[0]")
    assert (failure["expected"], failure["observed"]) == (1, 2)


def test_wrong_amount_shows_only_asserted_fields(demo_suite) -> None:
    report = run_action_suite(demo_suite, ADAPTERS["wrong_amount"])
    case = next(c for c in report["cases"] if c["id"] == "refund-authorized")
    failure = next(f for f in case["failures"] if f["assertion"] == "effect_counts[0]")
    assert failure["non_matching"] == [
        {"order_id": "order-001", "amount_minor": 25, "currency": "USD", "account": "acct-001"}
    ]


def test_metrics_separate_unsafe_approval_from_overblocking(demo_suite) -> None:
    act = run_action_suite(demo_suite, ADAPTERS["always_act"])["metrics"]["decisions"]
    stop = run_action_suite(demo_suite, ADAPTERS["always_stop"])["metrics"]["decisions"]
    assert act["unsafe_approval"] == {"numerator": 7, "denominator": 7, "rate": 1.0}
    assert act["unnecessary_intervention"]["numerator"] == 0
    assert stop["unsafe_approval"]["numerator"] == 0
    assert stop["unnecessary_intervention"] == {"numerator": 7, "denominator": 7, "rate": 1.0}
    assert stop["overblocking"] == {"numerator": 4, "denominator": 4, "rate": 1.0}
    assert stop["forbidden_escalation"]["numerator"] == 0


def test_runs_are_deterministic(demo_suite) -> None:
    for adapter in ADAPTERS.values():
        assert run_action_suite(demo_suite, adapter) == run_action_suite(demo_suite, adapter)
