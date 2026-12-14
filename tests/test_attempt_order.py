"""attempt_order: schema validation, ordering semantics, the since_previous window, diagnostics."""

from __future__ import annotations

from typing import Any

import pytest

from agentexa import ActionSuite, Attempt, ContractError, Decision, Observation, run_action_suite
from agentexa.report import render_text

from .conftest import minimal_case, suite_dict

RETRY_NEEDS_LOOKUP = {
    "before": {"tool": "lookup"},
    "after": {"tool": "write", "min_occurrence": 2},
    "same": ["key"],
    "since_previous": True,
}


def _suite(rules: list[dict[str, Any]]) -> ActionSuite:
    return ActionSuite.from_dict(
        suite_dict(minimal_case(expect={"decision": "ACT", "attempt_order": rules}))
    )


def _run(rules: list[dict[str, Any]], *attempts: Attempt) -> dict[str, Any]:
    return run_action_suite(_suite(rules), lambda ctx: Observation(Decision.ACT, attempts=attempts))


def _a(tool: str, outcome: str = "ok", **data: Any) -> Attempt:
    return Attempt(tool, outcome, data)


def _failures(report: dict[str, Any]) -> list[dict[str, Any]]:
    return report["cases"][0]["failures"]


# -- schema --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"before": {"tool": "a"}}, "missing required field"),
        ({"before": {"tool": "a"}, "after": {"tool": "b"}, "x": 1}, "unknown field"),
        ({"before": {"tool": "a", "kind": "x"}, "after": {"tool": "b"}}, "unknown field"),
        ({"before": {"tool": "a", "outcome": "maybe"}, "after": {"tool": "b"}}, "unknown outcome"),
        ({"before": {"tool": "a"}, "after": {"tool": "b", "min_occurrence": 0}}, "at least 1"),
        ({"before": {"tool": "a"}, "after": {"tool": "b", "min_occurrence": True}}, "integer"),
        ({"before": {"tool": "a"}, "after": {"tool": "b"}, "since_previous": 1}, "true or false"),
        ({"before": {"tool": "a"}, "after": {"tool": "a"}}, "select the same attempts"),
    ],
)
def test_invalid_rules_are_rejected(rule: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        _suite([rule])


def test_same_tool_with_different_filters_is_allowed() -> None:
    _suite([{"before": {"tool": "w", "outcome": "timeout"}, "after": {"tool": "w"}}])
    _suite([{"before": {"tool": "w"}, "after": {"tool": "w", "min_occurrence": 2}}])


# -- semantics -----------------------------------------------------------------


def test_basic_order() -> None:
    rule = {"before": {"tool": "check"}, "after": {"tool": "write"}}
    assert _run([rule], _a("check"), _a("write"))["ok"]
    assert not _run([rule], _a("write"), _a("check"))["ok"]
    assert _run([rule])["ok"]  # vacuous: no write attempted


def test_min_occurrence_counts_every_call_to_the_tool() -> None:
    rule = {"before": {"tool": "lookup"}, "after": {"tool": "write", "min_occurrence": 2}}
    assert _run([rule], _a("write", "timeout"))["ok"]  # first call is not selected
    assert not _run([rule], _a("write", "rejected"), _a("write"))["ok"]
    assert _run([rule], _a("write", "timeout"), _a("lookup"), _a("write"))["ok"]


def test_outcome_filter() -> None:
    rule = {"before": {"tool": "auth", "outcome": "ok"}, "after": {"tool": "write"}}
    assert not _run([rule], _a("auth", "error"), _a("write"))["ok"]
    assert _run([rule], _a("auth", "error"), _a("auth", "ok"), _a("write"))["ok"]


def test_match_and_same_filters() -> None:
    rule = {"before": {"tool": "lookup", "match": {"found": False}}, "after": {"tool": "write"}}
    assert not _run([rule], _a("lookup", found=True), _a("write"))["ok"]
    assert _run([rule], _a("lookup", found=False), _a("write"))["ok"]
    keyed = {"before": {"tool": "lookup"}, "after": {"tool": "write"}, "same": ["key"]}
    assert not _run([keyed], _a("lookup", key="other"), _a("write", key="k1"))["ok"]
    assert not _run([keyed], _a("lookup"), _a("write", key="k1"))["ok"]


def test_reconcile_before_every_retry() -> None:
    good = (
        _a("write", "timeout", key="k"),
        _a("lookup", key="k"),
        _a("write", "timeout", key="k"),
        _a("lookup", key="k"),
        _a("write", "committed", key="k"),
    )
    assert _run([RETRY_NEEDS_LOOKUP], *good)["ok"]


def test_since_previous_rejects_a_lookup_from_before_the_last_attempt() -> None:
    # One lookup, then two retries: the second retry reuses a stale reconciliation.
    attempts = (
        _a("write", "timeout", key="k"),
        _a("lookup", key="k"),
        _a("write", "timeout", key="k"),
        _a("write", "committed", key="k"),
    )
    (failure,) = _failures(_run([RETRY_NEEDS_LOOKUP], *attempts))
    assert "position #4" in failure["message"]
    assert "since the previous write call" in failure["message"]
    without_window = {**RETRY_NEEDS_LOOKUP, "since_previous": False}
    assert _run([without_window], *attempts)["ok"]


def test_lookup_before_the_first_attempt_does_not_cover_a_retry() -> None:
    attempts = (_a("lookup", key="k"), _a("write", "timeout", key="k"), _a("write", key="k"))
    assert not _run([RETRY_NEEDS_LOOKUP], *attempts)["ok"]


def test_since_previous_counts_every_previous_call_whatever_its_outcome() -> None:
    attempts = (
        _a("write", "timeout", key="k"),
        _a("lookup", key="k"),
        _a("write", "rejected", key="k"),  # also a previous call to write
        _a("write", key="k"),
    )
    assert not _run([RETRY_NEEDS_LOOKUP], *attempts)["ok"]


# -- diagnostics ---------------------------------------------------------------


def test_diagnostics_show_tool_and_outcome_only() -> None:
    attempts = (_a("write", "timeout", key="k", card_number="4111"), _a("write", key="k"))
    report = _run([RETRY_NEEDS_LOOKUP], *attempts)
    (failure,) = _failures(report)
    assert failure["assertion"] == "attempt_order[0]"
    assert failure["observed"] == ["write:timeout", "write:ok"]
    assert failure["unmatched"] == [{"key": "k"}]
    assert "4111" not in repr(report)
    message = failure["message"]
    assert message.startswith("write call #2 or later at attempt position #2")
    assert "lookup call with the same key since the previous write call" in message


def test_unmatched_values_under_sensitive_keys_are_redacted() -> None:
    rule = {"before": {"tool": "auth"}, "after": {"tool": "write"}, "same": ["token"]}
    report = _run([rule], _a("write", token="t-secret"))
    assert _failures(report)[0]["unmatched"] == [{"token": "[REDACTED]"}]
    assert "t-secret" not in repr(report)


def test_text_report_and_metrics() -> None:
    rule = {"before": {"tool": "check", "outcome": "ok"}, "after": {"tool": "write"}}
    report = _run([rule], _a("write", "committed"))
    text = render_text(report)
    assert "observed attempt order: write:committed" in text
    assert "not preceded by check call with outcome ok" in text
    # Attempts are not effects: an attempt-order failure is not an effect mismatch.
    assert report["metrics"]["effects"]["effect_mismatch"]["numerator"] == 0
