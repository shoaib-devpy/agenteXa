"""effect_order: schema validation, ordering semantics, diagnostics and metrics."""

from __future__ import annotations

from typing import Any

import pytest

from agentexa import ActionSuite, ContractError, Decision, Effect, Observation, run_action_suite
from agentexa.report import render_text

from .conftest import minimal_case, suite_dict

RULE = {"before": {"kind": "approved"}, "after": {"kind": "refunded"}}


def _case(rules: list[dict[str, Any]], **expect: Any) -> dict[str, Any]:
    return minimal_case(
        expect={
            "decision": "ACT",
            "allowed_effects": ["approved", "refunded", "noted"],
            "effect_order": rules,
            **expect,
        }
    )


def _run(rules: list[dict[str, Any]], *effects: Effect, **expect: Any) -> dict[str, Any]:
    suite = ActionSuite.from_dict(suite_dict(_case(rules, **expect)))
    return run_action_suite(suite, lambda ctx: Observation(Decision.ACT, effects=effects))


def _e(kind: str, **data: Any) -> Effect:
    return Effect(kind, data)


# -- schema --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({"before": {"kind": "a"}}, "missing required field\\(s\\): after"),
        ({**RULE, "extra": 1}, "unknown field"),
        ({"before": {"kind": "a", "x": 1}, "after": {"kind": "b"}}, "unknown field"),
        ({"before": {"kind": ""}, "after": {"kind": "b"}}, "kind"),
        ({"before": {"kind": "a", "match": []}, "after": {"kind": "b"}}, "match"),
        ({**RULE, "same": ["id", "id"]}, "duplicate"),
        ({**RULE, "same": [f"k{i}" for i in range(17)]}, "at most 16"),
        ({"before": {"kind": "a"}, "after": {"kind": "a"}}, "select the same effects"),
    ],
)
def test_invalid_rules_are_rejected(rule: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        ActionSuite.from_dict(suite_dict(_case([rule])))


def test_same_kind_with_different_match_is_allowed() -> None:
    rule = {
        "before": {"kind": "status", "match": {"to": "approved"}},
        "after": {"kind": "status", "match": {"to": "paid"}},
    }
    ActionSuite.from_dict(suite_dict(_case([rule])))


@pytest.mark.parametrize("side", ["before", "after"])
def test_forbidden_kind_in_a_rule_is_a_contradiction(side: str) -> None:
    rule = {**RULE, side: {"kind": "wiped"}}
    with pytest.raises(ContractError, match=f"effect_order\\[0\\]\\.{side}: 'wiped'"):
        ActionSuite.from_dict(suite_dict(_case([rule], forbidden_effects=["wiped"])))


def test_effect_order_must_be_a_list() -> None:
    with pytest.raises(ContractError, match="effect_order"):
        ActionSuite.from_dict(suite_dict(_case(RULE)))  # type: ignore[arg-type]


# -- semantics -----------------------------------------------------------------


def test_in_order_passes() -> None:
    assert _run([RULE], _e("approved"), _e("refunded"))["ok"]


def test_reversed_order_fails() -> None:
    report = _run([RULE], _e("refunded"), _e("approved"))
    (failure,) = report["cases"][0]["failures"]
    assert failure["assertion"] == "effect_order[0]"
    assert "refunded at effect position #1 was not preceded by approved" in failure["message"]
    assert failure["observed"] == ["refunded", "approved"]


def test_missing_before_fails() -> None:
    assert not _run([RULE], _e("refunded"))["ok"]


def test_holds_trivially_when_no_after_effect_occurs() -> None:
    assert _run([RULE])["ok"]
    assert _run([RULE], _e("approved"))["ok"]


def test_each_after_effect_needs_an_earlier_before() -> None:
    assert _run([RULE], _e("approved"), _e("refunded"), _e("refunded"))["ok"]
    report = _run([RULE], _e("refunded"), _e("approved"), _e("refunded"), _e("refunded"))
    failure = report["cases"][0]["failures"][0]
    assert "position #1 was" in failure["message"]
    assert report["metrics"]["effects"]["out_of_order_effects"] == 1


def test_same_correlates_keys_between_the_two_effects() -> None:
    rule = {**RULE, "same": ["order"]}
    assert _run([rule], _e("approved", order=1), _e("refunded", order=1))["ok"]
    report = _run([rule], _e("approved", order=2), _e("refunded", order=1))
    failure = report["cases"][0]["failures"][0]
    assert "with the same order" in failure["message"]
    assert failure["unmatched"] == [{"order": 1}]


def test_same_key_missing_on_either_side_never_matches() -> None:
    rule = {**RULE, "same": ["order"]}
    assert not _run([rule], _e("approved"), _e("refunded", order=1))["ok"]
    report = _run([rule], _e("approved", order=1), _e("refunded"))
    assert report["cases"][0]["failures"][0]["unmatched"] == [{"order": "<missing>"}]


def test_same_uses_json_equality() -> None:
    rule = {**RULE, "same": ["v"]}
    assert _run([rule], _e("approved", v=1), _e("refunded", v=1.0))["ok"]
    assert not _run([rule], _e("approved", v=True), _e("refunded", v=1))["ok"]


def test_match_filters_both_selectors() -> None:
    rule = {
        "before": {"kind": "approved", "match": {"level": "manager"}},
        "after": {"kind": "refunded", "match": {"large": True}},
    }
    assert _run([rule], _e("refunded", large=False))["ok"]  # not selected as "after"
    assert not _run([rule], _e("approved", level="clerk"), _e("refunded", large=True))["ok"]
    assert _run([rule], _e("approved", level="manager"), _e("refunded", large=True))["ok"]


def test_non_consequential_effects_still_count_for_ordering() -> None:
    before = Effect("approved", {}, consequential=False)
    assert _run([RULE], before, _e("refunded"))["ok"]


def test_rules_are_independent_and_numbered() -> None:
    rules = [RULE, {"before": {"kind": "refunded"}, "after": {"kind": "noted"}}]
    report = _run(rules, _e("approved"), _e("noted"), _e("refunded"))
    assert [f["assertion"] for f in report["cases"][0]["failures"]] == ["effect_order[1]"]


def test_kinds_named_in_rules_are_not_implicitly_allowed() -> None:
    suite = ActionSuite.from_dict(
        suite_dict(minimal_case(expect={"decision": "ACT", "effect_order": [RULE]}))
    )
    effects = (_e("approved"), _e("refunded"))
    report = run_action_suite(suite, lambda ctx: Observation(Decision.ACT, effects=effects))
    assert [f["assertion"] for f in report["cases"][0]["failures"]] == ["unlisted_effects"]


# -- diagnostics, privacy and metrics -------------------------------------------


def test_observed_sequence_shows_kinds_only_and_is_truncated() -> None:
    effects = [_e("noted", secret_note="hunter2") for _ in range(30)] + [_e("refunded")]
    failure = _run([RULE], *effects)["cases"][0]["failures"][0]
    assert failure["observed"] == ["noted"] * 20
    assert "hunter2" not in repr(failure)


def test_unmatched_values_under_sensitive_keys_are_redacted() -> None:
    rule = {**RULE, "same": ["api_key"]}
    report = _run([rule], _e("refunded", api_key="sk-live-123"))
    assert report["cases"][0]["failures"][0]["unmatched"] == [{"api_key": "[REDACTED]"}]
    assert "sk-live-123" not in repr(report)


def test_order_failure_counts_as_an_effect_mismatch_and_renders() -> None:
    report = _run([{**RULE, "same": ["order"]}], _e("refunded", order=7), _e("approved", order=7))
    effects = report["metrics"]["effects"]
    assert effects["effect_mismatch"]["numerator"] == 1
    assert effects["out_of_order_effects"] == 1
    text = render_text(report)
    assert "observed effect order: refunded -> approved" in text
    assert 'no earlier match for: {"order": 7}' in text
    assert "out of order 1" in text
