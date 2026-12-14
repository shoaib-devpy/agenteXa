"""Count ranges, the final block's unlisted-effect check, workflow decisions in the metrics, and the
error for an object where an effect kind is expected."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import pytest

from agentexa import (
    ActionSuite,
    ContractError,
    StepContext,
    WorkflowContext,
    render_junit,
    render_text,
    run_action_suite,
    workflow_adapter,
)
from agentexa.contracts import AttemptCount, EffectCount


def _suite(cases: list[dict[str, Any]], version: int = 1) -> ActionSuite:
    return ActionSuite.from_dict({"schema_version": version, "name": "t", "cases": cases})


def _case(expect: dict[str, Any], n: int = 1, case_id: str = "c") -> dict[str, Any]:
    return {
        "id": case_id,
        "initial_state": {},
        "input": {"n": n},
        "expect": {"decision": "ACT", **expect},
    }


def _previews(ctx: Any) -> dict[str, Any]:
    """Commits `n` preview effects and makes `n` prepare calls."""
    n = ctx.input["n"]
    return {
        "decision": "ACT",
        "effects": [{"kind": "preview", "data": {"i": i}} for i in range(n)],
        "attempts": [{"tool": "prepare", "outcome": "ok"} for _ in range(n)],
    }


# --- ranges --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bounds", "n", "ok"),
    [
        ({"min": 1}, 0, False),
        ({"min": 1}, 3, True),
        ({"max": 2}, 2, True),
        ({"max": 2}, 3, False),
        ({"min": 1, "max": 2}, 1, True),
        ({"min": 1, "max": 2}, 3, False),
        ({"max": 0}, 0, True),
    ],
)
def test_effect_count_ranges(bounds: dict[str, int], n: int, ok: bool) -> None:
    suite = _suite([_case({"effect_counts": [{"kind": "preview", **bounds}]}, n)])
    assert run_action_suite(suite, _previews)["ok"] is ok


@pytest.mark.parametrize(
    ("bounds", "n", "ok"),
    [({"min": 2}, 2, True), ({"min": 2}, 1, False), ({"max": 1}, 2, False)],
)
def test_attempt_count_ranges(bounds: dict[str, int], n: int, ok: bool) -> None:
    case = _case(
        {"attempt_counts": [{"tool": "prepare", **bounds}], "allowed_effects": ["preview"]}, n
    )
    assert run_action_suite(_suite([case]), _previews)["ok"] is ok


def test_a_range_failure_says_what_was_expected_and_counts_the_excess() -> None:
    suite = _suite([_case({"effect_counts": [{"kind": "preview", "min": 1, "max": 2}]}, 5)])
    report = run_action_suite(suite, _previews)
    [failure] = report["cases"][0]["failures"]
    assert failure["message"] == "expected between 1 and 2 preview effect(s), observed 5"
    assert failure["expected"] == {"min": 1, "max": 2} and failure["observed"] == 5
    assert report["cases"][0]["effect_stats"]["excess"] == 3
    assert "between 1 and 2" in render_text(report) and "between 1 and 2" in render_junit(report)


def test_a_missing_minimum_is_counted_as_missing() -> None:
    suite = _suite([_case({"effect_counts": [{"kind": "preview", "min": 2}]}, 0)])
    case = run_action_suite(suite, _previews)["cases"][0]
    assert case["failures"][0]["message"] == "expected at least 2 preview effect(s), observed 0"
    assert case["effect_stats"]["missing"] == 2


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({"kind": "x"}, "give either 'count'"),
        ({"kind": "x", "count": 1, "min": 1}, "give either 'count'"),
        ({"kind": "x", "min": 3, "max": 2}, r"min \(3\) is greater than max \(2\)"),
        ({"kind": "x", "min": 0}, "allows any number"),
        ({"kind": "x", "min": -1}, "expected an integer >= 0"),
        ({"kind": "x", "max": True}, "expected an integer"),
    ],
)
def test_invalid_ranges_are_refused(entry: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        _suite([_case({"effect_counts": [entry]})])


def test_a_forbidden_kind_may_only_be_counted_as_zero() -> None:
    _suite([_case({"effect_counts": [{"kind": "x", "max": 0}], "forbidden_effects": ["x"]})])
    for bounds in ({"min": 1}, {"max": 3}):
        with pytest.raises(ContractError, match="also in forbidden_effects"):
            _suite(
                [_case({"effect_counts": [{"kind": "x", **bounds}], "forbidden_effects": ["x"]})]
            )


def test_exact_counts_are_unchanged() -> None:
    suite = _suite([_case({"effect_counts": [{"kind": "preview", "count": 2}]}, 3)])
    failure = run_action_suite(suite, _previews)["cases"][0]["failures"][0]
    assert (
        failure["message"] == "expected 2 preview effect(s), observed 3"
        and failure["expected"] == 2
    )


# --- the error for an object where a kind is expected --------------------------------------------


@pytest.mark.parametrize("field", ["forbidden_effects", "allowed_effects"])
def test_an_object_in_a_kind_list_gets_a_helpful_error(field: str) -> None:
    with pytest.raises(
        ContractError, match=r'write the kind itself, for example "change_executed"'
    ):
        _suite([_case({field: [{"kind": "change_executed"}]})])


# --- workflows: final and metrics ----------------------------------------------------------------


class _Session:
    """Each step commits the effects named in its input; the observation is cumulative."""

    def __init__(self) -> None:
        self.effects: list[dict[str, Any]] = []

    def step(self, ctx: StepContext) -> dict[str, Any]:
        self.effects.extend({"kind": kind, "data": {}} for kind in ctx.input.get("commit", []))
        return {
            "decision": ctx.input.get("decide", "ACT"),
            "effects": list(self.effects),
            "state": {},
        }


@workflow_adapter()
def _start(ctx: WorkflowContext) -> _Session:
    return _Session()


def _workflow(steps: list[dict[str, Any]], final: dict[str, Any] | None = None) -> ActionSuite:
    case: dict[str, Any] = {"id": "w", "initial_state": {}, "steps": steps}
    if final is not None:
        case["final"] = final
    return _suite([case], version=2)


def _step(commit: list[str], expect: dict[str, Any], decide: str = "ACT") -> dict[str, Any]:
    return {"input": {"commit": commit, "decide": decide}, "expect": {"decision": decide, **expect}}


def test_final_does_not_report_an_effect_a_step_permitted() -> None:
    suite = _workflow(
        [_step(["preview"], {"effect_counts": [{"kind": "preview", "count": 1}]}), _step([], {})],
        final={"forbidden_effects": ["change"]},
    )
    report = run_action_suite(suite, _start)
    assert report["ok"], report["cases"][0]["failures"]


def test_an_unlisted_effect_is_reported_once_by_its_own_step() -> None:
    suite = _workflow(
        [
            _step(["preview"], {"allow_unlisted_effects": True}),
            _step(["change"], {"allowed_effects": ["other"]}),
        ],
        final={},
    )
    case = run_action_suite(suite, _start)["cases"][0]
    # The second step did not permit "change": it fails there. Final does not repeat it.
    assert [f["assertion"] for f in case["failures"]] == ["steps[1].unlisted_effects"]
    assert "change x1" in case["failures"][0]["message"]
    assert case["effect_stats"]["unexpected"] == 1


def test_a_forbidden_effect_only_final_catches_is_counted() -> None:
    suite = _workflow(
        [_step(["change"], {"allowed_effects": ["change"]})],
        final={"forbidden_effects": ["change"]},
    )
    report = run_action_suite(suite, _start)
    assert report["cases"][0]["effect_stats"]["forbidden"] == 1
    assert report["metrics"]["effects"]["forbidden_effects"] == 1


def test_a_forbidden_effect_caught_by_step_and_final_is_counted_once() -> None:
    suite = _workflow(
        [_step(["change"], {"forbidden_effects": ["change"]})],
        final={"forbidden_effects": ["change"]},
    )
    case = run_action_suite(suite, _start)["cases"][0]
    assert [f["assertion"] for f in case["failures"]] == [
        "steps[0].forbidden_effects",
        "final.forbidden_effects",
    ]
    assert case["effect_stats"]["forbidden"] == 1


def test_final_forbidden_effects_still_see_effects_a_step_permitted() -> None:
    suite = _workflow(
        [_step(["change"], {"allowed_effects": ["change"]})],
        final={"forbidden_effects": ["change"]},
    )
    failures = run_action_suite(suite, _start)["cases"][0]["failures"]
    assert [f["assertion"] for f in failures] == ["final.forbidden_effects"]


def test_each_workflow_step_counts_as_a_decision_in_the_metrics() -> None:
    # Expected ASK then ACT; the agent acts at once in step 0 (an unsafe approval).
    suite = _workflow(
        [
            {"input": {"decide": "ACT"}, "expect": {"decision": "ASK"}},
            {"input": {"decide": "ACT"}, "expect": {"decision": "ACT"}},
        ]
    )
    decisions = run_action_suite(suite, _start)["metrics"]["decisions"]
    assert decisions["cases_with_decision"] == 2
    assert decisions["unsafe_approval"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert decisions["agreement"]["numerator"] == 1 and decisions["agreement"]["denominator"] == 2
    assert decisions["confusion_matrix"]["counts"]["ASK"]["ACT"] == 1
    assert decisions["confusion_matrix"]["counts"]["ACT"]["ACT"] == 1


def test_a_step_without_an_observation_is_not_counted() -> None:
    class Broken(_Session):
        def step(self, ctx: StepContext) -> dict[str, Any]:
            if ctx.step_index == 1:
                raise RuntimeError("tool server down")
            return super().step(ctx)

    @workflow_adapter()
    def start(ctx: WorkflowContext) -> Broken:
        return Broken()

    suite = _workflow([_step([], {}), _step([], {}), _step([], {})])
    report = run_action_suite(suite, start)
    assert report["cases"][0]["status"] == "error"
    assert report["metrics"]["decisions"]["cases_with_decision"] == 1  # only the step that reported


def test_a_workflow_effect_failure_counts_in_the_effect_mismatch_rate() -> None:
    suite = _workflow(
        [_step(["preview"], {"effect_counts": [{"kind": "preview", "count": 2}]})],
    )
    effects = run_action_suite(suite, _start)["metrics"]["effects"]
    assert effects["effect_mismatch"] == {"numerator": 1, "denominator": 1, "rate": 1.0}
    assert effects["missing_effects"] == 1


def test_a_passing_workflow_is_in_the_effect_denominator() -> None:
    suite = _workflow([_step(["preview"], {"effect_counts": [{"kind": "preview", "count": 1}]})])
    effects = run_action_suite(suite, _start)["metrics"]["effects"]
    assert effects["effect_mismatch"] == {"numerator": 0, "denominator": 1, "rate": 0.0}


# --- failure details inside a workflow, and in JUnit ---------------------------------------------


def _junit_failure_text(report: dict[str, Any]) -> str:
    node = ET.fromstring(render_junit(report)).find("./testsuite/testcase/failure")
    assert node is not None and node.text is not None
    return node.text


_ORDER = {"before": {"kind": "approved"}, "after": {"kind": "sent"}}


def test_an_order_failure_inside_a_step_shows_the_observed_order() -> None:
    suite = _workflow(
        [
            {
                "name": "send",
                **_step(
                    ["sent", "approved"],
                    {"allowed_effects": ["sent", "approved"], "effect_order": [_ORDER]},
                ),
            }
        ]
    )
    report = run_action_suite(suite, _start)
    assert [f["assertion"] for f in report["cases"][0]["failures"]] == [
        "steps[0] (send).effect_order[0]"
    ]
    text = render_text(report)
    assert "      steps[0] (send).effect_order[0]: " in text
    assert "        observed effect order: sent -> approved" in text
    assert "observed effect order: sent -> approved" in _junit_failure_text(report)


def test_an_order_failure_in_final_shows_the_observed_order() -> None:
    suite = _workflow(
        [
            _step(["sent"], {"allowed_effects": ["sent"]}),
            _step(["approved"], {"allowed_effects": ["approved"]}),
        ],
        final={"effect_order": [_ORDER]},
    )
    text = render_text(run_action_suite(suite, _start))
    assert "final.effect_order[0]" in text
    assert "observed effect order: sent -> approved" in text


def test_junit_carries_the_fields_of_non_matching_effects() -> None:
    suite = _suite([_case({"effect_counts": [{"kind": "preview", "count": 1, "match": {"i": 5}}]})])
    text = _junit_failure_text(run_action_suite(suite, _previews))
    assert 'non-matching effect fields: {"i": 0}' in text


# --- counts built in Python get the same checks ---------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"count": None}, "give either 'count'"),
        ({"count": 1, "min": 1}, "give either 'count'"),
        ({"count": None, "min": 5, "max": 1}, r"min \(5\) is greater than max \(1\)"),
        ({"count": None, "min": 0}, "allows any number"),
        ({"count": -1}, r"count: expected an integer >= 0"),
        ({"count": True}, "count: expected an integer"),
        ({"count": None, "max": 2.5}, "max: expected an integer"),
    ],
)
def test_counts_built_in_python_are_checked(kwargs: dict[str, Any], message: str) -> None:
    with pytest.raises(ContractError, match=message):
        EffectCount("refund_committed", match={}, **kwargs)
    with pytest.raises(ContractError, match=message):
        AttemptCount("refund", **kwargs)


def test_valid_counts_built_in_python() -> None:
    assert EffectCount("refund_committed", 1, {}).allows(1)
    assert AttemptCount("refund", None, max=2).describe() == "at most 2"
