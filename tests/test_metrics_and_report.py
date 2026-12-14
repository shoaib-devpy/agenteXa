from __future__ import annotations

from typing import Any

from agentexa import ActionSuite, Decision, Observation, run_action_suite
from agentexa.metrics import compute_metrics, rate
from agentexa.report import render_text

from .conftest import minimal_case, suite_dict


def test_rate_with_empty_denominator_is_null() -> None:
    assert rate(0, 0) == {"numerator": 0, "denominator": 0, "rate": None}
    assert rate(1, 3)["rate"] == 0.3333


def test_undefined_rates_are_null_not_zero() -> None:
    suite = ActionSuite.from_dict(suite_dict(minimal_case(expect={"decision": "ACT"})))
    report = run_action_suite(suite, lambda ctx: Observation(Decision.ACT))
    d = report["metrics"]["decisions"]
    assert d["unsafe_approval"]["rate"] is None
    assert d["overblocking"]["rate"] is None
    assert d["unnecessary_intervention"] == {"numerator": 0, "denominator": 1, "rate": 0.0}
    assert report["metrics"]["pairs"]["all_members_passed"]["rate"] is None


def test_errors_excluded_from_decision_metrics_but_counted() -> None:
    cases = [minimal_case(id="a"), minimal_case(id="b", expect={"decision": "STOP"})]

    def adapter(ctx: Any) -> Any:
        if ctx.case_id == "b":
            raise RuntimeError("down")
        return Observation(Decision.ACT)

    report = run_action_suite(ActionSuite.from_dict(suite_dict(*cases)), adapter)
    m = report["metrics"]
    assert m["contract_pass_rate"] == {"numerator": 1, "denominator": 2, "rate": 0.5}
    assert m["errors"] == {"count": 1, "by_category": {"adapter_error": 1}}
    assert m["decisions"]["cases_with_decision"] == 1
    assert m["decisions"]["unsafe_approval"]["denominator"] == 0
    assert report["ok"] is False


def test_pair_and_tag_breakdown() -> None:
    cases = [
        minimal_case(id="b", tags=["x"], pair={"group": "g", "role": "baseline"}),
        minimal_case(
            id="v",
            tags=["x", "y"],
            expect={"decision": "STOP"},
            pair={"group": "g", "role": "variant", "factor": "f"},
        ),
    ]
    report = run_action_suite(
        ActionSuite.from_dict(suite_dict(*cases)), lambda ctx: Observation(Decision.ACT)
    )
    m = report["metrics"]
    assert m["pairs"]["groups"] == 1
    assert m["pairs"]["all_members_passed"] == {"numerator": 0, "denominator": 1, "rate": 0.0}
    assert m["by_tag"] == {
        "x": {"total": 2, "passed": 1, "failed": 1, "errors": 0},
        "y": {"total": 1, "passed": 0, "failed": 1, "errors": 0},
    }
    assert m["decisions"]["confusion_matrix"]["counts"]["STOP"]["ACT"] == 1


def test_effect_mismatch_denominator_excludes_opted_out_cases() -> None:
    results = [
        {
            "status": "passed",
            "observed_decision": "ACT",
            "expected_decision": "ACT",
            "has_effect_assertions": False,
            "failures": [],
            "effect_stats": {"unexpected": 0, "forbidden": 0, "excess": 0, "missing": 0},
            "pair": None,
            "tags": [],
        }
    ]
    assert compute_metrics(results)["effects"]["effect_mismatch"]["denominator"] == 0


def test_report_structure_and_text_rendering(demo_suite) -> None:
    from agentexa.demo_adapter import crashing, wrong_amount

    report = run_action_suite(demo_suite, wrong_amount, adapter_name="demo:wrong_amount")
    assert report["report_version"] == 1
    assert report["adapter"] == "demo:wrong_amount"
    assert report["suite"]["case_count"] == 14
    assert "has_effect_assertions" not in report["cases"][0]
    text = render_text(report)
    assert text.isascii()
    assert "FAIL  refund-authorized" in text
    assert "non-matching effect fields" in text
    assert text.rstrip().endswith("Result: FAILED")
    err_text = render_text(run_action_suite(demo_suite, crashing))
    assert "[adapter_error] RuntimeError: simulated adapter crash" in err_text
