"""Repeated runs, JUnit output, the testing helpers and the related CLI flags."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import pytest

from agentexa import ActionSuite, CaseContext, ContractError, Decision, Observation
from agentexa import run_action_suite as run_suite
from agentexa.cli import main
from agentexa.demo_adapter import reference, sometimes_duplicates
from agentexa.junit import render_junit
from agentexa.testing import ContractFailure, assert_case, run_case

from .conftest import DEMO_SUITE, minimal_case, suite_dict

DEMO = str(DEMO_SUITE)


def flip(ctx: CaseContext) -> Observation:
    """Passes on even runs, reports STOP on odd runs."""
    return Observation(Decision.ACT if ctx.run_index % 2 == 0 else Decision.STOP)


def one_case_suite() -> ActionSuite:
    return ActionSuite.from_dict(suite_dict(minimal_case()))


def test_repeat_one_is_the_default_and_unflagged(demo_suite) -> None:
    report = run_suite(demo_suite, reference)
    assert report["summary"]["runs_per_case"] == 1
    assert all(c["repeat"]["runs"] == 1 and not c["repeat"]["flaky"] for c in report["cases"])


def test_flaky_case_fails_with_details_from_failing_run() -> None:
    report = run_suite(one_case_suite(), flip, repeat=4)
    case = report["cases"][0]
    assert case["status"] == "failed"
    assert case["observed_decision"] == "STOP"
    rep = case["repeat"]
    assert (rep["runs"], rep["passed"], rep["failed"], rep["flaky"]) == (4, 2, 2, True)
    assert rep["reported_run"] == 1
    assert [r["status"] for r in rep["per_run"]] == ["passed", "failed"] * 2
    assert report["summary"]["flaky"] == 1
    m = report["metrics"]
    assert m["repeat"]["run_pass_rate"] == {"numerator": 2, "denominator": 4, "rate": 0.5}
    assert m["repeat"]["cases_passing_all_runs"]["numerator"] == 0
    assert m["decisions"]["unnecessary_intervention"]["denominator"] == 4
    assert "not independent" in m["decisions"]["note"]


def test_seeds_are_deterministic_and_distinct() -> None:
    seen: list[tuple[int, int]] = []

    def record(ctx: CaseContext) -> Observation:
        seen.append((ctx.run_index, ctx.seed))
        return Observation(Decision.ACT)

    run_suite(one_case_suite(), record, repeat=3)
    first = list(seen)
    seen.clear()
    run_suite(one_case_suite(), record, repeat=3)
    assert seen == first
    assert [i for i, _ in first] == [0, 1, 2]
    assert len({s for _, s in first}) == 3


@pytest.mark.parametrize("bad", [0, -1, 1001, True, 1.5])
def test_invalid_repeat_rejected(bad: Any) -> None:
    with pytest.raises(ValueError):
        run_suite(one_case_suite(), flip, repeat=bad)


def test_intermittent_demo_needs_repeat_to_be_caught(demo_suite) -> None:
    assert run_suite(demo_suite, sometimes_duplicates)["ok"] is True
    report = run_suite(demo_suite, sometimes_duplicates, repeat=4)
    assert report["ok"] is False
    assert report["summary"]["flaky"] == 5


def test_junit_xml_structure(demo_suite) -> None:
    from agentexa.demo_adapter import crashing, duplicate_refund

    root = ET.fromstring(render_junit(run_suite(demo_suite, duplicate_refund)))
    suite = root.find("testsuite")
    assert suite is not None
    assert (suite.get("tests"), suite.get("failures"), suite.get("errors")) == ("14", "5", "0")
    failures = suite.findall("testcase/failure")
    assert len(failures) == 5
    assert {"effect_counts[0]", "attempt_order[0]"} <= {f.get("type") for f in failures}
    err_root = ET.fromstring(render_junit(run_suite(demo_suite, crashing)))
    assert len(err_root.findall("testsuite/testcase/error")) == 14


def test_suite_subset_and_case_ids(demo_suite) -> None:
    assert demo_suite.case_ids[0] == "refund-authorized"
    sub = demo_suite.subset(["duplicate-delivery", "refund-authorized"])
    assert sub.case_ids == ["duplicate-delivery", "refund-authorized"]
    with pytest.raises(ContractError, match="unknown case id"):
        demo_suite.subset(["nope"])
    with pytest.raises(ContractError, match="at least one"):
        demo_suite.subset([])


def test_assert_case_passes_and_fails_readably(demo_suite) -> None:
    from agentexa.demo_adapter import duplicate_refund

    assert assert_case(demo_suite, "duplicate-delivery", reference)["ok"] is True
    with pytest.raises(ContractFailure) as info:
        assert_case(demo_suite, "duplicate-delivery", duplicate_refund)
    assert isinstance(info.value, AssertionError)
    assert "effect_counts[0]: expected 1 refund_committed" in str(info.value)
    assert info.value.report["summary"]["failed"] == 1
    assert run_case(demo_suite, "duplicate-delivery", duplicate_refund)["ok"] is False


# -- CLI ------------------------------------------------------------------------


def adapter(name: str) -> list[str]:
    return ["--adapter", f"agentexa.demo_adapter:{name}"]


def test_cli_repeat_and_junit(tmp_path, capsys) -> None:
    junit = tmp_path / "junit.xml"
    code = main(
        ["check", DEMO, *adapter("sometimes_duplicates"), "--repeat", "4", "--junit", str(junit)]
    )
    assert code == 1
    assert "FLAKY" in capsys.readouterr().out
    assert ET.parse(junit).getroot().find("testsuite").get("failures") == "5"


def test_cli_single_case(capsys) -> None:
    code = main(["check", DEMO, *adapter("duplicate_refund"), "--case", "refund-authorized"])
    assert code == 0
    assert "1 passed, 0 failed, 0 errors (1 total)" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra",
    [["--repeat", "0"], ["--repeat", "5000"], ["--case", "nope"], ["--junit", "no/such/dir/x.xml"]],
)
def test_cli_bad_new_flags_exit_2(extra: list[str], tmp_path) -> None:
    assert main(["check", DEMO, *adapter("reference"), *extra]) == 2
