"""--fail-fast: stop at the first failing run; what did not run is reported, never passed."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any

import pytest

from agentexa import ActionSuite, compare_reports, render_junit, render_text, run_action_suite
from agentexa.cli import main
from agentexa.demo_adapter import ADAPTERS


@pytest.fixture
def refunds() -> ActionSuite:
    return ActionSuite.load("refunds")


def _first_failing(refunds: ActionSuite, adapter: str) -> int:
    report = run_action_suite(refunds, ADAPTERS[adapter])
    return next(i for i, c in enumerate(report["cases"]) if c["status"] != "passed")


def test_without_fail_fast_every_case_runs(refunds: ActionSuite) -> None:
    report = run_action_suite(refunds, ADAPTERS["duplicate_refund"])
    assert report["not_run"] == [] and report["summary"]["not_run"] == 0
    assert report["summary"]["total"] == len(refunds.cases)


def test_fail_fast_stops_after_the_first_failing_case(refunds: ActionSuite) -> None:
    k = _first_failing(refunds, "duplicate_refund")
    report = run_action_suite(refunds, ADAPTERS["duplicate_refund"], fail_fast=True)
    assert [c["id"] for c in report["cases"]] == refunds.case_ids[: k + 1]
    assert report["not_run"] == refunds.case_ids[k + 1 :]
    assert report["summary"]["total"] == k + 1
    assert report["summary"]["failed"] == 1 and report["summary"]["not_run"] == len(
        refunds.cases
    ) - (k + 1)
    assert report["suite"]["case_count"] == len(refunds.cases)
    assert not report["ok"]
    text = render_text(report)
    assert f"--fail-fast): {len(refunds.cases) - k - 1} case(s) not run" in text


def test_fail_fast_with_everything_passing_runs_everything(refunds: ActionSuite) -> None:
    report = run_action_suite(refunds, ADAPTERS["reference"], fail_fast=True)
    assert report["ok"] and report["not_run"] == []
    assert "not run" not in render_text(report)


def test_an_error_also_stops_the_run(refunds: ActionSuite) -> None:
    def broken(ctx: Any) -> Any:
        raise RuntimeError("model unavailable")

    report = run_action_suite(refunds, broken, fail_fast=True)
    assert [c["status"] for c in report["cases"]] == ["error"]
    assert len(report["not_run"]) == len(refunds.cases) - 1


def test_repeats_of_a_failing_case_stop_too(refunds: ActionSuite) -> None:
    calls: list[str] = []

    def counting(ctx: Any) -> Any:
        calls.append(ctx.case_id)
        return ADAPTERS["always_act"](ctx)

    sub = refunds.subset(["refund-unauthorized-operator", "refund-authorized"])
    report = run_action_suite(sub, counting, repeat=3, fail_fast=True)
    assert calls == ["refund-unauthorized-operator"]  # one paid run, not three, then stop
    assert report["cases"][0]["repeat"]["runs"] == 1
    assert report["not_run"] == ["refund-authorized"]


def test_junit_lists_cases_not_run_as_skipped(refunds: ActionSuite) -> None:
    report = run_action_suite(refunds, ADAPTERS["duplicate_refund"], fail_fast=True)
    suite = ET.fromstring(render_junit(report)).find("testsuite")
    assert suite is not None
    assert suite.get("tests") == str(len(refunds.cases))
    assert suite.get("skipped") == str(len(report["not_run"]))
    skipped = [tc.get("name") for tc in suite.iter("testcase") if tc.find("skipped") is not None]
    assert skipped == report["not_run"]


def test_a_baseline_comparison_lists_them_as_not_run(refunds: ActionSuite) -> None:
    before = run_action_suite(refunds, ADAPTERS["reference"])
    now = run_action_suite(refunds, ADAPTERS["duplicate_refund"], fail_fast=True)
    assert compare_reports(before, now)["not_run"] == now["not_run"]


def test_cli_fail_fast(capsys) -> None:
    argv = ["check", "refunds", "--adapter", "agentexa.demo_adapter:duplicate_refund"]
    assert main([*argv, "--fail-fast"]) == 1
    assert "case(s) not run" in capsys.readouterr().out
