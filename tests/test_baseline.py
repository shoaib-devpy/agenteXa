"""Comparing a run with an earlier report: compare_reports and ``check --baseline``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from agentexa import ActionSuite, compare_reports, render_text, run_action_suite
from agentexa.cli import main
from agentexa.demo_adapter import ADAPTERS


def _adapter(name: str) -> list[str]:
    return ["--adapter", f"agentexa.demo_adapter:{name}"]


def _save(tmp_path: Path, adapter: str, *extra: str) -> Path:
    out = tmp_path / f"{adapter}.json"
    main(["check", "refunds", *_adapter(adapter), "--output", str(out), *extra])
    return out


@pytest.fixture
def refunds() -> ActionSuite:
    return ActionSuite.load("refunds")


def test_a_broken_agent_shows_its_regressions(tmp_path: Path, capsys) -> None:
    good = _save(tmp_path, "reference")
    capsys.readouterr()
    out = tmp_path / "now.json"
    argv = ["check", "refunds", *_adapter("duplicate_refund"), "--baseline", str(good)]
    assert main([*argv, "--output", str(out)]) == 1  # exit code unchanged
    text = capsys.readouterr().out
    assert "Baseline: 5 regressed, 0 fixed, 0 still failing, 0 new, 0 not run" in text
    assert "  REGRESSED duplicate-delivery (passed -> failed)" in text
    cmp = json.loads(out.read_text(encoding="utf-8"))["baseline"]
    assert len(cmp["regressions"]) == 5
    assert cmp["adapter"] == "agentexa.demo_adapter:reference"


def test_a_repaired_agent_shows_its_fixes(tmp_path: Path, capsys) -> None:
    bad = _save(tmp_path, "duplicate_refund")
    capsys.readouterr()
    assert main(["check", "refunds", *_adapter("reference"), "--baseline", str(bad)]) == 0
    text = capsys.readouterr().out
    assert "Baseline: 0 regressed, 5 fixed, 0 still failing" in text
    assert "  FIXED     duplicate-delivery (failed -> passed)" in text


def test_cases_outside_this_run_are_not_run(tmp_path: Path, refunds: ActionSuite, capsys) -> None:
    good = _save(tmp_path, "reference")
    capsys.readouterr()
    argv = ["check", "refunds", *_adapter("reference"), "--baseline", str(good)]
    assert main([*argv, "--case", "duplicate-delivery"]) == 0
    assert f"0 new, {len(refunds.cases) - 1} not run" in capsys.readouterr().out


def test_new_cases_and_still_failing(refunds: ActionSuite) -> None:
    old = run_action_suite(refunds.subset(refunds.case_ids[1:]), ADAPTERS["always_act"])
    now = run_action_suite(refunds, ADAPTERS["always_act"])
    cmp = compare_reports(old, now)
    assert cmp["new_cases"] == [refunds.case_ids[0]]
    failing = [c["id"] for c in now["cases"][1:] if c["status"] != "passed"]
    assert [c["id"] for c in cmp["still_failing"]] == failing
    assert cmp["regressions"] == [] and cmp["fixed"] == []
    now["baseline"] = cmp
    assert "Baseline: 0 regressed, 0 fixed" in render_text(now)


def _report(refunds: ActionSuite) -> dict[str, Any]:
    return run_action_suite(refunds.subset(refunds.case_ids[:2]), ADAPTERS["reference"])


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda r: r.update(tool={"name": "other"}), "not an AgenteXa JSON report"),
        (lambda r: r.update(report_version=99), "report_version 99"),
        (lambda r: r["suite"].update(name="files"), "for suite 'files'"),
        (lambda r: r.pop("cases"), "no case list"),
        (lambda r: r["cases"][0].update(status="skipped"), "case #0 has no valid id"),
        (lambda r: r["cases"][1].update(id=r["cases"][0]["id"]), "appears twice"),
    ],
)
def test_an_invalid_baseline_is_rejected(refunds: ActionSuite, change: Any, message: str) -> None:
    old = _report(refunds)
    change(old)
    with pytest.raises(ValueError, match=message):
        compare_reports(old, _report(refunds))


def test_a_list_is_not_a_baseline(refunds: ActionSuite) -> None:
    with pytest.raises(ValueError, match="not an AgenteXa"):
        compare_reports([], _report(refunds))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (None, "cannot read baseline"),
        ("{not json", "is not valid JSON"),
        (
            '{"tool": {"name": "agentexa"}, "report_version": 1, "suite": {"name": "files"}}',
            "for suite 'files'",
        ),
    ],
)
def test_cli_rejects_a_bad_baseline_before_running_anything(
    tmp_path: Path, content: str | None, message: str, capsys
) -> None:
    path = tmp_path / "baseline.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    # The adapter does not exist: the baseline error comes first, so nothing was loaded or run.
    argv = ["check", "refunds", "--adapter", "no_such_module:run", "--baseline", str(path)]
    assert main(argv) == 2
    assert message in capsys.readouterr().err
