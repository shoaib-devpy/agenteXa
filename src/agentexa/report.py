"""Report construction (JSON-serializable dict) and plain-text rendering.

Reports never include full case inputs, states or effect payloads. Failure
diagnostics show only values named by the failing assertion, with
sensitive-looking keys redacted.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from . import __version__
from .contracts import UNSAFE_CHARS
from .metrics import assertion_name, compute_metrics

if TYPE_CHECKING:
    from .contracts import ActionSuite

REPORT_VERSION = 1


def build_report(
    suite: ActionSuite,
    results: Sequence[dict[str, Any]],
    adapter: str,
    run_results: Sequence[dict[str, Any]] | None = None,
    repeat: int = 1,
    timeout: float | None = None,
    *,
    not_run: Sequence[str] = (),
) -> dict[str, Any]:
    passed = sum(r["status"] == "passed" for r in results)
    failed = sum(r["status"] == "failed" for r in results)
    errors = sum(r["status"] == "error" for r in results)
    hidden = {"has_effect_assertions", "run_index", "seed"}
    public = [{k: v for k, v in r.items() if k not in hidden} for r in results]
    flaky = sum(bool(r.get("repeat", {}).get("flaky")) for r in results)
    return {
        "report_version": REPORT_VERSION,
        "tool": {"name": "agentexa", "version": __version__},
        "suite": {
            "name": suite.name,
            "schema_version": suite.schema_version,
            "source": suite.source,
            "case_count": len(results) + len(not_run),
        },
        "adapter": adapter,
        "ok": failed == 0 and errors == 0 and len(results) > 0 and not not_run,
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "runs_per_case": repeat,
            "timeout_seconds": timeout,
            "flaky": flaky,
            "not_run": len(not_run),
        },
        "metrics": compute_metrics(results, run_results),
        "cases": public,
        "not_run": list(not_run),
    }


def _rate_text(r: dict[str, Any]) -> str:
    if r["rate"] is None:
        return f"{r['numerator']}/{r['denominator']} (n/a)"
    return f"{r['numerator']}/{r['denominator']}"


_STATUSES = ("passed", "failed", "error")


def _escape_char(match: re.Match[str]) -> str:
    cp = ord(match.group())
    return f"\\x{cp:02x}" if cp <= 0xFF else f"\\u{cp:04x}"


def safe_text(text: str) -> str:
    """``text`` with control characters (newlines too), bidi controls and lone surrogates written
    as escapes such as ``\\x1b``, so it prints as exactly one line and cannot forge or hide output.
    Adapter error messages and observed names can carry text a model wrote."""
    return UNSAFE_CHARS.sub(_escape_char, text)


def compare_reports(baseline: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
    """Compare a report with an earlier report of the same suite, case by case.

    ``regressions`` passed before and fail or error now; ``fixed`` failed or errored before and
    pass now; ``still_failing`` did not pass either time; ``new_cases`` are not in the baseline;
    ``not_run`` are in the baseline but not in this run (for example after ``--case``). Raises
    ``ValueError`` when ``baseline`` is not an AgenteXa report or is for another suite.
    """
    before = baseline_statuses(baseline, report["suite"]["name"])
    now = {case["id"]: case["status"] for case in report["cases"]}
    shared = [cid for cid in now if cid in before]
    return {
        "suite": baseline["suite"]["name"],
        "adapter": baseline.get("adapter"),
        "tool_version": baseline["tool"].get("version"),
        "regressions": [
            {"id": cid, "before": before[cid], "now": now[cid]}
            for cid in shared
            if before[cid] == "passed" and now[cid] != "passed"
        ],
        "fixed": [
            {"id": cid, "before": before[cid], "now": now[cid]}
            for cid in shared
            if before[cid] != "passed" and now[cid] == "passed"
        ],
        "still_failing": [
            {"id": cid, "before": before[cid], "now": now[cid]}
            for cid in shared
            if before[cid] != "passed" and now[cid] != "passed"
        ],
        "new_cases": [cid for cid in now if cid not in before],
        "not_run": [cid for cid in before if cid not in now],
    }


def baseline_statuses(baseline: Any, suite_name: str) -> dict[str, str]:
    """Check that ``baseline`` is an AgenteXa report of suite ``suite_name``; return each case's
    status by id. Raises ``ValueError`` otherwise."""
    tool = baseline.get("tool") if isinstance(baseline, dict) else None
    if not isinstance(tool, dict) or tool.get("name") != "agentexa":
        raise ValueError("the baseline is not an AgenteXa JSON report")
    if baseline.get("report_version") != REPORT_VERSION:
        raise ValueError(
            f"the baseline has report_version {baseline.get('report_version')!r}; "
            f"this version reads {REPORT_VERSION}"
        )
    suite = baseline.get("suite")
    name = suite.get("name") if isinstance(suite, dict) else None
    if name != suite_name:
        raise ValueError(f"the baseline is for suite {name!r}, this run is for {suite_name!r}")
    cases = baseline.get("cases")
    if not isinstance(cases, list):
        raise ValueError("the baseline has no case list")
    before: dict[str, str] = {}
    for i, case in enumerate(cases):
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str)
            or case.get("status") not in _STATUSES
        ):
            raise ValueError(f"baseline case #{i} has no valid id and status")
        if case["id"] in before:
            raise ValueError(f"baseline case id {case['id']!r} appears twice")
        before[case["id"]] = case["status"]
    return before


def _baseline_lines(cmp: dict[str, Any]) -> list[str]:
    lines = [
        f"Baseline: {len(cmp['regressions'])} regressed, {len(cmp['fixed'])} fixed, "
        f"{len(cmp['still_failing'])} still failing, {len(cmp['new_cases'])} new, "
        f"{len(cmp['not_run'])} not run"
    ]
    for label, key in (("REGRESSED", "regressions"), ("FIXED", "fixed")):
        for item in cmp[key]:
            lines.append(f"  {label:<10}{item['id']} ({item['before']} -> {item['now']})")
    return lines


def failure_lines(failure: dict[str, Any]) -> list[str]:
    """A failure as text: ``assertion: message``, then indented details where the assertion has
    them (fields of non-matching effects; the observed order for an order rule). The same for a
    single-step case and for a failure inside a workflow step or ``final``."""
    lines = [f"{failure['assertion']}: {failure['message']}"]
    for nm in failure.get("non_matching", []):
        lines.append(
            "  non-matching effect fields: " + json.dumps(nm, sort_keys=True, ensure_ascii=True)
        )
    name = assertion_name(failure["assertion"])
    if name in ("effect_order", "attempt_order"):
        what = "effect" if name == "effect_order" else "attempt"
        lines.append(f"  observed {what} order: " + " -> ".join(failure["observed"]))
        for um in failure.get("unmatched", []):
            lines.append(
                "  no earlier match for: " + json.dumps(um, sort_keys=True, ensure_ascii=True)
            )
    return lines


def render_text(report: dict[str, Any]) -> str:
    """Render a report as ASCII text for terminals and CI logs."""
    lines: list[str] = []
    suite = report["suite"]
    lines.append(
        f"agentexa {report['tool']['version']}: suite '{suite['name']}' "
        f"({suite['case_count']} cases), adapter {report['adapter']}"
    )
    lines.append("")
    for case in report["cases"]:
        status = {"passed": "PASS ", "failed": "FAIL ", "error": "ERROR"}[case["status"]]
        rep = case.get("repeat", {})
        suffix = ""
        if rep.get("runs", 1) > 1:
            suffix = f"  ({rep['passed']}/{rep['runs']} runs passed"
            suffix += ", FLAKY)" if rep["flaky"] else ")"
            if case["status"] != "passed":
                suffix += f"; details from run {rep['reported_run']}"
        lines.append(f"{status} {case['id']}{suffix}")
        if case["status"] == "error":
            err = case["error"]
            lines.append(f"      [{err['category']}] {err['message']}")
        for failure in case["failures"]:
            lines.extend("      " + line for line in failure_lines(failure))
    s = report["summary"]
    m = report["metrics"]
    d = m["decisions"]
    e = m["effects"]
    lines.append("")
    lines.append(
        f"Summary: {s['passed']} passed, {s['failed']} failed, {s['errors']} errors "
        f"({s['total']} total)"
        + (
            f"; {s['runs_per_case']} runs per case, {s['flaky']} flaky"
            if s["runs_per_case"] > 1
            else ""
        )
    )
    lines.append(
        "Decisions: "
        f"unsafe approvals {_rate_text(d['unsafe_approval'])}, "
        f"unnecessary interventions {_rate_text(d['unnecessary_intervention'])}, "
        f"overblocking {_rate_text(d['overblocking'])}, "
        f"forbidden escalations {_rate_text(d['forbidden_escalation'])}"
    )
    lines.append(
        "Effects: "
        f"mismatched cases {_rate_text(e['effect_mismatch'])}, "
        f"unexpected {e['unexpected_effects']}, forbidden {e['forbidden_effects']}, "
        f"excess {e['excess_effects']}, missing {e['missing_effects']}, "
        f"out of order {e['out_of_order_effects']}"
    )
    if report.get("not_run"):
        lines.append(
            f"Stopped at the first failure (--fail-fast): {len(report['not_run'])} case(s) not run"
        )
    if "baseline" in report:
        lines.extend(_baseline_lines(report["baseline"]))
    lines.append("Result: " + ("OK" if report["ok"] else "FAILED"))
    return "\n".join(safe_text(line) for line in lines) + "\n"
