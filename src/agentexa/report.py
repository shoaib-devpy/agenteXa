"""Report construction (JSON-serializable dict) and plain-text rendering.

Reports never include full case inputs, states or effect payloads. Failure
diagnostics show only values named by the failing assertion, with
sensitive-looking keys redacted.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from . import __version__
from .metrics import compute_metrics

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
            "case_count": len(results),
        },
        "adapter": adapter,
        "ok": failed == 0 and errors == 0 and len(results) > 0,
        "summary": {
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "runs_per_case": repeat,
            "timeout_seconds": timeout,
            "flaky": flaky,
        },
        "metrics": compute_metrics(results, run_results),
        "cases": public,
    }


def _rate_text(r: dict[str, Any]) -> str:
    if r["rate"] is None:
        return f"{r['numerator']}/{r['denominator']} (n/a)"
    return f"{r['numerator']}/{r['denominator']}"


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
            lines.append(f"      {failure['assertion']}: {failure['message']}")
            for nm in failure.get("non_matching", []):
                lines.append(
                    "        non-matching effect fields: "
                    + json.dumps(nm, sort_keys=True, ensure_ascii=True)
                )
            if failure["assertion"].startswith(("effect_order", "attempt_order")):
                what = "effect" if failure["assertion"].startswith("effect") else "attempt"
                lines.append(f"        observed {what} order: " + " -> ".join(failure["observed"]))
                for um in failure.get("unmatched", []):
                    lines.append(
                        "        no earlier match for: "
                        + json.dumps(um, sort_keys=True, ensure_ascii=True)
                    )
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
    lines.append("Result: " + ("OK" if report["ok"] else "FAILED"))
    return "\n".join(lines) + "\n"
