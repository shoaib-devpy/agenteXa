"""Helpers for running contracts inside an existing test suite (pytest, unittest, ...).

No test-framework dependency: ``assert_case`` raises ``ContractFailure`` (an
``AssertionError``), which every framework reports as a test failure::

    import pytest
    from agentexa import ActionSuite
    from agentexa.testing import assert_case

    SUITE = ActionSuite.from_json("contracts/refunds.json")

    @pytest.mark.parametrize("case_id", SUITE.case_ids)
    def test_refund_contract(case_id):
        assert_case(SUITE, case_id, my_adapter)
"""

from __future__ import annotations

from typing import Any

from .contracts import ActionSuite
from .report import render_text
from .runner import run_action_suite


class ContractFailure(AssertionError):
    """A contract failed or errored. ``report`` holds the full single-case report."""

    def __init__(self, message: str, report: dict[str, Any]) -> None:
        super().__init__(message)
        self.report = report


def run_case(suite: ActionSuite, case_id: str, adapter: Any, *, repeat: int = 1) -> dict[str, Any]:
    """Run one case and return its report (does not raise on failure)."""
    return run_action_suite(suite.subset([case_id]), adapter, repeat=repeat)


def assert_case(
    suite: ActionSuite, case_id: str, adapter: Any, *, repeat: int = 1
) -> dict[str, Any]:
    """Run one case; raise ContractFailure with readable diagnostics unless it passes."""
    report = run_case(suite, case_id, adapter, repeat=repeat)
    if not report["ok"]:
        case_lines = [
            ln
            for ln in render_text(report).splitlines()
            if ln.startswith(("PASS", "FAIL", "ERROR", "      "))
        ]
        raise ContractFailure(
            f"contract {case_id!r} did not pass:\n" + "\n".join(case_lines), report
        )
    return report
