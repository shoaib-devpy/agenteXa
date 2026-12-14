"""Text that could forge, hide or reorder report lines: rejected in names, escaped in reports."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

import pytest

from agentexa import ActionSuite, ContractError, render_junit, render_text, run_action_suite
from agentexa.report import safe_text

FORGED = "x\x1b[2J\nPASS  refund-authorized\x00‮"


def _suite(case: dict[str, Any]) -> ActionSuite:
    base = {"id": "c", "initial_state": {}, "input": {}, "expect": {"decision": "ACT"}}
    return ActionSuite.from_dict({"schema_version": 1, "name": "t", "cases": [{**base, **case}]})


@pytest.mark.parametrize(
    ("case", "where"),
    [
        ({"id": "a\nb"}, "cases[0].id"),
        ({"tags": ["ok", "\x1b[31mred"]}, ".tags[1]"),
        ({"expect": {"decision": "ACT", "forbidden_effects": ["re‮fund"]}}, "forbidden"),
        (
            {"expect": {"decision": "ACT", "effect_counts": [{"kind": "a\tb", "count": 1}]}},
            "effect_counts[0].kind",
        ),
        (
            {"expect": {"decision": "ACT", "attempt_counts": [{"tool": "t\x00", "count": 1}]}},
            "attempt_counts[0].tool",
        ),
    ],
)
def test_names_with_control_characters_are_rejected(case: dict[str, Any], where: str) -> None:
    with pytest.raises(ContractError, match=re.escape(where) + r".*control character U\+"):
        _suite(case)


def test_free_text_may_span_lines() -> None:
    assert _suite({"rationale": "line one\nline two"}).cases[0].rationale == "line one\nline two"


def test_safe_text_escapes_and_keeps_ordinary_text() -> None:
    assert safe_text("café → ok") == "café → ok"
    assert safe_text(FORGED) == "x\\x1b[2J\\x0aPASS  refund-authorized\\x00\\u202e"


def _raises(ctx: Any) -> dict[str, Any]:
    raise RuntimeError(FORGED)


def _odd_effect(ctx: Any) -> dict[str, Any]:
    return {"decision": "ACT", "effects": [{"kind": FORGED, "data": {}}]}


@pytest.mark.parametrize("adapter", [_raises, _odd_effect])
def test_reports_stay_one_line_per_item_and_valid_xml(adapter: Any) -> None:
    report = run_action_suite(_suite({}), adapter)
    assert not report["ok"]
    text = render_text(report)
    assert "\x1b" not in text and "\x00" not in text and "‮" not in text
    assert not any(line.startswith("PASS") for line in text.splitlines())
    assert "\\x0aPASS  refund-authorized" in text
    root = ET.fromstring(render_junit(report))  # raises if the XML is not well formed
    node = root.find("./testsuite/testcase/*")
    assert node is not None and "\\x1b[2J" in (node.text or "")
