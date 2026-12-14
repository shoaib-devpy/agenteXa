"""JUnit XML rendering of a report, for CI systems that display test results natively."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Any


def render_junit(report: dict[str, Any]) -> str:
    """One ``<testcase>`` per contract; failures and errors carry the diagnostics."""
    s = report["summary"]
    suite_name = report["suite"]["name"]
    root = ET.Element(
        "testsuites", tests=str(s["total"]), failures=str(s["failed"]), errors=str(s["errors"])
    )
    suite = ET.SubElement(
        root,
        "testsuite",
        name=suite_name,
        tests=str(s["total"]),
        failures=str(s["failed"]),
        errors=str(s["errors"]),
        skipped="0",
    )
    props = ET.SubElement(suite, "properties")
    for key, value in (
        ("adapter", report["adapter"]),
        ("agentexa.version", report["tool"]["version"]),
        ("runs_per_case", str(s["runs_per_case"])),
    ):
        ET.SubElement(props, "property", name=key, value=value)
    for case in report["cases"]:
        tc = ET.SubElement(suite, "testcase", classname=suite_name, name=case["id"])
        rep = case.get("repeat", {})
        runs = f" ({rep['passed']}/{rep['runs']} runs passed)" if rep.get("runs", 1) > 1 else ""
        if case["status"] == "failed":
            first = case["failures"][0]
            node = ET.SubElement(
                tc, "failure", type=first["assertion"], message=first["message"] + runs
            )
            node.text = "\n".join(f"{f['assertion']}: {f['message']}" for f in case["failures"])
        elif case["status"] == "error":
            err = case["error"]
            node = ET.SubElement(tc, "error", type=err["category"], message=err["message"] + runs)
            node.text = err["message"]
    ET.indent(root)
    return '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
