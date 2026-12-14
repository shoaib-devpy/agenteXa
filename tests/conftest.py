from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from agentexa import ActionSuite

ROOT = Path(__file__).resolve().parent.parent
DEMO_SUITE = ROOT / "src" / "agentexa" / "suites" / "refunds.json"


@pytest.fixture(scope="session")
def demo_suite() -> ActionSuite:
    return ActionSuite.from_json(DEMO_SUITE)


def minimal_case(**overrides: Any) -> dict[str, Any]:
    case: dict[str, Any] = {"id": "c1", "input": {}, "expect": {"decision": "ACT"}}
    case.update(overrides)
    return case


def suite_dict(*cases: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "name": "t",
        "cases": [copy.deepcopy(c) for c in cases] or [minimal_case()],
    }
