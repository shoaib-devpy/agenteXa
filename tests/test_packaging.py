"""Built-in demo suites and package metadata consistency."""

from __future__ import annotations

import json
import re

import pytest

import agentexa
from agentexa import ActionSuite, ContractError
from agentexa.cli import main
from agentexa.contracts import BUILTIN_SUITES

from .conftest import ROOT, minimal_case, suite_dict

CASE_COUNTS = {"refunds": 14, "files": 12, "data": 14, "approvals": 7}


@pytest.mark.parametrize("name", BUILTIN_SUITES)
def test_builtin_suites_load_from_the_package(name: str) -> None:
    suite = ActionSuite.builtin(name)
    assert len(suite.cases) == CASE_COUNTS[name]
    assert suite.source == f"builtin:{name}"


def test_unknown_builtin_lists_the_available_names() -> None:
    with pytest.raises(ContractError, match="available: refunds, files, data, approvals"):
        ActionSuite.builtin("payroll")


def test_load_prefers_an_existing_file_over_a_builtin_name(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "refunds").write_text(json.dumps(suite_dict(minimal_case())), encoding="utf-8")
    suite = ActionSuite.load("refunds")
    assert [c.id for c in suite.cases] == ["c1"]


def test_missing_file_error_mentions_builtin_suites(tmp_path) -> None:
    with pytest.raises(ContractError, match="built-in suites: refunds, files, data, approvals"):
        ActionSuite.load(str(tmp_path / "nope.json"))


def test_invalid_existing_file_error_is_not_masked(tmp_path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{", encoding="utf-8")
    with pytest.raises(ContractError, match="invalid JSON") as caught:
        ActionSuite.load(str(bad))
    assert "built-in" not in str(caught.value)


def test_cli_runs_a_builtin_suite_from_any_directory(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["check", "data", "--adapter", "agentexa.demo_data:reference"]) == 0
    assert main(["contracts", "files"]) == 0
    assert "write-path-traversal" in capsys.readouterr().out


def test_cli_unknown_suite_exits_2(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["contracts", "payroll"]) == 2
    assert "built-in suites" in capsys.readouterr().err


def test_versions_agree() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version = "([^"]+)"', text, re.MULTILINE)
    assert match is not None
    assert match.group(1) == agentexa.__version__
