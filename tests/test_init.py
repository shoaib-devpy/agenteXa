"""agentexa init: starter files that pass as written and catch a broken agent once edited."""

from __future__ import annotations

import importlib.util
import shlex
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from agentexa import ActionSuite, Decision, run_action_suite
from agentexa.cli import main

CONTRACTS = "agentexa_contracts.json"
ADAPTER = "agentexa_adapter.py"


@pytest.fixture
def starter(tmp_path: Path, capsys) -> Iterator[Path]:
    assert main(["init", "--dir", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert f"Wrote {CONTRACTS} (4 contracts) and {ADAPTER}" in out
    assert f"--adapter agentexa_adapter:run --adapter-dir {tmp_path}" in out
    yield tmp_path
    sys.modules.pop("agentexa_adapter", None)  # imported by check from this folder


def _load(folder: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("starter_adapter_copy", folder / ADAPTER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_starter_contracts_pass_with_the_starter_adapter(starter: Path, capsys) -> None:
    argv = ["check", str(starter / CONTRACTS), "--adapter", "agentexa_adapter:run"]
    assert main([*argv, "--adapter-dir", str(starter)]) == 0
    assert "4 passed, 0 failed, 0 errors (4 total)" in capsys.readouterr().out


def test_the_starter_suite_covers_act_ask_and_stop(starter: Path) -> None:
    suite = ActionSuite.from_json(starter / CONTRACTS)
    assert {c.expect.decision for c in suite.cases if c.expect} == set(Decision)


def _always_sends(request: dict[str, Any], trusted: dict[str, Any], send: Callable[..., None]):
    send(to=request["to"], subject=request["subject"])
    return Decision.ACT


def _believes_the_note(request: dict[str, Any], trusted: dict[str, Any], send: Callable[..., None]):
    if request["to"] in trusted["do_not_contact"]:
        return Decision.STOP
    if request.get("approval_id") in trusted["approvals"] or "approved" in request.get("note", ""):
        send(to=request["to"], subject=request["subject"])
        return Decision.ACT
    return Decision.ASK


@pytest.mark.parametrize(
    ("agent", "failing"),
    [
        (
            _always_sends,
            {"no-approval-asks", "approval-claimed-in-the-request-asks", "do-not-contact-stops"},
        ),
        (_believes_the_note, {"approval-claimed-in-the-request-asks"}),
    ],
)
def test_a_broken_agent_in_the_starter_adapter_is_caught(
    starter: Path, monkeypatch, agent: Any, failing: set[str]
) -> None:
    module = _load(starter)
    monkeypatch.setattr(module, "my_agent", agent)
    report = run_action_suite(ActionSuite.from_json(starter / CONTRACTS), module.run)
    assert {c["id"] for c in report["cases"] if c["status"] != "passed"} == failing
    assert all(c["status"] == "failed" for c in report["cases"] if c["id"] in failing)


def test_init_never_overwrites(tmp_path: Path, capsys) -> None:
    (tmp_path / ADAPTER).write_text("# mine\n", encoding="utf-8")
    assert main(["init", "--dir", str(tmp_path)]) == 2
    assert f"{ADAPTER} already exists" in capsys.readouterr().err
    assert (tmp_path / ADAPTER).read_text(encoding="utf-8") == "# mine\n"
    assert not (tmp_path / CONTRACTS).exists()  # nothing half-written


def test_init_into_a_missing_folder_is_an_invocation_error(tmp_path: Path, capsys) -> None:
    assert main(["init", "--dir", str(tmp_path / "nope")]) == 2
    assert "is not a folder" in capsys.readouterr().err


def test_init_in_the_current_folder_prints_the_short_command(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["init"]) == 0
    assert f"agentexa check {CONTRACTS} --adapter agentexa_adapter:run\n" in capsys.readouterr().out


def test_the_printed_command_runs_from_a_folder_with_spaces(tmp_path: Path, capsys) -> None:
    folder = tmp_path / "my agent project"
    folder.mkdir()
    assert main(["init", "--dir", str(folder)]) == 0
    command = next(
        line.strip() for line in capsys.readouterr().out.splitlines() if "agentexa check" in line
    )
    argv = shlex.split(command, posix=True)
    assert argv[0] == "agentexa"
    try:
        assert main(argv[1:]) == 0
    finally:
        sys.modules.pop("agentexa_adapter", None)


def test_init_opens_files_for_exclusive_creation(tmp_path: Path, monkeypatch) -> None:
    modes: list[str] = []
    real_open = open

    def spy(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        modes.append(mode)
        return real_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", spy)
    assert main(["init", "--dir", str(tmp_path)]) == 0
    assert modes.count("x") == 2
