"""CLI behavior and exit codes: 0 pass, 1 failure/error, 2 invalid invocation/config."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap

import pytest

from agentexa.cli import main

from .conftest import DEMO_SUITE, ROOT, minimal_case, suite_dict

DEMO = str(DEMO_SUITE)


def adapter_arg(name: str) -> list[str]:
    return ["--adapter", f"agentexa.demo_adapter:{name}"]


def test_check_reference_exits_0(capsys) -> None:
    assert main(["check", DEMO, *adapter_arg("reference")]) == 0
    out = capsys.readouterr().out
    assert "14 passed, 0 failed, 0 errors" in out
    assert "Result: OK" in out


@pytest.mark.parametrize("name", ["duplicate_refund", "always_stop", "crashing", "malformed"])
def test_check_defective_exits_1(name: str, capsys) -> None:
    assert main(["check", DEMO, *adapter_arg(name)]) == 1
    assert "Result: FAILED" in capsys.readouterr().out


def test_json_format_and_output_file(tmp_path, capsys) -> None:
    out_file = tmp_path / "report.json"
    code = main(
        ["check", DEMO, *adapter_arg("wrong_amount"), "--format", "json", "--output", str(out_file)]
    )
    assert code == 1
    stdout = json.loads(capsys.readouterr().out)
    assert stdout == json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout["summary"]["failed"] == 5


def test_contracts_command_lists_cases(capsys) -> None:
    assert main(["contracts", DEMO]) == 0
    out = capsys.readouterr().out
    assert "14 cases" in out
    assert "duplicate-delivery" in out


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["check", DEMO],
        ["check", DEMO, "--adapter", "no_colon"],
        ["check", DEMO, "--adapter", "agentexa.nope:x"],
        ["check", DEMO, "--adapter", "agentexa.demo_adapter:nope"],
        ["check", DEMO, "--adapter", "agentexa.demo_adapter:MAX_ATTEMPTS"],
        ["check", "missing.json", *adapter_arg("reference")],
        ["check", DEMO, *adapter_arg("reference"), "--format", "xml"],
    ],
)
def test_invalid_invocation_exits_2(argv: list[str], capsys) -> None:
    try:
        code = main(argv)
    except SystemExit as exc:  # argparse usage errors
        code = exc.code
    assert code == 2


def test_empty_suite_exits_2(tmp_path, capsys) -> None:
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"schema_version": 1, "name": "e", "cases": []}), encoding="utf-8")
    assert main(["contracts", str(path)]) == 2
    assert main(["check", str(path), *adapter_arg("reference")]) == 2
    assert "no cases" in capsys.readouterr().err


def test_unwritable_output_exits_2(tmp_path) -> None:
    target = tmp_path / "no-such-dir" / "r.json"
    assert main(["check", DEMO, *adapter_arg("reference"), "--output", str(target)]) == 2


def test_user_adapter_loaded_from_adapter_dir(tmp_path, capsys) -> None:
    (tmp_path / "my_adapter.py").write_text(
        textwrap.dedent(
            """
            from agentexa import Decision, Observation

            def run(ctx):
                return Observation(Decision.ACT)
            """
        ),
        encoding="utf-8",
    )
    suite = tmp_path / "s.json"
    suite.write_text(json.dumps(suite_dict(minimal_case())), encoding="utf-8")
    code = main(
        ["check", str(suite), "--adapter", "my_adapter:run", "--adapter-dir", str(tmp_path)]
    )
    assert code == 0


def test_module_entry_point_runs() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "agentexa", "check", DEMO, *adapter_arg("duplicate_refund")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "duplicate-delivery" in proc.stdout


def test_custom_adapter_example_passes(capsys) -> None:
    examples = ROOT / "examples"
    code = main(
        [
            "check",
            str(examples / "email_contracts.json"),
            "--adapter",
            "email_adapter:run",
            "--adapter-dir",
            str(examples),
        ]
    )
    assert code == 0
