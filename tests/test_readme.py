"""The README's commands run, its shown output matches, and its examples are valid.

Shell commands on built-in suites run for real. Commands on placeholder files (your own
contracts and adapters) are only parsed, so a documented option that does not exist fails.
Each ``text`` block must appear, line by line and in order, in the output of the command
just before it (passing cases may be left out). JSON examples must be valid contracts, and
Python examples must compile and import only names that exist.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

from agentexa import ActionSuite
from agentexa.cli import _parser, main

README = Path(__file__).resolve().parent.parent / "README.md"
PLACEHOLDERS = ("my_contracts.json", "contracts.json", "my_adapters")


def _blocks() -> list[tuple[str, str, int]]:
    """(language, body, line number) for every fenced block."""
    out = []
    lines = README.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        match = re.match(r"^```(\w*)\s*$", lines[i])
        if match:
            start = i + 1
            end = start
            while not lines[end].startswith("```"):
                end += 1
            out.append((match.group(1), "\n".join(lines[start:end]), start))
            i = end
        i += 1
    return out


BLOCKS = _blocks()


def _commands(body: str) -> list[list[str]]:
    return [shlex.split(line) for line in body.splitlines() if line.startswith("agentexa ")]


def _is_placeholder(argv: list[str]) -> bool:
    return any(p in arg for arg in argv for p in PLACEHOLDERS)


def _run(argv: list[str], capsys: Any) -> tuple[int, str]:
    code = main(argv[1:])
    return code, capsys.readouterr().out


def test_the_readme_has_blocks_of_each_kind() -> None:
    kinds = {lang for lang, _, _ in BLOCKS}
    assert {"sh", "text", "json", "python"} <= kinds


def test_shell_commands_run_and_shown_output_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.chdir(tmp_path)  # init, schema and --output write files here
    last_output: str | None = None
    checked_outputs = 0
    ran = 0
    try:
        for lang, body, line in BLOCKS:
            if lang == "sh":
                last_output = None
                for argv in _commands(body):
                    if _is_placeholder(argv):
                        _parser().parse_args(argv[1:])  # documented options must exist
                        continue
                    code, last_output = _run(argv, capsys)
                    ran += 1
                    assert code in (0, 1), f"README line {line}: {argv} exited {code}"
            elif lang == "text" and last_output is not None:
                actual = [ln.rstrip() for ln in last_output.splitlines()]
                position = 0
                for shown in body.splitlines():
                    if not shown.strip() or shown.strip() == "...":
                        continue
                    try:
                        position = actual.index(shown.rstrip(), position) + 1
                    except ValueError:
                        pytest.fail(
                            f"README line {line}: shown output line not found (in order) "
                            f"in the real output:\n{shown}\n\nreal output:\n{last_output}"
                        )
                checked_outputs += 1
    finally:
        sys.modules.pop("agentexa_adapter", None)  # imported from tmp_path by check
    assert ran >= 8 and checked_outputs >= 3


def _json_examples() -> list[tuple[str, int]]:
    return [(body, line) for lang, body, line in BLOCKS if lang == "json" and "..." not in body]


@pytest.mark.parametrize(("body", "line"), _json_examples(), ids=lambda v: str(v)[:20])
def test_json_examples_are_valid(body: str, line: int) -> None:
    text = body.strip()
    data: Any = json.loads(text if text.startswith("{") else "{" + text + "}")
    if "cases" in data:
        suite = data
    elif "id" in data:  # one case
        version = 2 if "steps" in data else 1
        suite = {"schema_version": version, "name": "readme", "cases": [data]}
    else:  # an "expect" fragment
        case = {"id": "readme", "input": {}, **data}
        suite = {"schema_version": 1, "name": "readme", "cases": [case]}
    ActionSuite.from_dict(suite)  # raises ContractError if the example is invalid
    jsonschema = pytest.importorskip("jsonschema")
    from agentexa.schema import suite_schema

    jsonschema.validate(suite, suite_schema())


@pytest.mark.parametrize(
    ("body", "line"),
    [(body, line) for lang, body, line in BLOCKS if lang == "python"],
    ids=lambda v: str(v)[:20],
)
def test_python_examples_compile_and_import_real_names(body: str, line: int) -> None:
    tree = ast.parse(body, filename=f"README.md:{line}")
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("agentexa"):
            module = importlib.import_module(node.module)
            for alias in node.names:
                assert hasattr(module, alias.name), (
                    f"README line {line}: {node.module} has no {alias.name}"
                )
