"""Command-line interface.

Exit codes: 0 all contracts passed; 1 at least one contract failed or errored;
2 invalid invocation or configuration (bad arguments, invalid suite, adapter
that cannot be loaded).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections.abc import Sequence
from importlib import resources
from pathlib import Path
from typing import Any

from . import __version__
from .contracts import BUILTIN_SUITES, ActionSuite, ContractError
from .junit import render_junit
from .report import baseline_statuses, compare_reports, render_text
from .runner import MAX_REPEAT, check_timeout, run_action_suite
from .schema import suite_schema

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2
MAX_BASELINE_BYTES = 64 * 1024 * 1024


class ConfigError(Exception):
    pass


def load_adapter(spec: str, adapter_dir: str | None = ".") -> Any:
    """Import ``module:attribute``. Adapters are trusted code; never load untrusted modules."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ConfigError(f"--adapter must look like 'module:attribute', got {spec!r}")
    if adapter_dir is not None:
        path = str(Path(adapter_dir).resolve())
        if path not in sys.path:
            sys.path.insert(0, path)
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        raise ConfigError(
            f"cannot import adapter module {module_name!r}: {type(exc).__name__}: {exc}"
        ) from exc
    target: Any = module
    for part in attr.split("."):
        if not hasattr(target, part):
            raise ConfigError(f"adapter module {module_name!r} has no attribute {attr!r}")
        target = getattr(target, part)
    if not callable(target) and not callable(getattr(target, "run", None)):
        raise ConfigError(f"adapter {spec!r} is neither callable nor has a callable 'run'")
    return target


SUITE_HELP = "path to a JSON contract suite, or the name of a built-in demo suite: " + ", ".join(
    BUILTIN_SUITES
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentexa",
        description="Contract tests for the decisions and observed effects of tool-using agents.",
        epilog="Exit codes: 0 all passed, 1 failures or errors, 2 invalid invocation or config.",
    )
    parser.add_argument("--version", action="version", version=f"agentexa {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser(
        "init", help="write a starter contract file and adapter that pass, ready to edit"
    )
    init.add_argument("--dir", default=".", help="folder to write the two files into (default: .)")

    schema = sub.add_parser(
        "schema", help="write the JSON Schema of suite files, for editor completion and checks"
    )
    schema.add_argument("path", nargs="?", help="file to write (default: print to standard output)")

    contracts = sub.add_parser("contracts", help="validate a suite file and list its cases")
    contracts.add_argument("suite", help=SUITE_HELP)

    check = sub.add_parser("check", help="run a suite against an adapter")
    check.add_argument("suite", help=SUITE_HELP)
    check.add_argument("--adapter", required=True, help="trusted adapter as module:attribute")
    check.add_argument(
        "--adapter-dir",
        default=".",
        help="directory prepended to sys.path for importing the adapter (default: .)",
    )
    check.add_argument("--format", choices=("text", "json"), default="text")
    check.add_argument("--output", help="also write the JSON report to this file")
    check.add_argument("--junit", help="also write a JUnit XML report to this file")
    check.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="run each case N times; a case passes only if every run passes (default: 1)",
    )
    check.add_argument(
        "--timeout",
        type=float,
        metavar="SECONDS",
        help="report a run that takes longer than this as a timeout error; the late run is "
        "abandoned, not stopped (default: no limit)",
    )
    check.add_argument(
        "--case",
        action="append",
        dest="cases",
        metavar="ID",
        help="run only this case (repeatable)",
    )
    check.add_argument(
        "--tag",
        action="append",
        dest="tags",
        metavar="TAG",
        help="run only cases with this tag (repeatable: a case with any of the tags runs; "
        "with --case, a case must match both)",
    )
    check.add_argument(
        "--fail-fast",
        action="store_true",
        help="stop at the first case that fails or errors; later cases are reported as not "
        "run (saves cost with a paid model)",
    )
    check.add_argument(
        "--baseline",
        metavar="REPORT",
        help="an earlier JSON report (from --output) of the same suite: list the cases that "
        "regressed or were fixed since then (the exit code is unchanged)",
    )
    return parser


def _read_baseline(path: str, suite_name: str) -> dict[str, Any]:
    """Read and check a baseline report before any case runs."""
    p = Path(path)
    try:
        if p.stat().st_size > MAX_BASELINE_BYTES:
            raise ConfigError(f"baseline {path!r} is larger than {MAX_BASELINE_BYTES} bytes")
        data = json.loads(p.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read baseline {path!r}: {exc.strerror}") from exc
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ConfigError(f"baseline {path!r} is not valid JSON: {exc}") from exc
    try:
        baseline_statuses(data, suite_name)
    except ValueError as exc:
        raise ConfigError(f"baseline {path!r}: {exc}") from exc
    return data  # type: ignore[no-any-return]


INIT_FILES = (
    ("contracts.json", "agentexa_contracts.json"),
    ("adapter.py.template", "agentexa_adapter.py"),
)


def _shell_arg(text: str) -> str:
    """Quote a path for a printed command when it has spaces (works in cmd, PowerShell, sh)."""
    return f'"{text}"' if any(c.isspace() for c in text) else text


def _init(folder: str) -> int:
    target = Path(folder)
    if not target.is_dir():
        print(f"error: {folder!r} is not a folder", file=sys.stderr)
        return EXIT_USAGE
    existing = [name for _, name in INIT_FILES if (target / name).exists()]
    if existing:
        print(
            f"error: {' and '.join(existing)} already "
            f"{'exists' if len(existing) == 1 else 'exist'} in {folder!r}; nothing was written",
            file=sys.stderr,
        )
        return EXIT_USAGE
    templates = resources.files("agentexa") / "templates"
    try:
        for source, name in INIT_FILES:
            # "x": never overwrite, even if the file appeared after the check above.
            with open(target / name, "x", encoding="utf-8") as out:
                out.write((templates / source).read_text("utf-8"))
    except OSError as exc:
        print(f"error: cannot write starter files: {exc}", file=sys.stderr)
        return EXIT_USAGE
    adapter_dir = "" if folder == "." else f" --adapter-dir {_shell_arg(folder)}"
    contracts = INIT_FILES[0][1] if folder == "." else _shell_arg(str(target / INIT_FILES[0][1]))
    print(
        f"Wrote {INIT_FILES[0][1]} (4 contracts) and {INIT_FILES[1][1]} in {folder!r}.\n\n"
        "Run them (all four pass):\n"
        f"  agentexa check {contracts} --adapter agentexa_adapter:run{adapter_dir}\n\n"
        "Then replace my_agent in agentexa_adapter.py with a call into your agent,\n"
        "and edit the contracts to say what it may do, must ask about, and must never do."
    )
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "init":
        return _init(args.dir)
    if args.command == "schema":
        text = json.dumps(suite_schema(), indent=2, ensure_ascii=True) + "\n"
        if args.path is None:
            sys.stdout.write(text)
            return EXIT_OK
        try:
            Path(args.path).write_text(text, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write schema: {exc}", file=sys.stderr)
            return EXIT_USAGE
        ref = Path(args.path).as_posix()  # backslashes are escapes inside a JSON string
        print(f'Wrote {args.path}. Point a suite at it with "$schema": "{ref}".')
        return EXIT_OK
    try:
        suite = ActionSuite.load(args.suite)
    except ContractError as exc:
        print(f"error: invalid suite: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.command == "contracts":
        print(f"suite '{suite.name}' (schema {suite.schema_version}): {len(suite.cases)} cases")
        tag_counts: dict[str, int] = {}
        for case in suite.cases:
            tags = ",".join(case.tags) or "-"
            for tag in case.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
            if case.expect is None:
                decisions = ">".join(step.expect.decision.value for step in case.steps)
                kinds = sorted({f.kind for step in case.steps for f in step.faults})
                print(
                    f"  {case.id:<40} steps  {decisions} faults {','.join(kinds) or '-'} "
                    f"tags {tags} (workflow; needs a workflow adapter)"
                )
                continue
            faults = ",".join(f.kind for f in case.faults) or "-"
            print(
                f"  {case.id:<40} expect {case.expect.decision.value:<4} faults {faults} "
                f"tags {tags}"
            )
        if tag_counts:
            print(
                "tags: "
                + ", ".join(f"{tag} ({n})" for tag, n in sorted(tag_counts.items()))
                + "  (run part of the suite with check --tag)"
            )
        return EXIT_OK

    if not 1 <= args.repeat <= MAX_REPEAT:
        print(f"error: --repeat must be between 1 and {MAX_REPEAT}", file=sys.stderr)
        return EXIT_USAGE
    if args.timeout is not None:
        try:
            check_timeout(args.timeout)
        except ValueError as exc:
            print(f"error: --{exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        if args.cases:
            suite = suite.subset(args.cases)
        if args.tags:
            suite = suite.with_tags(args.tags)
    except ContractError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    try:
        baseline = _read_baseline(args.baseline, suite.name) if args.baseline else None
        adapter = load_adapter(args.adapter, args.adapter_dir)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    report = run_action_suite(
        suite,
        adapter,
        adapter_name=args.adapter,
        repeat=args.repeat,
        timeout=args.timeout,
        fail_fast=args.fail_fast,
    )
    if baseline is not None:
        report["baseline"] = compare_reports(baseline, report)
    as_json = json.dumps(report, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    for target, content in ((args.output, as_json), (args.junit, None)):
        if not target:
            continue
        try:
            Path(target).write_text(content or render_junit(report), encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write report: {exc}", file=sys.stderr)
            return EXIT_USAGE
    sys.stdout.write(as_json if args.format == "json" else render_text(report))
    return EXIT_OK if report["ok"] else EXIT_FAILED


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
