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
from pathlib import Path
from typing import Any

from . import __version__
from .contracts import BUILTIN_SUITES, ActionSuite, ContractError
from .junit import render_junit
from .report import render_text
from .runner import MAX_REPEAT, check_timeout, run_action_suite

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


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
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        suite = ActionSuite.load(args.suite)
    except ContractError as exc:
        print(f"error: invalid suite: {exc}", file=sys.stderr)
        return EXIT_USAGE

    if args.command == "contracts":
        print(f"suite '{suite.name}' (schema {suite.schema_version}): {len(suite.cases)} cases")
        for case in suite.cases:
            if case.expect is None:
                decisions = ">".join(step.expect.decision.value for step in case.steps)
                kinds = sorted({f.kind for step in case.steps for f in step.faults})
                print(
                    f"  {case.id:<40} steps  {decisions} faults {','.join(kinds) or '-'} "
                    "(workflow; needs a workflow adapter)"
                )
                continue
            faults = ",".join(f.kind for f in case.faults) or "-"
            print(f"  {case.id:<40} expect {case.expect.decision.value:<4} faults {faults}")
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
    if args.cases:
        try:
            suite = suite.subset(args.cases)
        except ContractError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
    try:
        adapter = load_adapter(args.adapter, args.adapter_dir)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE

    report = run_action_suite(
        suite, adapter, adapter_name=args.adapter, repeat=args.repeat, timeout=args.timeout
    )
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
