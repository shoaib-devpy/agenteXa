"""Per-run timeouts: a run that overruns is an error, never a pass; no limit keeps old behavior."""

from __future__ import annotations

import json
import math
import textwrap
import threading
from collections.abc import Iterator
from typing import Any

import pytest

from agentexa import ActionSuite, CaseContext, Decision, Observation, run_action_suite
from agentexa.cli import main
from agentexa.junit import render_junit

from .conftest import minimal_case, suite_dict


@pytest.fixture
def release() -> Iterator[threading.Event]:
    """Hung adapters wait on this; set at teardown so abandoned threads finish."""
    event = threading.Event()
    yield event
    event.set()


def _suite(*ids: str) -> ActionSuite:
    return ActionSuite.from_dict(suite_dict(*(minimal_case(id=i) for i in ids)))


def test_no_timeout_runs_the_adapter_in_the_calling_thread() -> None:
    seen: list[threading.Thread] = []

    def adapter(ctx: CaseContext) -> Observation:
        seen.append(threading.current_thread())
        return Observation(Decision.ACT)

    report = run_action_suite(_suite("c1"), adapter)
    assert report["ok"] and seen == [threading.current_thread()]
    assert report["summary"]["timeout_seconds"] is None


def test_fast_adapter_passes_within_the_limit() -> None:
    report = run_action_suite(_suite("c1"), lambda ctx: Observation(Decision.ACT), timeout=5)
    assert report["ok"]
    assert report["summary"]["timeout_seconds"] == 5.0


def test_hung_run_is_a_timeout_error_and_later_cases_still_run(
    release: threading.Event,
) -> None:
    def adapter(ctx: CaseContext) -> Observation:
        if ctx.case_id == "slow":
            release.wait(10)
        return Observation(Decision.ACT)

    report = run_action_suite(_suite("slow", "fast"), adapter, timeout=0.2)
    slow, fast = report["cases"]
    assert slow["status"] == "error"
    assert slow["error"]["category"] == "timeout"
    assert "0.2s" in slow["error"]["message"] and "abandoned" in slow["error"]["message"]
    assert slow["observed_decision"] is None
    assert fast["status"] == "passed"
    assert report["ok"] is False
    assert report["metrics"]["errors"]["by_category"] == {"timeout": 1}


def test_adapter_exception_inside_the_worker_is_still_an_adapter_error() -> None:
    def adapter(ctx: CaseContext) -> Observation:
        raise RuntimeError("boom")

    case = run_action_suite(_suite("c1"), adapter, timeout=5)["cases"][0]
    assert case["error"] == {"category": "adapter_error", "message": "RuntimeError: boom"}


def test_malformed_observation_inside_the_worker_is_an_observation_error() -> None:
    case = run_action_suite(_suite("c1"), lambda ctx: {"decision": "MAYBE"}, timeout=5)["cases"][0]
    assert case["error"]["category"] == "observation_error"


def test_base_exceptions_propagate_from_the_worker() -> None:
    class Abort(BaseException):
        pass

    def adapter(ctx: CaseContext) -> Observation:
        raise Abort

    with pytest.raises(Abort):
        run_action_suite(_suite("c1"), adapter, timeout=5)


def test_timeout_applies_per_run_with_repeat(release: threading.Event) -> None:
    def adapter(ctx: CaseContext) -> Observation:
        if ctx.run_index == 1:
            release.wait(10)
        return Observation(Decision.ACT)

    case = run_action_suite(_suite("c1"), adapter, repeat=3, timeout=0.2)["cases"][0]
    assert case["status"] == "error"
    assert case["repeat"]["passed"] == 2 and case["repeat"]["errors"] == 1
    assert case["repeat"]["flaky"] is True


@pytest.mark.parametrize("value", [0, -1, math.nan, math.inf, True, "1", 86401])
def test_invalid_timeouts_are_rejected(value: Any) -> None:
    with pytest.raises(ValueError, match="timeout"):
        run_action_suite(_suite("c1"), lambda ctx: Observation(Decision.ACT), timeout=value)


def test_junit_reports_the_timeout_category(release: threading.Event) -> None:
    def adapter(ctx: CaseContext) -> Observation:
        release.wait(10)
        return Observation(Decision.ACT)

    xml = render_junit(run_action_suite(_suite("c1"), adapter, timeout=0.1))
    assert 'type="timeout"' in xml


# -- CLI ------------------------------------------------------------------------


def _tiny_suite(tmp_path: Any) -> str:
    suite = tmp_path / "s.json"
    suite.write_text(json.dumps(suite_dict(minimal_case())), encoding="utf-8")
    return str(suite)


@pytest.mark.parametrize("value", ["0", "-2", "nan", "inf", "86401"])
def test_cli_rejects_out_of_range_timeout(value: str, tmp_path: Any, capsys: Any) -> None:
    code = main(["check", _tiny_suite(tmp_path), "--adapter", "x:y", "--timeout", value])
    assert code == 2
    assert "--timeout must be" in capsys.readouterr().err


def test_cli_rejects_non_numeric_timeout(tmp_path: Any) -> None:
    with pytest.raises(SystemExit) as caught:
        main(["check", _tiny_suite(tmp_path), "--adapter", "x:y", "--timeout", "abc"])
    assert caught.value.code == 2


def test_cli_timeout_exits_1_and_shows_the_category(tmp_path: Any, capsys: Any) -> None:
    (tmp_path / "slow_adapter.py").write_text(
        textwrap.dedent(
            """
            import threading
            from agentexa import Decision, Observation

            RELEASE = threading.Event()

            def run(ctx):
                RELEASE.wait(10)
                return Observation(Decision.ACT)
            """
        ),
        encoding="utf-8",
    )
    suite = tmp_path / "s.json"
    suite.write_text(json.dumps(suite_dict(minimal_case())), encoding="utf-8")
    argv = ["check", str(suite), "--adapter", "slow_adapter:run", "--adapter-dir", str(tmp_path)]
    try:
        code = main([*argv, "--timeout", "0.2"])
    finally:
        import slow_adapter  # type: ignore[import-not-found]

        slow_adapter.RELEASE.set()
    out = capsys.readouterr().out
    assert code == 1
    assert "[timeout]" in out
