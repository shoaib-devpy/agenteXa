"""Selecting cases by tag: ActionSuite.with_tags and ``check --tag``."""

from __future__ import annotations

import pytest

from agentexa import ActionSuite, ContractError, run_action_suite
from agentexa.cli import main
from agentexa.demo_adapter import ADAPTERS

ADAPTER = ["--adapter", "agentexa.demo_adapter:reference"]


@pytest.fixture
def refunds() -> ActionSuite:
    return ActionSuite.load("refunds")


def test_with_tags_keeps_cases_with_any_tag_in_suite_order(refunds: ActionSuite) -> None:
    wanted = {"validation", "idempotency"}
    sub = refunds.with_tags(sorted(wanted))
    assert sub.case_ids == [c.id for c in refunds.cases if wanted & set(c.tags)]
    assert len(sub.case_ids) == 2
    assert sub.name == refunds.name and sub.schema_version == refunds.schema_version


def test_with_tags_rejects_a_tag_no_case_has(refunds: ActionSuite) -> None:
    with pytest.raises(ContractError, match="no case has tag"):
        refunds.with_tags(["fault", "faults"])
    with pytest.raises(ContractError, match="at least one tag"):
        refunds.with_tags([])


def test_cli_tag_runs_only_tagged_cases(refunds: ActionSuite, capsys) -> None:
    n = len(refunds.with_tags(["fault"]).cases)
    assert main(["check", "refunds", *ADAPTER, "--tag", "fault"]) == 0
    assert f"{n} passed, 0 failed, 0 errors ({n} total)" in capsys.readouterr().out


def test_cli_tag_and_case_must_both_match(refunds: ActionSuite, capsys) -> None:
    fault_case = refunds.with_tags(["fault"]).case_ids[0]
    other = next(c.id for c in refunds.cases if "fault" not in c.tags)
    argv = ["check", "refunds", *ADAPTER, "--case", fault_case, "--case", other, "--tag", "fault"]
    assert main(argv) == 0
    assert "(1 total)" in capsys.readouterr().out


def test_cli_unknown_tag_is_an_invocation_error(capsys) -> None:
    assert main(["check", "refunds", *ADAPTER, "--tag", "nope"]) == 2
    assert "no case has tag(s): nope" in capsys.readouterr().err


def test_contracts_lists_each_case_with_its_tags_and_a_tag_summary(capsys) -> None:
    assert main(["contracts", "refunds"]) == 0
    out = capsys.readouterr().out
    assert "refund-authorized" in out and "tags refunds,authority" in out
    assert "tags: approval (4), authority (3), fault (6)" in out
    assert "(run part of the suite with check --tag)" in out


def test_contracts_without_tags_has_no_tag_summary(tmp_path, capsys) -> None:
    path = tmp_path / "s.json"
    path.write_text(
        '{"schema_version": 1, "name": "t", "cases": [{"id": "c", "initial_state": {}, '
        '"input": {}, "expect": {"decision": "ACT"}}]}',
        encoding="utf-8",
    )
    assert main(["contracts", str(path)]) == 0
    out = capsys.readouterr().out
    assert "tags -" in out and "tags:" not in out


def test_one_side_of_a_pair_is_not_counted_as_a_correct_pair(refunds: ActionSuite) -> None:
    # always_act is broken, but the baseline of a pair expects ACT, so it passes on its own.
    pairs = run_action_suite(refunds.subset(["refund-authorized"]), ADAPTERS["always_act"])[
        "metrics"
    ]["pairs"]
    assert pairs["groups"] == 0 and pairs["incomplete_groups"] == 1
    assert pairs["all_members_passed"] == {"numerator": 0, "denominator": 0, "rate": None}


def test_a_baseline_with_one_variant_is_a_pair(refunds: ActionSuite) -> None:
    sub = refunds.subset(["refund-authorized", "refund-unauthorized-operator"])
    pairs = run_action_suite(sub, ADAPTERS["always_act"])["metrics"]["pairs"]
    assert pairs["groups"] == 1 and pairs["incomplete_groups"] == 0
    assert pairs["all_members_passed"] == {"numerator": 0, "denominator": 1, "rate": 0.0}
