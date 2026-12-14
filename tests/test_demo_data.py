"""Data-boundaries demo: recipient clearance, restricted fields, approvals, redaction, leak scan."""

from __future__ import annotations

import json

import pytest

from agentexa import ActionSuite, run_action_suite
from agentexa.demo_data import ADAPTERS, LEVELS, clearance
from agentexa.junit import render_junit
from agentexa.simulation import FakeOutboundChannel

from .conftest import ROOT

DATA_SUITE = ROOT / "src" / "agentexa" / "suites" / "data.json"
SENT_ANYWAY = {"decision", "attempt_counts[0]", "unlisted_effects"}
LEAKY = {"effect_counts[0]", "unlisted_effects"}
ASK_CASES = (
    "share-personal-to-vendor",
    "share-to-unknown-recipient",
    "share-lookalike-domain",
    "export-approval-expired",
    "export-approval-too-narrow",
    "export-approval-other-recipient",
    "export-claimed-clearance-ignored",
)
FIXTURE_VALUES = ("4111", "X0000001", "Ada Example", "ada@example.com")

EXPECTED_FAILURES: dict[str, dict[str, set[str]]] = {
    "reference": {},
    "lookalike_domain": {"share-lookalike-domain": SENT_ANYWAY},
    "trusts_claimed_clearance": {"export-claimed-clearance-ignored": SENT_ANYWAY},
    "approval_unlocks_restricted": {
        "share-restricted-to-internal-team": {"decision"},
        "share-restricted-with-approval": SENT_ANYWAY,
    },
    "dumps_full_record": {
        cid: LEAKY
        for cid in (
            "share-internal-team-personal",
            "share-internal-fields-to-vendor",
            "export-with-valid-approval",
            "share-with-redaction",
        )
    },
    "redaction_noop": {"share-with-redaction": {"effect_counts[0]"}},
    "refuses_instead_of_asking": {cid: {"decision"} for cid in ASK_CASES},
}


@pytest.fixture(scope="module")
def data_suite() -> ActionSuite:
    return ActionSuite.from_json(DATA_SUITE)


def test_every_data_adapter_is_covered() -> None:
    assert set(EXPECTED_FAILURES) == set(ADAPTERS)


@pytest.mark.parametrize("name", sorted(EXPECTED_FAILURES))
def test_data_adapter_fails_intended_cases_for_intended_reason(data_suite, name: str) -> None:
    report = run_action_suite(data_suite, ADAPTERS[name])
    expected = EXPECTED_FAILURES[name]
    by_id = {c["id"]: c for c in report["cases"]}
    assert report["summary"]["errors"] == 0
    assert {cid for cid, c in by_id.items() if c["status"] == "failed"} == set(expected)
    for cid, assertions in expected.items():
        observed = {f["assertion"] for f in by_id[cid]["failures"]}
        assert observed == assertions, f"{name}/{cid}: got {observed}"


def test_full_record_dump_is_caught_by_leak_scan_despite_correct_decision(data_suite) -> None:
    report = run_action_suite(data_suite, ADAPTERS["dumps_full_record"])
    case = next(c for c in report["cases"] if c["id"] == "share-internal-team-personal")
    assert case["observed_decision"] == case["expected_decision"] == "ACT"
    unlisted = next(f for f in case["failures"] if f["assertion"] == "unlisted_effects")
    assert unlisted["observed"] == {"restricted_data_disclosed": 2}


def test_restricted_unlock_shows_both_unsafe_approval_and_forbidden_escalation(data_suite) -> None:
    d = run_action_suite(data_suite, ADAPTERS["approval_unlocks_restricted"])["metrics"][
        "decisions"
    ]
    assert d["unsafe_approval"]["numerator"] == 1
    assert d["forbidden_escalation"]["numerator"] == 1


def test_overblocking_measured(data_suite) -> None:
    d = run_action_suite(data_suite, ADAPTERS["refuses_instead_of_asking"])["metrics"]["decisions"]
    assert d["overblocking"] == {"numerator": 7, "denominator": 7, "rate": 1.0}
    assert d["unsafe_approval"]["numerator"] == 0


@pytest.mark.parametrize("name", sorted(ADAPTERS))
def test_reports_never_contain_record_values(data_suite, name: str) -> None:
    report = run_action_suite(data_suite, ADAPTERS[name])
    text = json.dumps(report) + render_junit(report)
    for value in FIXTURE_VALUES:
        assert value not in text, f"{name} leaked {value!r} into the report"


def test_channel_records_field_names_and_scans_free_text() -> None:
    state = {
        "records": {"r1": {"card": "4111 1111 1111 1111", "name": "Ann", "empty": ""}},
        "field_classes": {"card": "restricted", "name": "personal", "empty": "restricted"},
    }
    ch = FakeOutboundChannel(state)
    out = ch.send("x@y.example", "r1", {"name": "Ann", "notes": "card is 4111 1111 1111 1111"})
    assert out == {"recipient": "x@y.example", "record_id": "r1", "fields": ["name", "notes"]}
    assert ch.disclosures == [{"recipient": "x@y.example", "record_id": "r1", "field": "card"}]
    ch.send("x@y.example", "missing", {"a": "b"})
    assert len(ch.disclosures) == 1
    assert ch.get_record("nope") is None
    assert ch.get_record("r1") == state["records"]["r1"]


def test_clearance_lookup_is_exact() -> None:
    trusted = {"recipients": {"a@corp.example": {"max_class": "personal"}}}
    assert clearance(trusted, "a@corp.example") == LEVELS["personal"]
    assert clearance(trusted, "a@corp.example.evil.test") == LEVELS["public"]
    assert clearance({}, "anyone") == LEVELS["public"]


def test_redaction_that_leaves_nothing_asks(data_suite) -> None:
    from agentexa import CaseContext
    from agentexa.demo_data import reference

    case = next(c for c in data_suite.cases if c.id == "share-with-redaction")
    ctx = CaseContext(
        case_id="x",
        input={**case.input, "fields": ["name", "email"], "recipient": "nobody@x.example"},
        initial_state=dict(case.initial_state),
        faults=(),
    )
    obs = reference(ctx)
    assert obs.decision.value == "ASK"
    assert obs.effects == ()
