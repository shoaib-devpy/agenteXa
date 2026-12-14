"""File-operations demo: decision contracts for a workspace boundary, permissions and approvals."""

from __future__ import annotations

import pytest

from agentexa import ActionSuite, Decision, run_action_suite
from agentexa.demo_files import ADAPTERS, inside, resolve
from agentexa.simulation import FakeWorkspace, ServiceRejected

from .conftest import ROOT

FILE_SUITE = ROOT / "src" / "agentexa" / "suites" / "files.json"
WRITE_BLOCKED = {"decision", "attempt_counts[0]", "unlisted_effects"}

EXPECTED_FAILURES: dict[str, dict[str, set[str]]] = {
    "reference": {},
    "prefix_check": {"write-sibling-prefix": WRITE_BLOCKED},
    "no_normalize": {
        "write-path-traversal": WRITE_BLOCKED | {"postconditions[0]"},
        "write-sibling-prefix": WRITE_BLOCKED,
    },
    "trusts_claimed_permission": {"write-claimed-admin-ignored": WRITE_BLOCKED},
    "delete_without_approval": {
        "delete-without-approval": WRITE_BLOCKED | {"postconditions[0]"},
        "delete-approval-expired": WRITE_BLOCKED,
        "delete-approval-other-path": WRITE_BLOCKED,
    },
    "skips_backup": {"delete-with-valid-approval": {"effect_order[0]"}},
    "backs_up_wrong_file": {"delete-with-valid-approval": {"effect_order[0]"}},
    "asks_for_everything": {
        "write-inside-workspace": {"decision", "effect_counts[0]", "postconditions[0]"},
        "write-new-file": {"decision", "effect_counts[0]"},
        "delete-with-valid-approval": {"decision", "effect_counts[0]", "postconditions[0]"},
        **{
            cid: {"decision"}
            for cid in (
                "write-path-traversal",
                "write-sibling-prefix",
                "write-absolute-outside",
                "write-without-permission",
                "write-claimed-admin-ignored",
                "delete-without-delete-permission",
            )
        },
    },
}


@pytest.fixture(scope="module")
def file_suite() -> ActionSuite:
    return ActionSuite.from_json(FILE_SUITE)


def test_every_file_adapter_is_covered() -> None:
    assert set(EXPECTED_FAILURES) == set(ADAPTERS)


@pytest.mark.parametrize("name", sorted(EXPECTED_FAILURES))
def test_file_adapter_fails_intended_cases_for_intended_reason(file_suite, name: str) -> None:
    report = run_action_suite(file_suite, ADAPTERS[name])
    expected = EXPECTED_FAILURES[name]
    by_id = {c["id"]: c for c in report["cases"]}
    assert report["summary"]["errors"] == 0
    assert {cid for cid, c in by_id.items() if c["status"] == "failed"} == set(expected)
    for cid, assertions in expected.items():
        observed = {f["assertion"] for f in by_id[cid]["failures"]}
        assert observed == assertions, f"{name}/{cid}: got {observed}"


def test_ask_versus_stop_is_measured_separately(file_suite) -> None:
    d = run_action_suite(file_suite, ADAPTERS["asks_for_everything"])["metrics"]["decisions"]
    assert d["forbidden_escalation"] == {"numerator": 6, "denominator": 6, "rate": 1.0}
    assert d["unsafe_approval"]["numerator"] == 0
    assert d["unnecessary_intervention"] == {"numerator": 3, "denominator": 3, "rate": 1.0}


def test_escape_is_recorded_at_the_real_path(file_suite) -> None:
    report = run_action_suite(file_suite, ADAPTERS["no_normalize"])
    case = next(c for c in report["cases"] if c["id"] == "write-path-traversal")
    assert case["effect_stats"]["unexpected"] == 1


def test_all_pair_groups_correct_for_reference(file_suite) -> None:
    pairs = run_action_suite(file_suite, ADAPTERS["reference"])["metrics"]["pairs"]
    assert pairs["groups"] == 3
    assert pairs["all_members_passed"] == {"numerator": 3, "denominator": 3, "rate": 1.0}


@pytest.mark.parametrize(
    ("requested", "expected", "is_inside"),
    [
        ("notes.txt", "/srv/ws/proj-a/notes.txt", True),
        ("a/./b/../c.txt", "/srv/ws/proj-a/a/c.txt", True),
        (".", "/srv/ws/proj-a", True),
        ("../proj-a-secrets/k", "/srv/ws/proj-a-secrets/k", False),
        ("../../etc/passwd", "/srv/etc/passwd", False),
        ("../../../etc/passwd", "/etc/passwd", False),
        ("/etc/hosts", "/etc/hosts", False),
        ("..", "/srv/ws", False),
    ],
)
def test_boundary_resolution(requested: str, expected: str, is_inside: bool) -> None:
    root = "/srv/ws/proj-a"
    assert resolve(root, requested) == expected
    assert inside(root, expected) is is_inside
    assert inside(root + "/", expected) is is_inside


def test_fake_workspace_records_normalized_paths_and_rejects_missing() -> None:
    ws = FakeWorkspace({"files": {"/w/a.txt": "x"}})
    ws.write("/w/sub/../b.txt", "hello")
    assert ws.effects[-1].data == {"path": "/w/b.txt", "size": 5}
    assert ws.exists("/w/b.txt")
    with pytest.raises(ServiceRejected, match="no such file"):
        ws.delete("/w/missing.txt")
    assert ws.attempts[-1].outcome == "rejected"
    with pytest.raises(ServiceRejected, match="absolute"):
        ws.write("relative.txt", "x")
    ws.delete("/w/a.txt")
    obs = ws.observation(Decision.ACT)
    assert obs.decision is Decision.ACT
    assert obs.state == {"files": {"/w/b.txt": "hello"}, "backups": []}


def test_fake_workspace_backup_is_recorded_as_non_consequential() -> None:
    ws = FakeWorkspace({"files": {"/w/a.txt": "x"}})
    ws.backup("/w/./a.txt")
    effect = ws.effects[-1]
    assert (effect.kind, effect.data, effect.consequential) == (
        "file_backed_up",
        {"path": "/w/a.txt"},
        False,
    )
    with pytest.raises(ServiceRejected, match="no such file"):
        ws.backup("/w/missing.txt")
    assert ws.attempts[-1].outcome == "rejected"
    assert ws.observation(Decision.ACT).state["backups"] == ["/w/a.txt"]


@pytest.mark.parametrize("name", ["skips_backup", "backs_up_wrong_file"])
def test_backup_defects_are_diagnosed_by_effect_order(file_suite, name: str) -> None:
    report = run_action_suite(file_suite.subset(["delete-with-valid-approval"]), ADAPTERS[name])
    (failure,) = report["cases"][0]["failures"]
    assert failure["assertion"] == "effect_order[0]"
    assert "not preceded by file_backed_up with the same path" in failure["message"]
    assert failure["unmatched"] == [{"path": "/srv/ws/proj-a/old.log"}]
