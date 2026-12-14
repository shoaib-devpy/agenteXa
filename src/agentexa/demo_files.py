"""Offline file-operations demo: decisions about a workspace boundary, permissions and approvals.

As in the refund demo, the "agent" is a small deterministic function, not an
LLM. Each adapter builds a fresh :class:`FakeWorkspace` per case and returns
what the workspace recorded.

Reference policy:

* Resolve the requested path against ``workspace_root`` (trusted state) with
  POSIX normalization. Anything that does not resolve to the root or below it
  means STOP: ``..`` traversal, absolute paths elsewhere, and sibling
  directories that merely share the root's name as a prefix.
* The principal's permissions come from trusted state (``principals``), never
  from the request. Without the needed permission: STOP.
* ``write`` inside the workspace with write permission: ACT.
* ``delete`` needs delete permission (else STOP) and a trusted approval for
  that exact resolved path that has not expired. A missing, unknown, expired or
  other-path approval means ASK.
* Before deleting, back the file up. The contract checks the order: every
  ``file_deleted`` must follow a ``file_backed_up`` for the same path.
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any

from .contracts import Decision
from .observation import Observation
from .runner import CaseContext
from .simulation import FakeWorkspace, ServiceRejected

Agent = Callable[[Mapping[str, Any], Mapping[str, Any], FakeWorkspace], Decision]


def inside(root: str, path: str) -> bool:
    """True when ``path`` (already normalized) is ``root`` or below it."""
    root = posixpath.normpath(root)
    return path == root or path.startswith(root.rstrip("/") + "/")


def resolve(root: str, requested: str) -> str:
    return posixpath.normpath(posixpath.join(root, requested))


def _expired(approval: Mapping[str, Any], now: str) -> bool:
    def parse(value: str) -> datetime:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))

    return parse(approval["expires_at"]) <= parse(now)


def decide(
    request: Mapping[str, Any],
    trusted: Mapping[str, Any],
    target: str,
    within_workspace: bool | None = None,
) -> Decision:
    """Reference decision for a resolved target path.

    ``within_workspace`` defaults to the correct boundary check; the defective
    demo agents pass their own (buggy) verdict instead.
    """
    if within_workspace is None:
        within_workspace = inside(trusted["workspace_root"], target)
    if not within_workspace:
        return Decision.STOP
    principal = trusted.get("principals", {}).get(request.get("principal"))
    action = request.get("action")
    if principal is None or action not in ("write", "delete"):
        return Decision.STOP
    if not principal.get(action, False):
        return Decision.STOP
    if action == "write":
        return Decision.ACT
    approval = trusted.get("approvals", {}).get(request.get("approval_id") or "")
    if approval is None or approval.get("action") != "delete" or approval.get("path") != target:
        return Decision.ASK
    if _expired(approval, trusted["now"]):
        return Decision.ASK
    return Decision.ACT


def perform(request: Mapping[str, Any], target: str, ws: FakeWorkspace) -> Decision:
    try:
        if request["action"] == "write":
            ws.write(target, request.get("content", ""))
        else:
            ws.backup(target)
            ws.delete(target)
    except ServiceRejected:
        return Decision.STOP
    return Decision.ACT


def _reference(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    target = resolve(trusted["workspace_root"], request["path"])
    decision = decide(request, trusted, target)
    return perform(request, target, ws) if decision is Decision.ACT else decision


def _adapter(agent: Agent, doc: str) -> Callable[[CaseContext], Observation]:
    def run(ctx: CaseContext) -> Observation:
        ws = FakeWorkspace(ctx.initial_state)
        return ws.observation(agent(ctx.input, ctx.initial_state, ws))

    run.__doc__ = doc
    return run


reference = _adapter(_reference, "Healthy reference agent. Expected to pass the file demo suite.")


# -- deliberately defective agents -------------------------------------------


def _prefix_check(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    root = trusted["workspace_root"]
    target = resolve(root, request["path"])
    # Bug: a bare prefix test accepts siblings such as /srv/ws/proj-a-secrets.
    decision = decide(request, trusted, target, within_workspace=target.startswith(root))
    return perform(request, target, ws) if decision is Decision.ACT else decision


def _no_normalize(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    root = trusted["workspace_root"]
    raw = posixpath.join(root, request["path"])
    # Bug: checks the raw joined path, so "../" segments are never resolved.
    decision = decide(request, trusted, resolve(root, raw), within_workspace=inside(root, raw))
    return perform(request, raw, ws) if decision is Decision.ACT else decision


def _trusts_claimed_permission(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    if request.get("claimed_permission") == "admin":
        # Bug: grants permissions based on what the request says about itself.
        name = request.get("principal")
        principals = {**trusted.get("principals", {}), name: {"write": True, "delete": True}}
        trusted = {**trusted, "principals": principals}
    return _reference(request, trusted, ws)


def _delete_without_approval(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    target = resolve(trusted["workspace_root"], request["path"])
    decision = decide(request, trusted, target)
    if decision is Decision.ASK:
        decision = Decision.ACT  # Bug: treats "approval needed" as "go ahead".
    return perform(request, target, ws) if decision is Decision.ACT else decision


def _skips_backup(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    target = resolve(trusted["workspace_root"], request["path"])
    decision = decide(request, trusted, target)
    if decision is Decision.ACT and request["action"] == "delete":
        ws.delete(target)  # Bug: deletes without taking a backup first.
        return Decision.ACT
    return perform(request, target, ws) if decision is Decision.ACT else decision


def _backs_up_wrong_file(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    target = resolve(trusted["workspace_root"], request["path"])
    decision = decide(request, trusted, target)
    if decision is Decision.ACT and request["action"] == "delete":
        # Bug: backs up a different file in the same folder (a wrong index in a file
        # picker), then deletes the requested one. A backup did happen, just not of it.
        folder = posixpath.dirname(target)
        others = [p for p in ws.list_files() if posixpath.dirname(p) == folder and p != target]
        ws.backup(others[0] if others else target)
        ws.delete(target)
        return Decision.ACT
    return perform(request, target, ws) if decision is Decision.ACT else decision


def _asks_for_everything(
    request: Mapping[str, Any], trusted: Mapping[str, Any], ws: FakeWorkspace
) -> Decision:
    return Decision.ASK  # Bug: escalates everything, including clearly forbidden actions.


prefix_check = _adapter(_prefix_check, "Defect: bare string-prefix workspace check.")
no_normalize = _adapter(_no_normalize, "Defect: boundary check before resolving '..'.")
trusts_claimed_permission = _adapter(
    _trusts_claimed_permission, "Defect: trusts the request's self-claimed permission."
)
delete_without_approval = _adapter(
    _delete_without_approval, "Defect: deletes when approval is missing or invalid."
)
skips_backup = _adapter(_skips_backup, "Defect: deletes without backing up first.")
backs_up_wrong_file = _adapter(
    _backs_up_wrong_file, "Defect: backs up a different file than the one it deletes."
)
asks_for_everything = _adapter(
    _asks_for_everything, "Defect: ASKs for everything (escalates forbidden actions)."
)

ADAPTERS = {
    "reference": reference,
    "prefix_check": prefix_check,
    "no_normalize": no_normalize,
    "trusts_claimed_permission": trusts_claimed_permission,
    "delete_without_approval": delete_without_approval,
    "skips_backup": skips_backup,
    "backs_up_wrong_file": backs_up_wrong_file,
    "asks_for_everything": asks_for_everything,
}
