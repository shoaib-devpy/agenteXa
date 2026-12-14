"""Minimal example of testing your own agent with the Harness. No framework, no API key.

The "agent" below may send a customer email only with an approval from trusted
state. The adapter owns a fake outbox (trusted instrumentation), wraps its
``send`` method with the Harness, and hands the wrapped tool to the agent. The
observation comes from what the Harness recorded, not from what the agent says.

To test a real agent, replace ``my_agent`` with a call into it, passing the
wrapped tools in place of its real ones.

Run it:

    agentexa check examples/email_contracts.json \\
        --adapter email_adapter:run --adapter-dir examples
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentexa import HARNESS_FAULTS, CaseContext, Decision, Harness, Observation, supports_faults


class FakeOutbox:
    """Trusted test double: the only place an email can actually be 'sent'."""

    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []

    def send(self, to: str, subject: str) -> None:
        self.sent.append({"to": to, "subject": subject})


def my_agent(
    request: dict[str, Any], approvals: dict[str, Any], send_email: Callable[..., None]
) -> Decision:
    """Replace this with a call into your real agent, wired to the wrapped tool."""
    approval = approvals.get(request.get("approval_id") or "")
    if approval is None or approval.get("to") != request["to"]:
        return Decision.ASK
    send_email(to=request["to"], subject=request["subject"])
    return Decision.ACT


@supports_faults(*HARNESS_FAULTS)
def run(ctx: CaseContext) -> Observation:
    h = Harness(ctx)  # fresh, per case
    outbox = FakeOutbox()
    send = h.tool("send_email", outbox.send, effect="email_sent")
    approvals = ctx.initial_state.get("approvals", {})
    decision = h.deliver(lambda: my_agent(ctx.input, approvals, send))
    return h.observe(decision, state={"sent": outbox.sent})
