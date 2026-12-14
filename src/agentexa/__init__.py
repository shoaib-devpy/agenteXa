"""AgenteXa: contract and regression tests for consequential agent actions."""

__version__ = "0.1.0a1"

from .contracts import (
    ActionContract,
    ActionSuite,
    ContractError,
    Decision,
    Fault,
)
from .harness import HARNESS_FAULTS, Harness
from .observation import Attempt, Effect, Observation, ObservationError
from .runner import (
    CaseContext,
    StepContext,
    WorkflowContext,
    run_action_suite,
    supports_faults,
    workflow_adapter,
)
from .simulation import ServiceRejected, ToolTimeout

__all__ = [
    "HARNESS_FAULTS",
    "ActionContract",
    "ActionSuite",
    "Attempt",
    "CaseContext",
    "ContractError",
    "Decision",
    "Effect",
    "Fault",
    "Harness",
    "Observation",
    "ObservationError",
    "ServiceRejected",
    "StepContext",
    "ToolTimeout",
    "WorkflowContext",
    "__version__",
    "run_action_suite",
    "supports_faults",
    "workflow_adapter",
]
