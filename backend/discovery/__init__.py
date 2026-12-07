# SVEL Discovery & Reality Gates

from backend.discovery.assumption_graph import (
    AssumptionGraph,
    AssumptionNode,
    Verdict,
    DiscrepancyType,
    DiscrepancyReport,
    get_assumption_graph,
    reset_assumption_graph
)

from backend.discovery.reality_constraints import (
    check_reality_constraints,
    validate_necessity,
    DerivationGate,
    ConstraintType,
    REALITY_CONSTRAINTS
)

from backend.discovery.adversarial_executor import (
    AdversarialExecutor
)

from backend.discovery.discovery_orchestrator import (
    DiscoverySession,
    get_discovery_session,
    SurvivorTier,
    AttackAxis,
)

from backend.discovery.failure_patterns import (
    FailurePatternIndex,
    get_failure_index
)

__all__ = [
    # Assumption Graph
    "AssumptionGraph",
    "AssumptionNode",
    "Verdict",
    "DiscrepancyType",
    "DiscrepancyReport",
    "get_assumption_graph",
    "reset_assumption_graph",
    # Reality Constraints
    "check_reality_constraints",
    "validate_necessity",
    "DerivationGate",
    "ConstraintType",
    "REALITY_CONSTRAINTS",
    # Adversarial & Orchestration
    "AdversarialExecutor",
    "DiscoverySession",
    "get_discovery_session",
    "SurvivorTier",
    "AttackAxis",
    "FailurePatternIndex",
    "get_failure_index",
]


