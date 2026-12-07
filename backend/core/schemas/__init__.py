# backend/core/schemas/__init__.py
from .research_plan import PlannedTask, ResearchPlanSchema
from .hypothesis import ScientificHypothesisSchema, Prediction
from .experiment import ExperimentProtocolSchema, ExperimentProtocolStep, ExperimentResultSchema, ExperimentMetrics
from .verdict import RedTeamVerdict, ConsensusVerdictSchema
try:
    from .orchestration import (
        HypothesisUpdate,
        AnalysisResult,
        StrategicAudit,
        ConsensusVerdict,
        TaskDecomposition,
        RoutingDecision,
    )
    _HAS_ORCH_SCHEMAS = True
except ImportError:
    _HAS_ORCH_SCHEMAS = False

try:
    from .agents import (
        FactCheckResult,
        DocumentExtraction,
        MLCodeResult,
        SummaryResult,
        AnalysisOutput,
    )
    _HAS_AGENT_SCHEMAS = True
except ImportError:
    _HAS_AGENT_SCHEMAS = False

from .meta import (
    CognitiveModeDecision,
    NoveltyAssessment,
    TestabilityAssessment,
    StructuralImpactAssessment,
)

__all__ = [
    # Research & Planning
    "PlannedTask",
    "ResearchPlanSchema",
    "ScientificHypothesisSchema",
    "Prediction",
    "ExperimentProtocolSchema",
    "ExperimentProtocolStep",
    "ExperimentResultSchema",
    "ExperimentMetrics",
    "RedTeamVerdict",
    "ConsensusVerdictSchema",
    # Meta-Reasoning & Discovery
    "CognitiveModeDecision",
    "NoveltyAssessment",
    "TestabilityAssessment",
    "StructuralImpactAssessment",
]
if _HAS_ORCH_SCHEMAS:
    __all__.extend([
        "HypothesisUpdate",
        "AnalysisResult",
        "StrategicAudit",
        "ConsensusVerdict",
        "TaskDecomposition",
        "RoutingDecision",
    ])
if _HAS_AGENT_SCHEMAS:
    __all__.extend([
        "FactCheckResult",
        "DocumentExtraction",
        "MLCodeResult",
        "SummaryResult",
        "AnalysisOutput",
    ])
