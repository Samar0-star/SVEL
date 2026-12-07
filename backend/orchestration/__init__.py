"""
SVEL Orchestration Layer
========================
Core campaign and hypothesis lifecycle orchestration (`DeepResearchOrchestrator`).
"""

from .deep_research_orchestrator import DeepResearchOrchestrator, ResearchMode

__all__ = ["DeepResearchOrchestrator", "ResearchMode"]
