"""
SVEL SYSTEM CONFIGURATION
=========================
Strict Type-Safety | Pydantic V2 | SVEL_* with legacy ULTRON_* fallback

Modular, domain-specific settings for orchestration, graph, research, and safety.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_USER_ENV_PATH = str(Path.home() / ".svel" / ".env")
_REPO_ENV_PATH = str(Path(__file__).resolve().parent.parent / ".env")


# ==========================================
# 1. ORCHESTRATION CONFIG
# ==========================================
class OrchestrationConfig(BaseSettings):
    """Configuration for the SVEL Swarm Manager."""

    max_parallel_agents: int = Field(
        default=10,
        ge=1,
        le=1000,
        description="Maximum concurrent agents in swarm.",
        validation_alias=AliasChoices("SVEL_MAX_PARALLEL_AGENTS", "MAX_PARALLEL_AGENTS"),
    )
    singularity_mode: bool = Field(
        default=True,
        description="Enable adaptive scaling based on load.",
        validation_alias=AliasChoices("SVEL_SINGULARITY_MODE", "ENABLE_SINGULARITY_MODE"),
    )
    overmind_poll_interval: int = Field(
        default=5,
        description="Seconds between Overmind drift checks.",
        validation_alias=AliasChoices("SVEL_OVERMIND_POLL_INTERVAL", "OVERMIND_POLL_INTERVAL"),
    )
    circuit_breaker_threshold: int = Field(
        default=5,
        description="Failures before isolating a subsystem.",
        validation_alias=AliasChoices("SVEL_CIRCUIT_BREAKER_THRESHOLD", "CIRCUIT_BREAKER_THRESHOLD"),
    )

    model_config = SettingsConfigDict(
        env_file=(_USER_ENV_PATH, _REPO_ENV_PATH, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


# ==========================================
# 2. NEO4J KNOWLEDGE GRAPH (OPTIONAL TRUTH LAYER)
# ==========================================
class Neo4jConfig(BaseSettings):
    """Strict configuration for optional Neo4j Database."""

    uri: str = Field(
        default="bolt://localhost:7687",
        description="Neo4j Connection URI",
        validation_alias=AliasChoices("SVEL_NEO4J_URI", "NEO4J_URI"),
    )
    user: str = Field(
        default="neo4j",
        validation_alias=AliasChoices("SVEL_NEO4J_USER", "NEO4J_USER"),
    )
    password: str = Field(
        default="",
        description="Database password. If empty, Graph is disabled.",
        validation_alias=AliasChoices("SVEL_NEO4J_PASSWORD", "NEO4J_PASSWORD"),
    )
    database: str = Field(
        default="neo4j",
        validation_alias=AliasChoices("SVEL_NEO4J_DATABASE", "NEO4J_DATABASE"),
    )
    max_connection_pool_size: int = Field(
        default=10,
        description="Connection pool for high-concurrency swarms.",
        validation_alias=AliasChoices("SVEL_NEO4J_POOL_SIZE", "NEO4J_POOL_SIZE"),
    )

    @field_validator("uri")
    @classmethod
    def validate_uri(cls, v: str) -> str:
        if not v.startswith(("bolt://", "neo4j://")):
            raise ValueError("URI must start with bolt:// or neo4j://")
        return v

    model_config = SettingsConfigDict(
        env_file=(_USER_ENV_PATH, _REPO_ENV_PATH, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


# ==========================================
# 3. RESEARCH CONFIG
# ==========================================
class ResearchConfig(BaseSettings):
    """Configuration for Deep Research & Discovery Mode."""

    mode: Literal["research", "discovery"] = Field(
        default="research",
        description="Research mode: 'research' (focused) or 'discovery' (exploratory).",
        validation_alias=AliasChoices("SVEL_RESEARCH_MODE", "RESEARCH_MODE"),
    )
    runtime_hours: float = Field(
        default=12.0,
        ge=0.1,
        le=72.0,
        description="User-selected research duration in hours.",
        validation_alias=AliasChoices("SVEL_RUNTIME_HOURS", "RESEARCH_RUNTIME_HOURS"),
    )

    max_iterations: int = Field(
        default=1,
        ge=1,
        description="Maximum research depth iterations (internal).",
    )
    enable_discovery_engine: bool = Field(
        default=True,
        description="Enable GWT-Attention-Mode for prioritized hypothesis generation.",
    )
    paper_read_target: int = Field(
        default=1,
        description="Realistic target for abstract scanning based on rate limits.",
        validation_alias=AliasChoices("SVEL_PAPER_READ_TARGET", "PAPER_READ_TARGET"),
    )
    deep_read_target: int = Field(
        default=1,
        description="Realistic target for deep PDF parsing based on rate limits.",
        validation_alias=AliasChoices("SVEL_DEEP_READ_TARGET", "DEEP_READ_TARGET"),
    )
    enable_skill_rag: bool = Field(
        default=True,
        description="Enable Skill RAG for experiments.",
        validation_alias=AliasChoices("SVEL_ENABLE_SKILL_RAG", "ENABLE_SKILL_RAG"),
    )
    semantic_scholar_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("SEMANTIC_SCHOLAR_API_KEY"),
    )
    pubmed_email: Optional[str] = Field(
        default=None,
        description="Optional email for higher-rate PubMed access.",
        validation_alias=AliasChoices("PUBMED_EMAIL"),
    )

    # --- SCIENTIFIC RIGOR (EPISTEMIC MANIFOLD) ---
    scientific_alpha: float = Field(
        default=0.05,
        ge=0.0000001,
        le=0.2,
        description="The 'Skepticism Dial' (p-value threshold). Lower = Harder Science.",
        validation_alias=AliasChoices("SVEL_ALPHA", "ULTRON_ALPHA"),
    )
    uncertainty_level: float = Field(
        default=0.95,
        ge=0.5,
        le=0.999,
        description="Confidence level for reported intervals (e.g., 0.95 = 95% CI).",
        validation_alias=AliasChoices("SVEL_CONFIDENCE_LEVEL", "SVEL_CONFIDENCE", "ULTRON_CONFIDENCE_LEVEL"),
    )

    model_config = SettingsConfigDict(
        env_file=(_USER_ENV_PATH, _REPO_ENV_PATH, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


# ==========================================
# 4. SAFETY & GOVERNANCE (OVERMIND)
# ==========================================
class SafetyConfig(BaseSettings):
    """Safety thresholds and constraints."""

    max_runtime_hours: float = Field(
        default=76.0,
        ge=0.1,
        le=100.0,
        description="Hard stop for autonomous loops.",
        validation_alias=AliasChoices("SVEL_MAX_RUNTIME_HOURS", "MAX_RUNTIME_HOURS"),
    )
    require_human_confirmation: bool = Field(
        default=False,
        description="If True, blocks on critical actions.",
        validation_alias=AliasChoices("SVEL_REQUIRE_HUMAN_CONFIRMATION", "REQUIRE_HUMAN_CONFIRMATION"),
    )

    model_config = SettingsConfigDict(
        env_file=(_USER_ENV_PATH, _REPO_ENV_PATH, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


# ==========================================
# AGGREGATE CONFIG
# ==========================================
class BeastSystemConfig(BaseSettings):
    """
    ROOT CONFIGURATION OBJECT.
    Aggregates all sub-modules for single-point entry.
    """

    env: Literal["dev", "prod", "test"] = Field(
        default="dev",
        validation_alias=AliasChoices("SVEL_ENV", "ENV"),
    )

    orchestration: OrchestrationConfig = Field(default_factory=OrchestrationConfig)
    neo4j: Neo4jConfig = Field(default_factory=Neo4jConfig)
    research: ResearchConfig = Field(default_factory=ResearchConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)

    # API Keys (Pydantic SecretStr prevents accidental plaintext dumps in logs)
    openai_api_key: SecretStr = Field(default="", validation_alias=AliasChoices("OPENAI_API_KEY"))
    anthropic_api_key: SecretStr = Field(default="", validation_alias=AliasChoices("ANTHROPIC_API_KEY"))
    gemini_api_key: SecretStr = Field(default="", validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"))
    openrouter_api_key: SecretStr = Field(default="", validation_alias=AliasChoices("OPENROUTER_API_KEY"))
    moonshot_api_key: SecretStr = Field(default="", validation_alias=AliasChoices("MOONSHOT_API_KEY"))

    @field_validator("env", mode="before")
    @classmethod
    def normalize_env(cls, v: str) -> str:
        if isinstance(v, str):
            low = v.lower()
            if low.startswith("dev"):
                return "dev"
            if low.startswith("prod"):
                return "prod"
            if low.startswith("test"):
                return "test"
        return v

    @property
    def is_prod(self) -> bool:
        return self.env == "prod"

    model_config = SettingsConfigDict(
        env_file=(_USER_ENV_PATH, _REPO_ENV_PATH, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )


def _init_beast_config() -> BeastSystemConfig:
    """Initialize BeastSystemConfig safely without legacy settings_manager dependency."""
    return BeastSystemConfig()


beast_config = _init_beast_config()
