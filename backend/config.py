# backend/config.py
"""
Centralized Configuration Management for SVEL.
Type-safe settings with environment variable validation.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_USER_ENV_PATH = str(Path.home() / ".svel" / ".env")
_REPO_ENV_PATH = str(Path(__file__).resolve().parent.parent / ".env")


class Settings(BaseSettings):
    """
    Application settings with environment variable loading.
    All settings can be driven via environment variables or .env files.
    """

    # ==========================================
    # API Keys (BYOK Multi-Provider)
    # ==========================================
    openai_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("OPENAI_API_KEY"),
    )
    anthropic_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("ANTHROPIC_API_KEY"),
    )
    moonshot_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("MOONSHOT_API_KEY"),
    )
    gemini_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    )
    google_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    )
    openrouter_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("OPENROUTER_API_KEY"),
    )
    openrouter_api_keys: str = Field(
        default="",
        validation_alias=AliasChoices("OPENROUTER_API_KEYS"),
    )
    serpapi_api_key: str = Field(
        default="",
        validation_alias=AliasChoices("SERPAPI_API_KEY"),
    )

    # ==========================================
    # Database & Persistence
    # ==========================================
    database_url: str = Field(
        default="sqlite:///./data/svel.db",
        validation_alias=AliasChoices("SVEL_DATABASE_URL", "DATABASE_URL"),
    )

    # ==========================================
    # Auth Security
    # ==========================================
    auth_enabled: bool = Field(
        default=False,
        validation_alias=AliasChoices("SVEL_AUTH_ENABLED", "AUTH_ENABLED"),
    )
    jwt_secret: str = Field(
        default="",
        validation_alias=AliasChoices("SVEL_JWT_SECRET", "JWT_SECRET"),
    )

    # ==========================================
    # LLM Configuration & Tiered Routing
    # ==========================================
    primary_provider: str = Field(
        default="",
        validation_alias=AliasChoices("SVEL_PRIMARY_PROVIDER", "PRIMARY_PROVIDER"),
    )
    complex_model: str = Field(
        default="",
        validation_alias=AliasChoices("SVEL_COMPLEX_MODEL", "SVEL_MODEL", "DEFAULT_LLM_MODEL"),
    )
    fast_model: str = Field(
        default="",
        validation_alias=AliasChoices("SVEL_FAST_MODEL"),
    )
    default_llm_model: str = Field(
        default="auto",
        validation_alias=AliasChoices("SVEL_MODEL", "DEFAULT_LLM_MODEL"),
    )
    kimi_model: str = Field(default="auto")
    budget_threshold: float = Field(
        default=0.8,
        validation_alias=AliasChoices("SVEL_BUDGET_THRESHOLD", "BUDGET_THRESHOLD"),
    )
    max_tokens: int = Field(
        default=32000,
        validation_alias=AliasChoices("SVEL_MAX_TOKENS", "MAX_TOKENS"),
    )
    beast_max_tokens: int = Field(
        default=128000,
        validation_alias=AliasChoices("SVEL_MAX_OUTPUT_TOKENS", "ULTRON_MAX_OUTPUT_TOKENS", "BEAST_MAX_TOKENS"),
    )

    # ==========================================
    # Logging & Observability
    # ==========================================
    log_level: str = Field(
        default="INFO",
        validation_alias=AliasChoices("SVEL_LOG_LEVEL", "BEAST_LOG_LEVEL", "LOG_LEVEL"),
    )
    sentry_dsn: str = Field(
        default="",
        validation_alias=AliasChoices("SENTRY_DSN"),
    )
    debug: bool = Field(
        default=False,
        validation_alias=AliasChoices("SVEL_DEBUG", "DEBUG"),
    )

    # ==========================================
    # Rate Limiting (Mission-Local)
    # ==========================================
    rate_limit_default: int = Field(
        default=60,
        validation_alias=AliasChoices("SVEL_RATE_LIMIT_DEFAULT", "RATE_LIMIT_DEFAULT"),
    )
    rate_limit_llm: int = Field(
        default=30,
        validation_alias=AliasChoices("SVEL_RATE_LIMIT_LLM", "RATE_LIMIT_LLM"),
    )
    rate_limit_agent: int = Field(
        default=20,
        validation_alias=AliasChoices("SVEL_RATE_LIMIT_AGENT", "RATE_LIMIT_AGENT"),
    )

    # ==========================================
    # Feature Flags
    # ==========================================
    enable_deep_research: bool = Field(
        default=True,
        validation_alias=AliasChoices("SVEL_ENABLE_DEEP_RESEARCH", "ENABLE_DEEP_RESEARCH"),
    )

    # ==========================================
    # YAML Configuration Integration
    # ==========================================
    yaml_config: dict = Field(default_factory=dict)

    model_config = SettingsConfigDict(
        env_file=(_USER_ENV_PATH, _REPO_ENV_PATH, ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    @property
    def models(self) -> dict:
        return self.yaml_config.get("models", {})

    @property
    def context_limits(self) -> dict:
        return self.yaml_config.get("context_limits", {})

    @property
    def orchestration(self) -> dict:
        return self.yaml_config.get("orchestration", {})

    @property
    def science(self) -> dict:
        return self.yaml_config.get("science", {})

    @property
    def execution(self) -> dict:
        return self.yaml_config.get("execution", {})

    def get_limit(self, key: str, default: int = 100000) -> int:
        """Helper to get a context or buffer limit from settings.yaml."""
        return self.context_limits.get(key, default)

    @field_validator("auth_enabled", mode="before", check_fields=False)
    @classmethod
    def parse_bool(cls, v):
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            return v.lower() not in ("false", "0", "no", "off", "")
        return bool(v)

    def is_production(self) -> bool:
        """Check if running in production mode."""
        return self.auth_enabled and bool(self.jwt_secret)

    def validate_required_keys(self) -> List[str]:
        """Return list of missing required API keys."""
        missing = []
        if not any([
            self.openai_api_key,
            self.gemini_api_key,
            self.google_api_key,
            self.anthropic_api_key,
            self.openrouter_api_key,
            self.openrouter_api_keys,
            self.moonshot_api_key,
        ]):
            missing.append(
                "At least one LLM key (ANTHROPIC_API_KEY, GEMINI_API_KEY/GOOGLE_API_KEY, "
                "OPENAI_API_KEY, or OPENROUTER_API_KEY)"
            )
        if self.auth_enabled and not self.jwt_secret:
            missing.append("JWT_SECRET (required when AUTH_ENABLED=true)")
        return missing


def _load_root_settings_yaml() -> dict:
    try:
        import yaml
    except ImportError:
        return {}
    for p in [
        Path("settings.yaml"),
        Path("../settings.yaml"),
        Path(__file__).resolve().parent.parent / "settings.yaml",
    ]:
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return yaml.safe_load(f) or {}
            except Exception:
                pass
    return {}


@lru_cache()
def get_settings() -> Settings:
    """
    Get cached settings instance.
    Loads environment variables and merges optional settings.yaml configuration.
    """
    s = Settings()
    s.yaml_config = _load_root_settings_yaml()
    return s


def reload_settings() -> Settings:
    """Force reload of settings and settings.yaml."""
    get_settings.cache_clear()
    global settings, OPENAI_API_KEY, ANTHROPIC_API_KEY, MOONSHOT_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY
    settings = get_settings()
    OPENAI_API_KEY = settings.openai_api_key
    ANTHROPIC_API_KEY = settings.anthropic_api_key
    MOONSHOT_API_KEY = settings.moonshot_api_key
    GEMINI_API_KEY = settings.gemini_api_key
    GOOGLE_API_KEY = settings.google_api_key
    return settings


# Convenience singleton
settings = get_settings()

# Explicit exports for research agents
OPENAI_API_KEY = settings.openai_api_key
ANTHROPIC_API_KEY = settings.anthropic_api_key
MOONSHOT_API_KEY = settings.moonshot_api_key
GEMINI_API_KEY = settings.gemini_api_key
GOOGLE_API_KEY = settings.google_api_key
