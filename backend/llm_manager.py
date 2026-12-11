from __future__ import annotations
"""
SVEL / ULTRON Multi-Provider LLM Manager (BYOK + Tiered Routing)
Supports Anthropic, Google (Gemini), OpenAI, and OpenRouter.
Late-2026 Frontier Models with Single-API-Key Complex vs Normal Task Routing.
"""

import asyncio
import hashlib
import importlib.util
import json
import logging
import os
import re
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

logger = logging.getLogger("svel.llm_manager")


class GlobalQuotaExceededError(Exception):
    pass


class RedactingFilter(logging.Filter):
    def filter(self, record):
        if not isinstance(record.msg, str):
            return True
        for key in ["key", "api_key", "token", "password", "secret"]:
            if key in record.msg.lower():
                record.msg = "REDACTED sensitive data for F-50"
                break
        return True


logger.addFilter(RedactingFilter())


# Load .env files safely (never overriding explicit environment variables)
def _load_env_files() -> None:
    try:
        from dotenv import load_dotenv

        backend_dir = Path(__file__).resolve().parent
        root_dir = backend_dir.parent
        candidates = (
            Path.home() / ".svel" / ".env",
            root_dir / ".env",
            backend_dir / ".env",
        )
        seen = set()
        for env_path in candidates:
            try:
                resolved = env_path.resolve()
            except Exception:
                resolved = env_path
            if resolved in seen or not env_path.exists():
                continue
            seen.add(resolved)
            load_dotenv(dotenv_path=env_path, override=False)
    except Exception:
        pass


_load_env_files()

# --- Embedding Model (single source of truth for all SentenceTransformer usage) ---
# Override via SVEL_EMBEDDING_MODEL (or legacy ULTRON_EMBEDDING_MODEL) to swap models with zero code changes.
EMBEDDING_MODEL = os.getenv("SVEL_EMBEDDING_MODEL") or os.getenv("ULTRON_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
# Embedding output dimension — must match EMBEDDING_MODEL. Override via SVEL_EMBEDDING_DIM.
EMBEDDING_DIM = int(os.getenv("SVEL_EMBEDDING_DIM") or os.getenv("ULTRON_EMBEDDING_DIM", "384"))


# =============================================================================
# CAPACITY MANAGEMENT (Scheduler Integration)
# =============================================================================
def _acquire_capacity(provider: str, token_estimate: int, priority: int = 10, timeout: int = 600):
    try:
        from backend.core.scheduler import JobContext, get_scheduler
        import uuid

        scheduler = get_scheduler()
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        context = JobContext(job_id=job_id, priority=priority, max_wait=timeout, created_at=time.time())
        start_time = time.time()
        while True:
            status, _reason = scheduler.acquire_non_blocking(provider, token_estimate, context)
            if status.value == "granted":
                return True
            if time.time() - start_time > timeout:
                return False
            time.sleep(0.1)
    except Exception:
        return True


def _release_capacity(provider: str, tokens_used: int):
    try:
        from backend.core.scheduler import get_scheduler

        get_scheduler().release(provider, tokens_used)
    except Exception:
        pass


# =============================================================================
# PROVIDER REGISTRY, TIERS & LATE-2026 FRONTIER LINEUP
# =============================================================================
SUPPORTED_PROVIDERS: Tuple[str, ...] = ("nvidia", "anthropic", "gemini", "openai", "openrouter")

PROVIDER_LABELS: Dict[str, str] = {
    "nvidia": "NVIDIA NIM",
    "anthropic": "Anthropic",
    "gemini": "Google (Gemini)",
    "openai": "OpenAI",
    "openrouter": "OpenRouter",
}

PROVIDER_ENV_VARS: Dict[str, Tuple[str, ...]] = {
    "nvidia": ("NVIDIA_API_KEY", "NVIDIA_NIM_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_API_KEYS"),
}

PROVIDER_DEFAULT_MODELS: Dict[str, Dict[str, Any]] = {
    "nvidia": {
        "complex": "moonshotai/kimi-k3.1-pro",
        "normal": "moonshotai/kimi-k3.1-pro",
        "fast": "moonshotai/kimi-k3.1-pro",
        "thinking_effort": "low",
        "presets": {
            "complex": ["moonshotai/kimi-k3.1-pro", "minimaxai/minimax-m3.1-flash", "deepseek-ai/deepseek-v3.2"],
            "normal": ["moonshotai/kimi-k3.1-pro", "minimaxai/minimax-m3.1-flash"],
        },
        "fallbacks": [
            "minimaxai/minimax-m3.1-flash",
            "deepseek-ai/deepseek-v3.2",
        ],
    },
    "openai": {
        "complex": "gpt-6.2-sol",
        "normal": "gpt-6.2-sol",
        "fast": "gpt-6.2-sol",
        "presets": {
            "complex": ["gpt-6.2-sol", "gpt-6.2-astra", "gpt-4o"],
            "normal": ["gpt-6.2-sol", "gpt-6-mini", "gpt-4o-mini"],
        },
        "fallbacks": [
            "gpt-6.2-astra",
            "gpt-6-astra",
            "gpt-6-mini",
            "gpt-4o",
            "gpt-4o-mini",
        ],
    },
    "anthropic": {
        "complex": "claude-opus-5-5",
        "normal": "claude-sonnet-5-5",
        "fast": "claude-sonnet-5-5",
        "presets": {
            "complex": ["claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-4-5"],
            "normal": ["claude-sonnet-5-5", "claude-haiku-5-5", "claude-3-7-sonnet-latest"],
        },
        "fallbacks": [
            "claude-fable-5-2",
            "claude-sonnet-5-5",
            "claude-haiku-5-5",
            "claude-sonnet-4-5",
            "claude-3-7-sonnet-latest",
        ],
    },
    "gemini": {
        "complex": "gemini-4-hydrogen",
        "normal": "gemini-4-hydrogen",
        "fast": "gemini-4-hydrogen",
        "presets": {
            "complex": ["gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon", "gemini-2.5-pro"],
            "normal": ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-4-flash", "gemini-2.5-flash"],
        },
        "fallbacks": [
            "gemini-3.8-flash",
            "gemini-4-neon",
            "gemini-4-carbon",
            "gemini-4-flash",
            "gemini-2.5-pro",
            "gemini-2.5-flash",
        ],
    },
    "openrouter": {
        "complex": "openai/gpt-6.2-sol",
        "normal": "google/gemini-4-hydrogen",
        "fast": "google/gemini-4-hydrogen",
        "presets": {
            "complex": [
                "openai/gpt-6.2-sol",
                "anthropic/claude-opus-5.5",
                "moonshotai/kimi-k3.1-pro",
                "google/gemini-4-hydrogen",
            ],
            "normal": [
                "google/gemini-4-hydrogen",
                "openai/gpt-6.2-sol",
                "anthropic/claude-sonnet-5.5",
            ],
        },
        "fallbacks": [
            "anthropic/claude-opus-5.5",
            "google/gemini-4-hydrogen",
            "openai/gpt-6.2-sol",
            "moonshotai/kimi-k3.1-pro",
            "deepseek/deepseek-r1",
        ],
    },
}

COMPLEX_TASKS = frozenset({
    "decomposition",
    "hypothesis_generation",
    "hypothesis_validation",
    "novelty_check",
    "deep_synthesis",
    "meta_reasoning",
    "consensus",
    "report_final",
    "code_generation",
    "vision",
    "image_analysis",
    "deep_paper_reading",
    "deep_research",
    "experiment_design",
})

NORMAL_TASKS = frozenset({
    "routing",
    "priority_scoring",
    "report_draft",
    "summarization",
    "fact_checking",
    "qa",
    "search_query",
    "document_extraction",
})

ALL_KNOWN_TASKS: Tuple[str, ...] = (
    "routing",
    "decomposition",
    "hypothesis_generation",
    "hypothesis_validation",
    "novelty_check",
    "priority_scoring",
    "deep_synthesis",
    "meta_reasoning",
    "consensus",
    "report_draft",
    "report_final",
    "summarization",
    "fact_checking",
    "qa",
    "search_query",
    "document_extraction",
    "code_generation",
    "vision",
    "image_analysis",
    "deep_paper_reading",
)

MODEL_TIERS: Dict[str, Any] = {
    "complex": sorted(COMPLEX_TASKS),
    "normal": sorted(NORMAL_TASKS),
    "task_to_tier": {
        **{t: "complex" for t in COMPLEX_TASKS},
        **{t: "normal" for t in NORMAL_TASKS},
    },
    "providers": PROVIDER_DEFAULT_MODELS,
}

_MODEL_DEFAULT_TIERS: Dict[str, str] = {
    # NVIDIA NIM
    "moonshotai/kimi-k3.1-pro": "complex",
    "minimaxai/minimax-m3.1-flash": "normal",
    "deepseek-ai/deepseek-v3.2": "complex",
    # OpenAI
    "gpt-6.2-astra": "complex",
    "gpt-6.2-sol": "normal",
    "gpt-6-astra": "normal",
    "gpt-6-mini": "normal",
    "gpt-4o": "complex",
    "gpt-4o-mini": "normal",
    # Anthropic (direct hyphenated + OpenRouter/user dotted variants)
    "claude-fable-5-2": "complex",
    "claude-opus-5-5": "complex",
    "claude-fable-5.2": "complex",
    "claude-opus-5.5": "complex",
    "claude-fable-5.1": "complex",
    "claude-mythos-5-2": "complex",
    "claude-mythos-5.2": "complex",
    "mythos-5.1": "complex",
    "claude-sonnet-5-5": "normal",
    "claude-haiku-5-5": "normal",
    "claude-sonnet-5.5": "normal",
    "claude-haiku-5.5": "normal",
    "claude-sonnet-5": "normal",
    "claude-haiku-4.5": "normal",
    "claude-sonnet-4-5": "complex",
    # Gemini
    "gemini-4-neon": "complex",
    "gemini-4-carbon": "complex",
    "gemini-4-pro": "complex",
    "gemini-4-thinking": "complex",
    "gemini-4-argon": "complex",
    "gemini-4-hydrogen": "normal",
    "gemini-4-flash": "normal",
    "gemini-2.5-pro": "complex",
    "gemini-2.5-flash": "normal",
    # OpenRouter
    "openai/gpt-6.2-astra": "complex",
    "anthropic/claude-opus-5.5": "complex",
    "anthropic/claude-fable-5.2": "complex",
    "google/gemini-4-neon": "complex",
    "google/gemini-4-hydrogen": "normal",
    "openai/gpt-6.2-sol": "normal",
    "anthropic/claude-sonnet-5.5": "normal",
}


def normalize_anthropic_model_id(model_name: str) -> str:
    """Normalize dotted Anthropic direct-API versions (e.g. claude-fable-5.2 -> claude-fable-5-2)."""
    if not model_name or "/" in model_name:
        return model_name
    low = model_name.lower()
    if any(tok in low for tok in ("claude", "fable", "opus", "sonnet", "haiku", "mythos")):
        return re.sub(r"(?<=\d)\.(?=\d)", "-", model_name)
    return model_name

_PLACEHOLDER_KEY_MARKERS = ("your_", "placeholder", "changeme", "dummy", "example", "replace_me")


def normalize_provider_name(provider: Optional[str]) -> Optional[str]:
    """Normalize user/CLI aliases (e.g. 'google' -> 'gemini')."""
    if not provider:
        return None
    p = provider.strip().lower().replace("-", "_")
    alias_map = {
        "nvidia": "nvidia",
        "nvidia_nim": "nvidia",
        "nim": "nvidia",
        "google": "gemini",
        "google_gemini": "gemini",
        "gemini": "gemini",
        "anthropic": "anthropic",
        "claude": "anthropic",
        "openai": "openai",
        "openrouter": "openrouter",
        "open_router": "openrouter",
    }
    return alias_map.get(p, p if p in SUPPORTED_PROVIDERS else None)


def get_task_tier(task: Optional[str]) -> str:
    """Return 'complex' or 'normal' for a named SVEL task."""
    if not task:
        return "complex"
    t = task.strip().lower()
    if t in NORMAL_TASKS:
        return "normal"
    if t in COMPLEX_TASKS:
        return "complex"
    if any(k in t for k in ("route", "routing", "score", "draft", "summar", "fact", "qa", "search", "extract")):
        return "normal"
    return "complex"


def _infer_model_tier(model_name: Optional[str], task_hint: Optional[str] = None) -> str:
    """Infer 'complex' vs 'normal' from task_hint or model identifier."""
    if task_hint:
        return get_task_tier(task_hint)
    if not model_name:
        return "complex"
    m = model_name.strip().lower()
    if m in _MODEL_DEFAULT_TIERS:
        return _MODEL_DEFAULT_TIERS[m]
    if any(k in m for k in ("hydrogen", "flash", "mini", "haiku", "sonnet-5", "gpt-6.2-sol", "draft", "4o-mini")):
        return "normal"
    if "astra" in m and "6.2" not in m:
        return "normal"
    return "complex"


_PLACEHOLDER_EXACT_VALUES = frozenset(
    {"disabled", "redacted", "none", "null", "dummy", "placeholder", "example", "replace_me", "changeme", "unset", "not_configured"}
)


def _is_usable_key(val: Optional[str]) -> bool:
    if not val:
        return False
    s = str(val).strip()
    if len(s) < 6:
        return False
    low = s.lower()
    if low in _PLACEHOLDER_EXACT_VALUES:
        return False
    return not any(marker in low for marker in _PLACEHOLDER_KEY_MARKERS)


def _extract_first_key_from_list_str(raw: str) -> str:
    if not raw:
        return ""
    s = raw.strip()
    if s.startswith("["):
        try:
            import ast

            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                for item in parsed:
                    if _is_usable_key(str(item)):
                        return str(item).strip()
        except Exception:
            pass
    for part in s.split(","):
        cand = part.strip().strip("'\"")
        if _is_usable_key(cand):
            return cand
    return ""


def get_provider_key(provider: str, overrides: Optional[Dict[str, str]] = None) -> str:
    """Retrieve the active API key for a provider from overrides or live os.environ."""
    norm = normalize_provider_name(provider)
    if not norm:
        return ""
    if overrides and norm in overrides:
        ov = (overrides.get(norm) or "").strip()
        return ov if _is_usable_key(ov) else ""

    if norm == "nvidia":
        val = (os.getenv("NVIDIA_API_KEY") or os.getenv("NVIDIA_NIM_API_KEY") or "").strip()
        return val if _is_usable_key(val) else ""
    if norm == "openai":
        val = os.getenv("OPENAI_API_KEY", "").strip()
        return val if _is_usable_key(val) else ""
    if norm == "anthropic":
        val = os.getenv("ANTHROPIC_API_KEY", "").strip()
        return val if _is_usable_key(val) else ""
    if norm == "gemini":
        val = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
        return val if _is_usable_key(val) else ""
    if norm == "openrouter":
        single = os.getenv("OPENROUTER_API_KEY", "").strip()
        if _is_usable_key(single):
            return single
        return _extract_first_key_from_list_str(os.getenv("OPENROUTER_API_KEYS", ""))
    return ""


def _sdk_available(provider: str) -> bool:
    """Check whether the client SDK required by a provider is importable or loaded."""
    norm = normalize_provider_name(provider)
    if norm in ("nvidia", "openai", "openrouter"):
        return "openai" in sys.modules or importlib.util.find_spec("openai") is not None
    if norm == "anthropic":
        return "anthropic" in sys.modules or importlib.util.find_spec("anthropic") is not None
    if norm == "gemini":
        return (
            "google.genai" in sys.modules
            or "google.generativeai" in sys.modules
            or importlib.util.find_spec("google.genai") is not None
            or importlib.util.find_spec("google.generativeai") is not None
        )
    return False


def is_provider_configured(provider: str, overrides: Optional[Dict[str, str]] = None) -> bool:
    """Return True iff the provider has a usable API key AND an available SDK."""
    return bool(get_provider_key(provider, overrides=overrides)) and _sdk_available(provider)


def get_configured_providers(overrides: Optional[Dict[str, str]] = None) -> List[str]:
    """Return ordered list of providers that currently have both an API key and available SDK."""
    order = ("nvidia", "anthropic", "gemini", "openai", "openrouter")
    return [p for p in order if is_provider_configured(p, overrides=overrides)]


def get_active_provider(
    preferred_provider: Optional[str] = None,
    overrides: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve the active primary provider given preferences and live environment keys."""
    pref = normalize_provider_name(preferred_provider or os.getenv("SVEL_PRIMARY_PROVIDER"))
    if pref and is_provider_configured(pref, overrides=overrides):
        return pref
    configured = get_configured_providers(overrides=overrides)
    if configured:
        return configured[0]
    return "none"


def get_tier_model(
    provider: str,
    tier: str = "complex",
    complex_override: Optional[str] = None,
    fast_override: Optional[str] = None,
) -> str:
    """Return the configured model for (provider, tier) respecting runtime/env overrides."""
    norm = normalize_provider_name(provider) or "openai"
    eff_tier = "normal" if tier in ("normal", "fast") else "complex"
    defaults = PROVIDER_DEFAULT_MODELS.get(norm, PROVIDER_DEFAULT_MODELS["openai"])

    env_complex = (complex_override if complex_override is not None else os.getenv("SVEL_COMPLEX_MODEL") or os.getenv("SVEL_MODEL") or "").strip()
    env_fast = (fast_override if fast_override is not None else os.getenv("SVEL_FAST_MODEL") or os.getenv("SVEL_NORMAL_MODEL") or "").strip()

    if eff_tier == "complex" and env_complex:
        return normalize_anthropic_model_id(env_complex) if norm == "anthropic" else env_complex
    if eff_tier == "normal" and env_fast:
        return normalize_anthropic_model_id(env_fast) if norm == "anthropic" else env_fast
    return defaults[eff_tier]


# =============================================================================
# DYNAMIC RUNTIME STATE & BACKWARD-COMPATIBLE MODULE CONSTANTS
# =============================================================================
NVIDIA_API_KEY = get_provider_key("nvidia")
OPENAI_API_KEY = get_provider_key("openai")
ANTHROPIC_API_KEY = get_provider_key("anthropic")
GEMINI_API_KEY = get_provider_key("gemini")
GOOGLE_API_KEY = GEMINI_API_KEY
OPENROUTER_API_KEY = get_provider_key("openrouter")

_YAML_MODEL_OVERRIDES: Dict[str, Tuple[str, str]] = {}


def _load_yaml_model_overrides() -> Dict[str, Tuple[str, str]]:
    overrides: Dict[str, Tuple[str, str]] = {}
    try:
        from backend.config import settings

        yaml_models = settings.models
        if yaml_models:
            for task, model_spec in yaml_models.items():
                if isinstance(model_spec, str) and model_spec.strip():
                    overrides[task] = (model_spec.strip(), model_spec.strip())
                elif isinstance(model_spec, (list, tuple)) and len(model_spec) >= 1:
                    primary = str(model_spec[0]).strip()
                    fallback = str(model_spec[1]).strip() if len(model_spec) > 1 else primary
                    overrides[task] = (primary, fallback)
    except Exception:
        pass
    return overrides


_YAML_MODEL_OVERRIDES = _load_yaml_model_overrides()
MODEL_CONFIG: Dict[str, Tuple[str, str]] = {}


def _rebuild_model_config(
    provider: Optional[str] = None,
    complex_override: Optional[str] = None,
    fast_override: Optional[str] = None,
) -> None:
    global MODEL_CONFIG
    active = normalize_provider_name(provider) or get_active_provider()
    eff_provider = active if active != "none" else "openai"
    complex_m = get_tier_model(eff_provider, "complex", complex_override, fast_override)
    normal_m = get_tier_model(eff_provider, "normal", complex_override, fast_override)

    # Pick cross-provider or intra-provider fallback for MODEL_CONFIG tuples
    fallbacks = PROVIDER_DEFAULT_MODELS[eff_provider]["fallbacks"]
    complex_fb = next((m for m in fallbacks if m != complex_m), normal_m)
    normal_fb = next((m for m in fallbacks if m != normal_m), complex_m)

    new_cfg: Dict[str, Tuple[str, str]] = {}
    for task in ALL_KNOWN_TASKS:
        tier = get_task_tier(task)
        if task in _YAML_MODEL_OVERRIDES and eff_provider == "openai":
            new_cfg[task] = _YAML_MODEL_OVERRIDES[task]
        elif tier == "complex":
            new_cfg[task] = (complex_m, complex_fb)
        else:
            new_cfg[task] = (normal_m, normal_fb)
    MODEL_CONFIG.clear()
    MODEL_CONFIG.update(new_cfg)


def _refresh_module_constants() -> None:
    global NVIDIA_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, GOOGLE_API_KEY
    global OPENROUTER_API_KEY
    global ROUTING_MODEL, FACT_CHECKING_MODEL, CODE_GENERATION_MODEL
    global REPORT_DRAFT_MODEL, REPORT_FINAL_MODEL, SUMMARIZATION_MODEL
    global VISION_MODEL, DEEP_PAPER_MODEL
    global TASK_ROUTING_MODEL, TASK_DECOMPOSITION_MODEL, HYPOTHESIS_GENERATION_MODEL
    global HYPOTHESIS_VALIDATION_MODEL, NOVELTY_CHECKING_MODEL, PRIORITY_SCORING_MODEL
    global DEEP_RESEARCH_SYNTHESIS_MODEL, META_REASONING_MODEL, CONSENSUS_VERIFICATION_MODEL
    global QUESTION_ANSWERING_MODEL, WEB_QUERY_FORMULATION_MODEL, DOCUMENT_EXTRACTION_MODEL
    global VISUAL_INTERPRETATION_MODEL, IMAGE_VIDEO_ANALYSIS_MODEL, DEEP_PAPER_READING_MODEL

    NVIDIA_API_KEY = get_provider_key("nvidia")
    OPENAI_API_KEY = get_provider_key("openai")
    ANTHROPIC_API_KEY = get_provider_key("anthropic")
    GEMINI_API_KEY = get_provider_key("gemini")
    GOOGLE_API_KEY = GEMINI_API_KEY
    OPENROUTER_API_KEY = get_provider_key("openrouter")

    ROUTING_MODEL = MODEL_CONFIG["routing"][0]
    FACT_CHECKING_MODEL = MODEL_CONFIG["fact_checking"][0]
    CODE_GENERATION_MODEL = MODEL_CONFIG["code_generation"][0]
    REPORT_DRAFT_MODEL = MODEL_CONFIG["report_draft"][0]
    REPORT_FINAL_MODEL = MODEL_CONFIG["report_final"][0]
    SUMMARIZATION_MODEL = MODEL_CONFIG["summarization"][0]
    VISION_MODEL = MODEL_CONFIG["vision"][0]
    DEEP_PAPER_MODEL = MODEL_CONFIG["deep_paper_reading"][0]

    TASK_ROUTING_MODEL = MODEL_CONFIG["routing"][0]
    TASK_DECOMPOSITION_MODEL = MODEL_CONFIG["decomposition"][0]
    HYPOTHESIS_GENERATION_MODEL = MODEL_CONFIG["hypothesis_generation"][0]
    HYPOTHESIS_VALIDATION_MODEL = MODEL_CONFIG["hypothesis_validation"][0]
    NOVELTY_CHECKING_MODEL = MODEL_CONFIG["novelty_check"][0]
    PRIORITY_SCORING_MODEL = MODEL_CONFIG["priority_scoring"][0]
    DEEP_RESEARCH_SYNTHESIS_MODEL = MODEL_CONFIG["deep_synthesis"][0]
    META_REASONING_MODEL = MODEL_CONFIG["meta_reasoning"][0]
    CONSENSUS_VERIFICATION_MODEL = MODEL_CONFIG["consensus"][0]
    QUESTION_ANSWERING_MODEL = MODEL_CONFIG["qa"][0]
    WEB_QUERY_FORMULATION_MODEL = MODEL_CONFIG["search_query"][0]
    DOCUMENT_EXTRACTION_MODEL = MODEL_CONFIG["document_extraction"][0]
    VISUAL_INTERPRETATION_MODEL = MODEL_CONFIG["vision"][0]
    IMAGE_VIDEO_ANALYSIS_MODEL = MODEL_CONFIG["image_analysis"][0]
    DEEP_PAPER_READING_MODEL = MODEL_CONFIG["deep_paper_reading"][0]


_rebuild_model_config()
_refresh_module_constants()


MODEL_PROVIDERS: Dict[str, str] = {
    "openrouter": "openrouter",
    "anthropic/": "openrouter",
    "openai/": "openrouter",
    "google/": "openrouter",
    "minimaxai/": "nvidia",
    "nvidia/": "nvidia",
    "deepseek-ai/": "nvidia",
    "moonshotai/": "nvidia",
    "kimi": "nvidia",
    "mistralai/": "openrouter",
    "meta-llama/": "openrouter",
    "qwen/": "openrouter",
    "deepseek/": "openrouter",
    "gemini": "gemini",
    "neon": "gemini",
    "hydrogen": "gemini",
    "carbon": "gemini",
    "argon": "gemini",
    "claude": "anthropic",
    "sonnet": "anthropic",
    "opus": "anthropic",
    "haiku": "anthropic",
    "fable": "anthropic",
    "mythos": "anthropic",
    "gpt": "openai",
    "astra": "openai",
    "sol": "openai",
    "o1": "openai",
    "o3": "openai",
    "o4": "openai",
}


def _detect_model_provider(model_name: Optional[str]) -> Optional[str]:
    """Detect the intrinsic provider from a model identifier (without fallback)."""
    name = (model_name or "").lower().strip()
    if not name:
        return None
    for prefix, provider in MODEL_PROVIDERS.items():
        if prefix in name:
            return provider
    if "/" in name:
        return "openrouter"
    return None


def _model_belongs_to_provider(model_name: Optional[str], provider: str) -> bool:
    """Check if model_name is native to target provider (safe to pass directly to its API)."""
    if not model_name:
        return False
    detected = _detect_model_provider(model_name)
    if detected == provider:
        return True
    if provider == "nvidia" and any(
        tok in model_name.lower()
        for tok in ("moonshotai/", "minimaxai/", "nvidia/", "deepseek-ai/", "qwen/", "z-ai/", "kimi")
    ):
        return True
    if provider == "openrouter" and "/" in model_name:
        return True
    # Custom unprefixed model IDs can belong to the active provider if not clearly another vendor's
    if detected is None:
        return True
    return False


def resolve_provider(
    model_name: str,
    preferred_provider: Optional[str] = None,
    overrides: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve which provider should execute a request for `model_name`."""
    pref = normalize_provider_name(preferred_provider or os.getenv("SVEL_PRIMARY_PROVIDER"))
    detected = _detect_model_provider(model_name)

    if pref and is_provider_configured(pref, overrides=overrides):
        if _model_belongs_to_provider(model_name, pref) or detected in (None, pref):
            return pref

    if detected and is_provider_configured(detected, overrides=overrides):
        return detected

    if "/" in (model_name or "") and _model_belongs_to_provider(model_name, "nvidia") and is_provider_configured(
        "nvidia", overrides=overrides
    ):
        return "nvidia"

    # Handle slash-prefixed open-weight models via OpenRouter
    if "/" in (model_name or "") and is_provider_configured("openrouter", overrides=overrides):
        return "openrouter"

    active = get_active_provider(preferred_provider=pref, overrides=overrides)
    if active != "none":
        return active
    return detected or "nvidia"


def get_model(task: str, provider: Optional[str] = None) -> str:
    """Return the active model for `task`, honoring single-key tiered routing and env overrides."""
    eff_provider = normalize_provider_name(provider) or get_active_provider()
    if eff_provider != "none":
        tier = get_task_tier(task)
        return get_tier_model(eff_provider, tier)
    default_pair = ("gpt-6.2-sol", "gpt-6.2-sol") if get_task_tier(task) == "complex" else ("gpt-6.2-sol", "gpt-6-mini")
    return MODEL_CONFIG.get(task, default_pair)[0]


def get_fallback(task: str, provider: Optional[str] = None) -> str:
    """Return the fallback model for `task`."""
    eff_provider = normalize_provider_name(provider) or get_active_provider()
    if eff_provider != "none":
        primary = get_model(task, provider=eff_provider)
        fallbacks = PROVIDER_DEFAULT_MODELS.get(eff_provider, {}).get("fallbacks", [])
        for fb in fallbacks:
            if fb != primary:
                return fb
    return MODEL_CONFIG.get(task, ("gpt-6.2-sol", "claude-opus-5-5"))[1]


def get_model_with_fallback(task: str, provider: Optional[str] = None) -> tuple:
    return (get_model(task, provider=provider), get_fallback(task, provider=provider))


# =============================================================================
# DYNAMIC FRONTIER MODEL CAPACITIES (1M+ TOKEN CEILING & AUTO-SURVIVAL)
# =============================================================================
DEFAULT_FRONTIER_MAX_TOKENS = int(os.getenv("ULTRON_MAX_OUTPUT_TOKENS", "65536"))

MODEL_MAX_OUTPUT_TOKENS: Dict[str, int] = {
    # NVIDIA NIM
    "moonshotai/kimi-k3.1-pro": 32768,
    "kimi-k3.1-pro": 32768,
    "minimaxai/minimax-m3.1-flash": 16384,
    "deepseek-ai/deepseek-v3.2": 32768,
    # Google Gemini 4 Neon / Hydrogen / Carbon / Argon
    "gemini-3.8-flash": 65536,
    "gemini-4-neon": 128000,
    "gemini-4-carbon": 128000,
    "gemini-4-argon": 128000,
    "gemini-4-pro": 128000,
    "gemini-4-hydrogen": 65536,
    "gemini-4-flash": 65536,
    "gemini-4": 128000,
    "gemini-2.5-pro": 65536,
    "gemini-2.5-flash": 65536,
    "gemini-2.5": 65536,
    "gemini-2.0-flash": 65536,
    "gemini-2.0-pro": 65536,
    "gemini-2.0": 65536,
    "gemini-1.5": 32768,
    # Anthropic Frontier
    "claude-fable-5-2": 128000,
    "claude-opus-5-5": 128000,
    "claude-mythos-5-2": 128000,
    "claude-sonnet-5-5": 64000,
    "claude-haiku-5-5": 64000,
    "claude-fable-5.2": 128000,
    "claude-opus-5.5": 128000,
    "claude-mythos-5.2": 128000,
    "opus-5.5": 128000,
    "opus-5": 128000,
    "claude-opus-5": 128000,
    "claude-fable-5.1": 64000,
    "claude-sonnet-5": 64000,
    "claude-haiku-4.5": 64000,
    "claude-sonnet-4-5": 64000,
    "claude-3-7-sonnet": 64000,
    # OpenAI Frontier
    "gpt-6.2-astra": 128000,
    "gpt-6.2-sol": 128000,
    "gpt-6-astra": 128000,
    "gpt-6-mini": 65536,
    "gpt-6.1-sol": 100000,
    "gpt-5.6-sol": 100000,
    "gpt-6": 65536,
    "gpt-5.5": 65536,
    "gpt-5": 65536,
    "gpt-4o": 16384,
    "gpt-4o-mini": 16384,
    "o1": 100000,
    "o3": 100000,
    "o4": 100000,
}


def get_model_max_output_tokens(model_name: Optional[str]) -> int:
    """Return the architectural frontier token capacity for the target model."""
    if not model_name:
        return DEFAULT_FRONTIER_MAX_TOKENS
    m = model_name.lower().strip()
    if m in MODEL_MAX_OUTPUT_TOKENS:
        return MODEL_MAX_OUTPUT_TOKENS[m]
    for pattern, limit in MODEL_MAX_OUTPUT_TOKENS.items():
        if pattern in m:
            return limit
    return DEFAULT_FRONTIER_MAX_TOKENS


_DEEP_TASK_HINTS = {
    "code_generation",
    "deep_synthesis",
    "hypothesis_generation",
    "hypothesis_validation",
    "decomposition",
    "novelty_check",
    "meta_reasoning",
    "consensus",
    "report_final",
    "deep_paper_reading",
    "experiment_design",
    "manuscript",
    "paper_writing",
    "reasoning",
    "math",
    "synthesis",
    "report",
    "experiment",
    "discovery",
}

_DEEP_PROMPT_KEYWORDS = (
    "executable python",
    "python code",
    "calculate",
    "calculating",
    "synthesize",
    "manuscript",
    "formulate",
    "hypothesis",
    "hypotheses",
    "sympy",
    "design an experiment",
    "experiment protocol",
    "derivation",
    "simulation",
    "buried sasa",
    "coulombic",
    "```python",
)


def resolve_dynamic_token_budget(
    prompt: str,
    model: Optional[str] = None,
    requested_tokens: Optional[int] = None,
    override_tokens: Optional[int] = None,
    task_hint: Optional[str] = None,
) -> int:
    """
    Dynamic token budget resolver:
    - Deep scientific tasks (or deep task_hints) unlock the model's full architectural ceiling.
    - Short, non-deep tasks with an explicit small token limit (e.g. 50 or 250 tokens) honor the caller's explicit constraint.
    """
    model_ceiling = get_model_max_output_tokens(model)
    caller_req = max(int(override_tokens or 0), int(requested_tokens or 0))
    p_lower = (prompt or "").lower()
    hint_lower = (task_hint or "").lower().strip()

    is_deep = (
        hint_lower in _DEEP_TASK_HINTS
        or any(k in p_lower for k in _DEEP_PROMPT_KEYWORDS)
        or len(p_lower) > 800
    )
    if is_deep or caller_req <= 0:
        return max(caller_req, model_ceiling)
    if caller_req < 1024:
        return min(caller_req, model_ceiling)
    return max(caller_req, model_ceiling)


def _extract_server_max_tokens_from_error(err_str: str, current_tokens: int) -> Optional[int]:
    """If an API endpoint rejects a high max_tokens value, extract its exact supported ceiling from the error message."""
    patterns = [
        r"(?:<=|less than or equal to|maximum[^0-9]*|at most|exceeds[^0-9]*|up to|max_tokens[^0-9]*|range\s*\[\s*\d+\s*,\s*)(\d{3,7})",
        r"(\d{4,7})\s*(?:tokens|is the maximum)",
    ]
    for pat in patterns:
        for m in re.finditer(pat, err_str, re.IGNORECASE):
            val = int(m.group(1))
            if 512 <= val < current_tokens:
                return val
    if any(
        k in err_str.lower()
        for k in [
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "token limit",
            "context_length_exceeded",
            "too many tokens",
            "invalid_request_error",
            "400",
            "422",
            "streaming is required",
            "10 minutes",
        ]
    ):
        for step in [262144, 131072, 65536, 32768, 16384, 8192, 4096]:
            if step < current_tokens:
                return step
    return None


# =============================================================================
# FRONTIER REASONING SANITIZER
# =============================================================================
def is_reasoning_model(model: Optional[str]) -> bool:
    if not model:
        return False
    m = model.lower().strip()
    if re.search(r"\b(o1|o3|o4|r1|qwq)\b", m) or re.search(r"^(o1|o3|o4|astra|mythos)", m):
        return True
    indicators = [
        "gpt-6",
        "gpt-5.6",
        "gpt-5.5",
        "gpt-5",
        "astra",
        "extra",
        "sol",
        "mythos",
        "fable",
        "opus-5",
        "fable-5",
        "sonnet-5",
        "gemini-4",
        "neon",
        "carbon",
        "argon",
        "thinking",
        "reasoning",
        "o1-",
        "o3-",
        "o4-",
        "r1-",
    ]
    return any(ind in m for ind in indicators)


def sanitize_payload(
    provider: str, model: str, payload: Dict[str, Any], thinking_enabled: bool = False
) -> Dict[str, Any]:
    sanitized = dict(payload)
    reasoning = is_reasoning_model(model) or thinking_enabled
    model_ceiling = get_model_max_output_tokens(model)

    if reasoning and provider != "openrouter":
        for k in ["temperature", "top_p", "presence_penalty", "frequency_penalty", "logit_bias", "top_k"]:
            sanitized.pop(k, None)

    if sanitized.get("temperature") is None:
        sanitized.pop("temperature", None)

    omit_cap = os.getenv("ULTRON_OMIT_MAX_TOKENS", "false").lower() == "true"

    if provider == "openai":
        tok = sanitized.pop("max_tokens", None)
        if omit_cap:
            sanitized.pop("max_completion_tokens", None)
        elif reasoning:
            if "max_completion_tokens" not in sanitized:
                sanitized["max_completion_tokens"] = int(tok) if tok else model_ceiling
        else:
            if "max_completion_tokens" not in sanitized:
                sanitized["max_tokens"] = int(tok) if tok else model_ceiling
    elif provider == "nvidia":
        tok = sanitized.pop("max_completion_tokens", None)
        if omit_cap:
            sanitized.pop("max_tokens", None)
        elif "max_tokens" not in sanitized:
            sanitized["max_tokens"] = min(int(tok) if tok else model_ceiling, model_ceiling)
    elif provider == "openrouter":
        if omit_cap:
            sanitized.pop("max_tokens", None)
            sanitized.pop("max_completion_tokens", None)
        elif "max_tokens" not in sanitized:
            sanitized["max_tokens"] = model_ceiling
    elif provider == "anthropic":
        if reasoning or "thinking" in sanitized:
            sanitized.pop("temperature", None)
            sanitized.pop("top_p", None)
        if "max_tokens" not in sanitized or sanitized["max_tokens"] is None:
            sanitized["max_tokens"] = model_ceiling
    elif provider == "gemini":
        if reasoning:
            sanitized.pop("temperature", None)
            sanitized.pop("top_p", None)
            sanitized.pop("top_k", None)
        if omit_cap:
            sanitized.pop("max_output_tokens", None)
        elif "max_output_tokens" not in sanitized:
            sanitized["max_output_tokens"] = model_ceiling

    return sanitized


# =============================================================================
# RESPONSE CACHE
# =============================================================================
class ResponseCache:
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self._memory_cache: Dict[str, Tuple[str, float]] = {}
        self._max_size = max_size
        self._ttl = ttl_seconds

    def _hash_key(self, model: str, messages: List[Dict], temperature: Optional[float] = None) -> str:
        temp_val = "none" if (temperature is None or is_reasoning_model(model)) else str(temperature)
        content = f"system_shared:{model}:{temp_val}:{json.dumps(messages, sort_keys=True)}"
        return f"llm_cache:{hashlib.md5(content.encode()).hexdigest()}"

    def get(self, model: str, messages: List[Dict], temperature: Optional[float] = None) -> Optional[str]:
        key = self._hash_key(model, messages, temperature)
        if key in self._memory_cache:
            response, timestamp = self._memory_cache[key]
            if time.time() - timestamp < self._ttl:
                return response
            del self._memory_cache[key]
        return None

    def set(self, model: str, messages: List[Dict], temperature: Optional[float] = None, response: str = ""):
        key = self._hash_key(model, messages, temperature)
        if len(self._memory_cache) >= self._max_size:
            oldest_key = min(self._memory_cache.keys(), key=lambda k: self._memory_cache[k][1])
            del self._memory_cache[oldest_key]
        self._memory_cache[key] = (response, time.time())


_response_cache = None


def get_response_cache() -> ResponseCache:
    global _response_cache
    if _response_cache is None:
        _response_cache = ResponseCache()
    return _response_cache


# =============================================================================
# CLIENTS
# =============================================================================
nvidia_client = None
async_nvidia_client = None
openai_client = None
async_openai_client = None
openrouter_client = None
async_openrouter_client = None
anthropic_client = None
gemini_client = None

NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _refresh_clients() -> None:
    global nvidia_client, async_nvidia_client
    global openai_client, async_openai_client, openrouter_client, async_openrouter_client
    global anthropic_client, gemini_client

    nvidia_client = None
    async_nvidia_client = None
    openai_client = None
    async_openai_client = None
    openrouter_client = None
    async_openrouter_client = None
    anthropic_client = None
    gemini_client = None

    nv_key = get_provider_key("nvidia")
    oa_key = get_provider_key("openai")
    or_key = get_provider_key("openrouter")
    ant_key = get_provider_key("anthropic")
    gem_key = get_provider_key("gemini")

    try:
        from openai import AsyncOpenAI, OpenAI

        if nv_key:
            nvidia_client = OpenAI(api_key=nv_key, base_url=NVIDIA_BASE_URL, timeout=180.0)
            async_nvidia_client = AsyncOpenAI(api_key=nv_key, base_url=NVIDIA_BASE_URL, timeout=180.0)
        if oa_key:
            openai_client = OpenAI(api_key=oa_key)
            async_openai_client = AsyncOpenAI(api_key=oa_key)
        if or_key:
            headers = {
                "HTTP-Referer": "https://github.com/Samar0-star/SVEL",
                "X-Title": "SVEL AI Scientist",
            }
            openrouter_client = OpenAI(api_key=or_key, base_url=OPENROUTER_BASE_URL, default_headers=headers)
            async_openrouter_client = AsyncOpenAI(api_key=or_key, base_url=OPENROUTER_BASE_URL, default_headers=headers)
    except Exception:
        pass

    try:
        import anthropic

        if ant_key:
            anthropic_client = anthropic.Anthropic(api_key=ant_key)
    except Exception:
        pass

    if gem_key:
        try:
            from google import genai as google_genai

            gemini_client = google_genai.Client(api_key=gem_key)
        except Exception:
            try:
                import google.generativeai as legacy_genai

                legacy_genai.configure(api_key=gem_key)
                gemini_client = legacy_genai
            except Exception:
                pass


_refresh_clients()


def _estimate_provider_tokens(text: str) -> int:
    return max(1, int(len(text) / 3.5)) if text else 1


# =============================================================================
# ERROR CLASSIFICATION & RETRY POLICY
# =============================================================================
_MODEL_NOT_FOUND_MARKERS = (
    "404",
    "model_not_found",
    "model not found",
    "does not exist",
    "not_found",
    "unknown model",
    "invalid model",
    "is not supported",
    "no such model",
    "not found for api version",
)

_AUTH_ERROR_MARKERS = (
    "401",
    "403",
    "invalid_api_key",
    "incorrect api key",
    "authentication_error",
    "permission_denied",
    "unauthorized",
    "api_key_invalid",
)


def _is_model_not_found_error(exc: Exception) -> bool:
    status_code = getattr(exc, "status_code", None)
    if status_code == 404:
        return True
    err_lower = str(exc).lower()
    return any(marker in err_lower for marker in _MODEL_NOT_FOUND_MARKERS)


def _is_non_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (AttributeError, ValueError, ImportError, TypeError)):
        return True
    status_code = getattr(exc, "status_code", None)
    if status_code in (400, 401, 403, 404):
        return True
    if _is_model_not_found_error(exc):
        return True
    err_lower = str(exc).lower()
    return any(marker in err_lower for marker in _AUTH_ERROR_MARKERS)


def _should_retry_llm_call(exc: Exception) -> bool:
    return not _is_non_retryable_error(exc)


_INTERNAL_ROUTING_KWARGS = {
    "task",
    "task_hint",
    "source",
    "enable_thinking",
    "reasoning_effort",
    "thinking_effort",
    "api_key",
    "base_url",
    "return_full_object",
    "use_cache",
    "max_tokens_override",
    "is_json",
    "expected_key",
    "system_prompt",
    "fallback_models",
}


def _strip_internal_kwargs(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k not in _INTERNAL_ROUTING_KWARGS}


# =============================================================================
# CALL WRAPPERS (WITH AUTO-SURVIVAL TOKEN ADAPTATION)
# =============================================================================
@retry(
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_llm_call),
    reraise=True,
)
def _call_anthropic(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    target_model = normalize_anthropic_model_id(model or get_model("deep_synthesis", provider="anthropic"))
    import anthropic

    api_key = (kwargs.get("api_key") or get_provider_key("anthropic")).strip()
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is not configured")
    client = anthropic.Anthropic(api_key=api_key)

    eff_tokens = resolve_dynamic_token_budget(
        prompt=prompt, model=target_model, requested_tokens=max_tokens, task_hint=kwargs.get("task")
    )
    params: Dict[str, Any] = {
        "model": target_model,
        "max_tokens": eff_tokens,
        "messages": [{"role": "user", "content": prompt}],
    }
    if kwargs.get("system_prompt"):
        params["system"] = kwargs["system_prompt"]
    if temperature is not None:
        params["temperature"] = temperature
    params.update(_strip_internal_kwargs(kwargs))
    params = sanitize_payload("anthropic", target_model, params)

    for _adapt_attempt in range(3):
        try:
            resp = client.messages.create(**params)
            break
        except Exception as e:
            cur_tok = params.get("max_tokens", eff_tokens)
            adapted = _extract_server_max_tokens_from_error(str(e), cur_tok)
            if adapted and adapted < cur_tok:
                MODEL_MAX_OUTPUT_TOKENS[target_model.lower()] = adapted
                params["max_tokens"] = adapted
                continue
            raise
    text = (
        getattr(resp.content[0], "text", str(resp.content[0]))
        if hasattr(resp, "content") and resp.content
        else str(resp)
    )

    provider_tokens = _estimate_provider_tokens(prompt) + _estimate_provider_tokens(text)
    return {"text": text, "model": target_model, "model_used": target_model, "provider_tokens": provider_tokens}


@retry(
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_llm_call),
    reraise=True,
)
def _call_openai(
    prompt: str,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    **kwargs,
) -> Dict[str, Any]:
    target_model = model or get_model("code_generation", provider="openai")
    from openai import OpenAI

    base_url = kwargs.get("base_url")
    is_openrouter = bool(base_url and "openrouter.ai" in base_url)
    api_key = (
        kwargs.get("api_key")
        or (get_provider_key("openrouter") if is_openrouter else get_provider_key("openai"))
    ).strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not configured" if is_openrouter else "OPENAI_API_KEY is not configured")

    client_kwargs: Dict[str, Any] = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
        if is_openrouter:
            client_kwargs["default_headers"] = {
                "HTTP-Referer": "https://github.com/Samar0-star/SVEL",
                "X-Title": "SVEL AI Scientist",
            }
    client = OpenAI(**client_kwargs)

    eff_tokens = resolve_dynamic_token_budget(
        prompt=prompt, model=target_model, requested_tokens=max_tokens, task_hint=kwargs.get("task")
    )
    messages: List[Dict[str, str]] = []
    if kwargs.get("system_prompt"):
        messages.append({"role": "system", "content": str(kwargs["system_prompt"])})
    messages.append({"role": "user", "content": prompt})

    params: Dict[str, Any] = {"model": target_model, "max_tokens": eff_tokens, "messages": messages}
    if temperature is not None:
        params["temperature"] = temperature
    params.update(_strip_internal_kwargs(kwargs))
    params = sanitize_payload("openrouter" if is_openrouter else "openai", target_model, params)

    for _adapt_attempt in range(3):
        try:
            resp = client.chat.completions.create(**params)
            break
        except Exception as e:
            tok_key = "max_completion_tokens" if "max_completion_tokens" in params else "max_tokens"
            cur_tok = params.get(tok_key, eff_tokens)
            adapted = _extract_server_max_tokens_from_error(str(e), cur_tok)
            if adapted and adapted < cur_tok:
                MODEL_MAX_OUTPUT_TOKENS[target_model.lower()] = adapted
                params[tok_key] = adapted
                continue
            if tok_key in params and any(k in str(e).lower() for k in ["max_tokens", "max_completion_tokens"]):
                params.pop(tok_key, None)
                continue
            raise
    text = resp.choices[0].message.content or ""
    thinking = getattr(resp.choices[0].message, "reasoning_content", None)

    provider_tokens = _estimate_provider_tokens(prompt) + _estimate_provider_tokens(text)
    return {
        "text": text,
        "thinking": thinking,
        "model": target_model,
        "model_used": target_model,
        "provider_tokens": provider_tokens,
    }


@retry(
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_llm_call),
    reraise=True,
)
def _call_nvidia(
    prompt: str,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    **kwargs,
) -> Dict[str, Any]:
    """Invoke NVIDIA NIM OpenAI-compatible endpoint with SSE streaming and default low thinking for Kimi K3.1."""
    target_model = model or get_model("hypothesis_generation", provider="nvidia")
    from openai import OpenAI

    api_key = (kwargs.get("api_key") or get_provider_key("nvidia")).strip()
    if not api_key:
        raise ValueError("NVIDIA_API_KEY is not configured")

    base_url = kwargs.get("base_url") or NVIDIA_BASE_URL
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=180.0)

    eff_tokens = resolve_dynamic_token_budget(
        prompt=prompt, model=target_model, requested_tokens=max_tokens, task_hint=kwargs.get("task")
    )
    eff_tokens = min(eff_tokens, get_model_max_output_tokens(target_model))
    messages: List[Dict[str, str]] = []
    if kwargs.get("system_prompt"):
        messages.append({"role": "system", "content": str(kwargs["system_prompt"])})
    messages.append({"role": "user", "content": prompt})

    is_kimi = "kimi" in target_model.lower()
    req_effort = (
        kwargs.get("reasoning_effort")
        or kwargs.get("thinking_effort")
        or os.getenv("SVEL_THINKING_EFFORT")
        or ("low" if is_kimi else "")
    )
    enable_thinking = kwargs.get("enable_thinking")

    params: Dict[str, Any] = {
        "model": target_model,
        "max_tokens": eff_tokens,
        "messages": messages,
    }
    if temperature is not None:
        params["temperature"] = temperature
    if enable_thinking is False:
        params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    elif is_kimi and str(req_effort).lower() not in ("", "off", "none", "false", "0"):
        params["reasoning_effort"] = str(req_effort).lower()
    params.update(_strip_internal_kwargs(kwargs))
    params = sanitize_payload("nvidia", target_model, params)

    # Stream SSE on NIM by default so long reasoning chains do not hit proxy read timeouts
    use_stream = bool(kwargs.get("stream", True))
    if use_stream:
        params["stream"] = True

    resp = client.chat.completions.create(**params)
    text_parts: List[str] = []
    thinking_parts: List[str] = []
    if hasattr(resp, "choices"):
        text = resp.choices[0].message.content or ""
        thinking = getattr(resp.choices[0].message, "reasoning_content", None)
    else:
        for chunk in resp:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            rc = getattr(delta, "reasoning_content", None)
            if rc:
                thinking_parts.append(str(rc))
            ct = getattr(delta, "content", None)
            if ct:
                text_parts.append(str(ct))
        text = "".join(text_parts)
        thinking = "".join(thinking_parts) if thinking_parts else None

    provider_tokens = _estimate_provider_tokens(prompt) + _estimate_provider_tokens(text)
    return {
        "text": text,
        "thinking": thinking,
        "reasoning_effort": params.get("reasoning_effort", "off" if enable_thinking is False else "default"),
        "model": target_model,
        "model_used": target_model,
        "provider_tokens": provider_tokens,
    }


def _call_openrouter(
    prompt: str,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    **kwargs,
) -> Dict[str, Any]:
    target_model = model or get_model("hypothesis_generation", provider="openrouter")
    api_key = (kwargs.get("api_key") or get_provider_key("openrouter")).strip()
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY is not configured")
    merged_kwargs = dict(kwargs)
    merged_kwargs["api_key"] = api_key
    merged_kwargs["base_url"] = OPENROUTER_BASE_URL
    return _call_openai(
        prompt=prompt,
        model=target_model,
        max_tokens=max_tokens,
        temperature=temperature,
        **merged_kwargs,
    )


def _is_mock_object(obj: Any) -> bool:
    return obj is not None and (
        hasattr(obj, "assert_called")
        or hasattr(obj, "_mock_name")
        or type(obj).__module__.startswith("unittest.mock")
    )


def _select_gemini_sdk() -> str:
    """Choose 'genai' (google-genai) or 'legacy' (google.generativeai) cleanly."""
    forced = os.getenv("SVEL_GEMINI_SDK", "").strip().lower()
    if forced in ("legacy", "generativeai", "google.generativeai"):
        return "legacy"
    if forced in ("genai", "google-genai", "google.genai"):
        return "genai"

    # Respect mocked google.generativeai in tests if google.genai is not explicitly mocked
    legacy_mod = sys.modules.get("google.generativeai")
    genai_mod = sys.modules.get("google.genai")
    if legacy_mod is not None and _is_mock_object(getattr(legacy_mod, "GenerativeModel", None)):
        if genai_mod is None or not _is_mock_object(getattr(genai_mod, "Client", None)):
            return "legacy"

    if genai_mod is not None or importlib.util.find_spec("google.genai") is not None:
        return "genai"
    if legacy_mod is not None or importlib.util.find_spec("google.generativeai") is not None:
        return "legacy"
    raise ImportError("Neither google-genai nor google-generativeai SDK is installed")


@retry(
    wait=wait_exponential(multiplier=1, min=1, max=16),
    stop=stop_after_attempt(3),
    retry=retry_if_exception(_should_retry_llm_call),
    reraise=True,
)
def _call_gemini(
    prompt: str,
    max_tokens: Optional[int] = None,
    temperature: Optional[float] = None,
    model: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    target_model = model or get_model("document_extraction", provider="gemini")
    api_key = (kwargs.get("api_key") or get_provider_key("gemini")).strip()
    if not api_key:
        raise ValueError("GEMINI_API_KEY / GOOGLE_API_KEY is not configured")

    eff_tokens = resolve_dynamic_token_budget(
        prompt=prompt, model=target_model, requested_tokens=max_tokens, task_hint=kwargs.get("task")
    )
    gen_config: Dict[str, Any] = {"max_output_tokens": eff_tokens}
    if temperature is not None:
        gen_config["temperature"] = temperature
    gen_config.update(_strip_internal_kwargs(kwargs))
    gen_config = sanitize_payload("gemini", target_model, gen_config)

    sdk_choice = _select_gemini_sdk()
    if sdk_choice == "genai":
        from google import genai as google_genai
        from google.genai import types as genai_types

        client = google_genai.Client(api_key=api_key)
        sys_prompt = kwargs.get("system_prompt")
        for _adapt_attempt in range(3):
            try:
                cfg_dict = dict(gen_config)
                if sys_prompt:
                    cfg_dict["system_instruction"] = str(sys_prompt)
                cfg = genai_types.GenerateContentConfig(**cfg_dict) if hasattr(genai_types, "GenerateContentConfig") else cfg_dict
                resp = client.models.generate_content(model=target_model, contents=prompt, config=cfg)
                break
            except Exception as e:
                cur_tok = gen_config.get("max_output_tokens", eff_tokens)
                adapted = _extract_server_max_tokens_from_error(str(e), cur_tok)
                if adapted and adapted < cur_tok:
                    MODEL_MAX_OUTPUT_TOKENS[target_model.lower()] = adapted
                    gen_config["max_output_tokens"] = adapted
                    continue
                if "max_output_tokens" in gen_config and "token" in str(e).lower():
                    gen_config.pop("max_output_tokens", None)
                    continue
                raise
        text = getattr(resp, "text", None) or str(resp)
    else:
        import google.generativeai as legacy_genai

        legacy_genai.configure(api_key=api_key)
        for _adapt_attempt in range(3):
            try:
                generation_config = (
                    legacy_genai.types.GenerationConfig(**gen_config)
                    if hasattr(legacy_genai, "types") and hasattr(legacy_genai.types, "GenerationConfig")
                    else gen_config
                )
                model_kwargs: Dict[str, Any] = {
                    "model_name": target_model,
                    "generation_config": generation_config,
                }
                if kwargs.get("system_prompt"):
                    model_kwargs["system_instruction"] = str(kwargs["system_prompt"])
                m = legacy_genai.GenerativeModel(**model_kwargs)
                resp = m.generate_content([prompt])
                break
            except Exception as e:
                cur_tok = gen_config.get("max_output_tokens", eff_tokens)
                adapted = _extract_server_max_tokens_from_error(str(e), cur_tok)
                if adapted and adapted < cur_tok:
                    MODEL_MAX_OUTPUT_TOKENS[target_model.lower()] = adapted
                    gen_config["max_output_tokens"] = adapted
                    continue
                if "max_output_tokens" in gen_config and "token" in str(e).lower():
                    gen_config.pop("max_output_tokens", None)
                    continue
                raise
        text = resp.text if hasattr(resp, "text") else str(resp)

    provider_tokens = _estimate_provider_tokens(prompt) + _estimate_provider_tokens(text)
    return {"text": text, "model": target_model, "model_used": target_model, "provider_tokens": provider_tokens}


# =============================================================================
# MANAGER
# =============================================================================
class LLMManager:
    """Multi-provider BYOK LLM router with single-key complex/normal tiered routing."""

    def __init__(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        complex_model: Optional[str] = None,
        fast_model: Optional[str] = None,
    ):
        self._pool = ThreadPoolExecutor(max_workers=32)
        self._lock = threading.Lock()
        self._preferred_provider: Optional[str] = None
        self._api_key_overrides: Dict[str, str] = {}
        self._complex_model_override: Optional[str] = None
        self._fast_model_override: Optional[str] = None
        self.provider: str = "none"
        self.model_name: str = "unknown"
        self.complex_model: str = "unknown"
        self.fast_model: str = "unknown"
        self.reconfigure(
            provider=provider,
            api_key=api_key,
            complex_model=complex_model,
            fast_model=fast_model,
            sync_globals=False,
        )

    def _sync_active_state(self) -> None:
        active = get_active_provider(
            preferred_provider=self._preferred_provider,
            overrides=self._api_key_overrides,
        )
        self.provider = active
        if active == "none":
            self.complex_model = self._complex_model_override or os.getenv("SVEL_COMPLEX_MODEL") or os.getenv("SVEL_MODEL") or "unknown"
            self.fast_model = self._fast_model_override or os.getenv("SVEL_FAST_MODEL") or "unknown"
            self.model_name = self.complex_model if self.complex_model != "unknown" else "unknown"
        else:
            self.complex_model = get_tier_model(
                active, "complex", self._complex_model_override, self._fast_model_override
            )
            self.fast_model = get_tier_model(
                active, "normal", self._complex_model_override, self._fast_model_override
            )
            self.model_name = self.complex_model

    def reconfigure(
        self,
        provider: Optional[str] = None,
        api_key: Optional[str] = None,
        complex_model: Optional[str] = None,
        fast_model: Optional[str] = None,
        normal_model: Optional[str] = None,
        sync_globals: bool = True,
    ) -> "LLMManager":
        """Reconfigure active provider, API key, and complex/fast model overrides at runtime."""
        with self._lock:
            norm = normalize_provider_name(provider) if provider is not None else None
            if provider is not None and not norm:
                raise ValueError(f"Unsupported provider '{provider}'. Supported: {', '.join(SUPPORTED_PROVIDERS)}")
            if norm:
                self._preferred_provider = norm
                if sync_globals:
                    os.environ["SVEL_PRIMARY_PROVIDER"] = norm

            if api_key is not None:
                target_p = norm or self._preferred_provider or get_active_provider(overrides=self._api_key_overrides)
                if target_p == "none" or not target_p:
                    raise ValueError("Cannot apply api_key without specifying a provider")
                clean_key = api_key.strip()
                if clean_key:
                    self._api_key_overrides[target_p] = clean_key
                    if sync_globals:
                        os.environ[PROVIDER_ENV_VARS[target_p][0]] = clean_key
                else:
                    self._api_key_overrides.pop(target_p, None)
                    if sync_globals:
                        for env_name in PROVIDER_ENV_VARS[target_p]:
                            os.environ.pop(env_name, None)

            eff_fast = fast_model if fast_model is not None else normal_model
            if complex_model is not None:
                c_val = complex_model.strip()
                self._complex_model_override = c_val or None
                if sync_globals:
                    if c_val:
                        os.environ["SVEL_COMPLEX_MODEL"] = c_val
                    else:
                        os.environ.pop("SVEL_COMPLEX_MODEL", None)

            if eff_fast is not None:
                f_val = eff_fast.strip()
                self._fast_model_override = f_val or None
                if sync_globals:
                    if f_val:
                        os.environ["SVEL_FAST_MODEL"] = f_val
                    else:
                        os.environ.pop("SVEL_FAST_MODEL", None)

            if sync_globals:
                _refresh_clients()
                _rebuild_model_config(
                    provider=self._preferred_provider,
                    complex_override=self._complex_model_override,
                    fast_override=self._fast_model_override,
                )
                _refresh_module_constants()

            self._sync_active_state()
        return self

    @property
    def model(self) -> str:
        return self.model_name

    def get_model(self, task: str = "deep_synthesis") -> str:
        """Return the resolved model for `task` under this manager's active provider & tier settings."""
        self._sync_active_state()
        if self.provider == "none":
            return get_model(task)
        return self.complex_model if get_task_tier(task) == "complex" else self.fast_model

    def health(self) -> Dict[str, Any]:
        """Report 'ok' ONLY when >=1 provider has both a valid key and an available client SDK."""
        self._sync_active_state()
        providers_status: Dict[str, str] = {}
        available: List[str] = []
        for p in SUPPORTED_PROVIDERS:
            has_key = bool(get_provider_key(p, overrides=self._api_key_overrides))
            has_sdk = _sdk_available(p)
            if has_key and has_sdk:
                providers_status[p] = "ok"
                available.append(p)
            elif has_key and not has_sdk:
                providers_status[p] = "sdk_missing"
            else:
                providers_status[p] = "not_configured"

        is_ok = len(available) > 0
        return {
            "status": "ok" if is_ok else "degraded",
            "configured": is_ok,
            "primary_provider": self.provider if is_ok else "none",
            "active_model": self.model_name if is_ok else "none",
            "complex_model": self.complex_model if is_ok else "none",
            "fast_model": self.fast_model if is_ok else "none",
            "available_providers": available,
            "providers": providers_status,
        }

    def _get_tier_model_for_provider(self, provider: str, tier: str) -> str:
        use_overrides = provider == self.provider
        return get_tier_model(
            provider,
            tier,
            self._complex_model_override if use_overrides else None,
            self._fast_model_override if use_overrides else None,
        )

    def _candidate_models_for_provider(
        self,
        provider: str,
        explicit_model: Optional[str],
        tier: str,
    ) -> List[str]:
        if explicit_model and _model_belongs_to_provider(explicit_model, provider):
            primary = normalize_anthropic_model_id(explicit_model) if provider == "anthropic" else explicit_model
        else:
            primary = self._get_tier_model_for_provider(provider, tier)

        candidates = [primary]
        env_single = os.getenv("SVEL_MODEL", "").strip()
        if env_single and _model_belongs_to_provider(env_single, provider):
            norm_env = normalize_anthropic_model_id(env_single) if provider == "anthropic" else env_single
            if norm_env not in candidates:
                candidates.append(norm_env)

        for fb in PROVIDER_DEFAULT_MODELS.get(provider, {}).get("fallbacks", []):
            if fb not in candidates:
                candidates.append(fb)
        return candidates

    def run(
        self,
        prompt: str,
        use_cache: bool = True,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_tokens_override: Optional[int] = None,
        model: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        start = time.time()
        self._sync_active_state()

        task_hint = kwargs.get("task")
        explicit_model = model or kwargs.get("model")
        if explicit_model in ("unknown", "none", "auto"):
            explicit_model = None

        tier = _infer_model_tier(explicit_model, task_hint=task_hint)
        primary_provider = resolve_provider(
            explicit_model or "",
            preferred_provider=self._preferred_provider,
            overrides=self._api_key_overrides,
        )
        effective_model_hint = explicit_model or (
            self._get_tier_model_for_provider(primary_provider, tier)
            if primary_provider != "none"
            else "unknown"
        )

        eff_max_tokens = resolve_dynamic_token_budget(
            prompt=prompt,
            model=effective_model_hint,
            requested_tokens=max_tokens,
            override_tokens=max_tokens_override,
            task_hint=task_hint,
        )
        eff_temp = None if is_reasoning_model(effective_model_hint) else temperature

        cache = get_response_cache()
        messages = [{"role": "user", "content": prompt}]
        cache_model_key = f"{primary_provider}:{effective_model_hint}"
        if use_cache:
            cached = cache.get(cache_model_key, messages, eff_temp)
            if cached:
                return {
                    "text": cached,
                    "model_used": effective_model_hint,
                    "provider": primary_provider,
                    "tier": tier,
                    "cached": True,
                    "elapsed": time.time() - start,
                }

        provider_order: List[str] = []
        if is_provider_configured(primary_provider, overrides=self._api_key_overrides):
            provider_order.append(primary_provider)
        for cand_p in get_configured_providers(overrides=self._api_key_overrides):
            if cand_p not in provider_order:
                provider_order.append(cand_p)

        if not provider_order:
            return {
                "error": "No LLM provider API key is configured. Set NVIDIA_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY/GOOGLE_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY.",
                "elapsed": time.time() - start,
            }

        last_err: Any = None
        for provider in provider_order:
            api_key_ov = self._api_key_overrides.get(provider)
            call_kwargs = dict(kwargs)
            call_kwargs.pop("model", None)
            if api_key_ov:
                call_kwargs["api_key"] = api_key_ov

            candidates = self._candidate_models_for_provider(provider, explicit_model, tier)
            for cand_model in candidates:
                cand_temp = None if is_reasoning_model(cand_model) else temperature
                try:
                    if provider == "nvidia":
                        out = _call_nvidia(
                            prompt,
                            model=cand_model,
                            max_tokens=eff_max_tokens,
                            temperature=cand_temp,
                            **call_kwargs,
                        )
                    elif provider == "anthropic":
                        out = _call_anthropic(
                            prompt,
                            max_tokens=eff_max_tokens,
                            temperature=cand_temp,
                            model=cand_model,
                            **call_kwargs,
                        )
                    elif provider == "gemini":
                        out = _call_gemini(
                            prompt,
                            max_tokens=eff_max_tokens,
                            temperature=cand_temp,
                            model=cand_model,
                            **call_kwargs,
                        )
                    elif provider == "openrouter":
                        out = _call_openrouter(
                            prompt,
                            model=cand_model,
                            max_tokens=eff_max_tokens,
                            temperature=cand_temp,
                            **call_kwargs,
                        )
                    else:
                        out = _call_openai(
                            prompt,
                            model=cand_model,
                            max_tokens=eff_max_tokens,
                            temperature=cand_temp,
                            **call_kwargs,
                        )

                    if isinstance(out, dict) and out.get("text") and not out.get("error"):
                        if use_cache:
                            cache.set(cache_model_key, messages, eff_temp, out["text"])
                        out["elapsed"] = time.time() - start
                        out["provider"] = provider
                        out["tier"] = tier
                        out.setdefault("model_used", out.get("model", cand_model))
                        return out

                    err_msg = out.get("error") if isinstance(out, dict) else "Empty response"
                    last_err = err_msg
                    if err_msg and any(m in str(err_msg).lower() for m in _MODEL_NOT_FOUND_MARKERS):
                        logger.warning(f"Model {cand_model} unavailable on {provider}; falling back to next preset.")
                        continue
                    break
                except Exception as e:
                    last_err = e
                    if _is_model_not_found_error(e):
                        logger.warning(f"Model {cand_model} returned 404/invalid on {provider}; trying fallback model.")
                        continue
                    break

        return {"error": str(last_err), "trace": traceback.format_exc(), "elapsed": time.time() - start}

    def run_sync(self, *args, **kwargs) -> Dict[str, Any]:
        return self.run(*args, **kwargs)

    async def run_async(self, prompt: str, **kwargs) -> Dict[str, Any]:
        return await asyncio.to_thread(self.run, prompt=prompt, **kwargs)

    def run_structured(self, prompt: str, response_model: Any, model: Optional[str] = None, **kwargs) -> Any:
        """
        Execute LLM call with guaranteed structured output adhering to a Pydantic model.
        Leverages native provider schema enforcement or JSON extraction + Pydantic validation.
        """
        self._sync_active_state()
        target_model = model or kwargs.get("model") or self.get_model("code_generation")
        provider = resolve_provider(
            target_model,
            preferred_provider=self._preferred_provider,
            overrides=self._api_key_overrides,
        )

        schema_json = ""
        try:
            if hasattr(response_model, "model_json_schema"):
                schema_json = json.dumps(response_model.model_json_schema(), indent=2)
            elif hasattr(response_model, "schema"):
                schema_json = json.dumps(response_model.schema(), indent=2)
        except Exception:
            pass

        structured_prompt = prompt
        if schema_json and "JSON" not in prompt:
            structured_prompt = f"{prompt}\n\nRespond strictly with a JSON object conforming to this schema:\n{schema_json}"

        if provider == "openai" and openai_client and hasattr(openai_client, "beta"):
            try:
                eff_temp = None if is_reasoning_model(target_model) else kwargs.get("temperature", 0.2)
                params = {
                    "model": target_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "response_format": response_model,
                }
                if eff_temp is not None:
                    params["temperature"] = eff_temp
                completion = openai_client.beta.chat.completions.parse(**params)
                if completion.choices and completion.choices[0].message.parsed:
                    return completion.choices[0].message.parsed
            except Exception as e:
                logger.warning(f"OpenAI beta.parse fallback: {e}")

        raw_res = self.run(prompt=structured_prompt, model=target_model, **kwargs)
        raw_text = raw_res.get("text", "") if isinstance(raw_res, dict) else str(raw_res)

        cleaned = raw_text.strip()
        if "```json" in cleaned:
            cleaned = cleaned.split("```json")[1].split("```")[0].strip()
        elif "```" in cleaned:
            cleaned = cleaned.split("```")[1].split("```")[0].strip()

        if hasattr(response_model, "model_validate_json"):
            return response_model.model_validate_json(cleaned)
        if hasattr(response_model, "parse_raw"):
            return response_model.parse_raw(cleaned)
        if hasattr(response_model, "model_validate"):
            return response_model.model_validate(json.loads(cleaned))
        return json.loads(cleaned)

    async def run_structured_async(self, prompt: str, response_model: Any, **kwargs) -> Any:
        return await asyncio.to_thread(self.run_structured, prompt=prompt, response_model=response_model, **kwargs)

    async def stream_async(self, prompt: str, **kwargs):
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(self._pool, lambda: self.run(prompt=prompt, **kwargs))
            if result.get("thinking"):
                yield {"type": "thinking", "content": result["thinking"]}
            yield {"type": "text", "content": result.get("text", "")}
        except Exception as e:
            yield {"type": "error", "content": str(e)}


_SINGLETON_LLM = None
_SINGLETON_LOCK = threading.Lock()


def get_llm_manager() -> LLMManager:
    global _SINGLETON_LLM
    if _SINGLETON_LLM is None:
        with _SINGLETON_LOCK:
            if _SINGLETON_LLM is None:
                _SINGLETON_LLM = LLMManager()
    return _SINGLETON_LLM


llm_manager = get_llm_manager()


def configure_runtime(
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    complex_model: Optional[str] = None,
    fast_model: Optional[str] = None,
    normal_model: Optional[str] = None,
    *,
    env_overrides: Optional[Dict[str, str]] = None,
    reload_env_files: bool = False,
) -> LLMManager:
    """
    Configure SVEL's runtime LLM provider, API key, and complex/fast model overrides in-place.
    Updates environment variables (if provided), refreshes clients, and reconfigures `llm_manager`.
    """
    if reload_env_files:
        _load_env_files()
    if env_overrides:
        for k, v in env_overrides.items():
            if v is None or v == "":
                os.environ.pop(k, None)
            else:
                os.environ[k] = str(v)

    mgr = get_llm_manager()
    return mgr.reconfigure(
        provider=provider,
        api_key=api_key,
        complex_model=complex_model,
        fast_model=fast_model,
        normal_model=normal_model,
        sync_globals=True,
    )


def run_llm(prompt: str, **kwargs) -> Any:
    out = llm_manager.run(prompt=prompt, **kwargs)
    if isinstance(out, dict):
        if kwargs.get("return_full_object") or "error" in out:
            return out
        return out.get("text", "")
    return str(out)


async def run_llm_async(prompt: str, **kwargs) -> Dict[str, Any]:
    return await llm_manager.run_async(prompt=prompt, **kwargs)


def run_structured(prompt: str, response_model: Any, **kwargs) -> Any:
    return llm_manager.run_structured(prompt, response_model, **kwargs)


async def run_structured_async(prompt: str, response_model: Any, **kwargs) -> Any:
    return await llm_manager.run_structured_async(prompt, response_model, **kwargs)


def run_llm_stream(prompt: str, **kwargs) -> Generator[str, None, None]:
    gen = llm_manager.stream_async(prompt=prompt, **kwargs)
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            def _collect():
                new_loop = asyncio.new_event_loop()
                try:
                    items = []
                    while True:
                        try:
                            chunk = new_loop.run_until_complete(anext(gen))
                            if isinstance(chunk, dict) and chunk.get("type") == "text":
                                items.append(chunk["content"])
                        except StopAsyncIteration:
                            break
                    return items
                finally:
                    new_loop.close()

            for item in pool.submit(_collect).result():
                yield item
    else:
        own_loop = asyncio.new_event_loop()
        try:
            while True:
                try:
                    chunk = own_loop.run_until_complete(anext(gen))
                    if isinstance(chunk, dict) and chunk.get("type") == "text":
                        yield chunk["content"]
                except StopAsyncIteration:
                    break
        finally:
            own_loop.close()


def run_with_fallback(task: str, prompt: str, **kwargs) -> dict:
    primary, fallback = get_model_with_fallback(task)
    temperature = kwargs.pop("temperature", 0.2)
    cache = get_response_cache()
    cached = cache.get(primary, [{"role": "user", "content": prompt}], temperature)
    if cached:
        return {"text": cached, "model_used": primary, "fallback_used": False, "cached": True}

    candidates = [primary, fallback] if primary != fallback else [primary]
    errors = []

    for model in candidates:
        try:
            res = llm_manager.run(prompt, model=model, task=task, temperature=temperature, **kwargs)
            if "error" not in res and res.get("text"):
                cache.set(primary, [{"role": "user", "content": prompt}], temperature, res["text"])
                return {
                    "text": res["text"],
                    "model_used": res.get("model_used", model),
                    "fallback_used": res.get("model_used", model) != primary,
                    "cached": False,
                    "raw": res,
                }
            errors.append(res.get("error", "Empty response"))
        except Exception as e:
            errors.append(str(e))

    raise GlobalQuotaExceededError(f"All providers failed. Errors: {errors}")
