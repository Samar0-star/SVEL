"""
SVEL — Scientific Verification Engine Layer CLI & Runtime Package.

Provides the interactive developer/scientist CLI (`svel`), first-run BYOK
onboarding wizard, smart tiered model routing configuration, deterministic
zero-token verification (`svel verify`, `svel doctor`), and live orchestration
via `backend.orchestration.deep_research_orchestrator.DeepResearchOrchestrator`.
"""

from __future__ import annotations

__version__ = "1.0.0"

from svel.onboarding import (
    PROVIDER_SPECS,
    detect_configured_providers,
    has_configured_api_key,
    load_svel_env,
    mask_secret,
    run_onboarding,
)


def main(argv=None) -> int:
    """Lazy entry point to avoid heavy backend imports at package import time."""
    from svel.cli import main as _cli_main

    return _cli_main(argv)


__all__ = [
    "__version__",
    "PROVIDER_SPECS",
    "detect_configured_providers",
    "has_configured_api_key",
    "load_svel_env",
    "main",
    "mask_secret",
    "run_onboarding",
]
