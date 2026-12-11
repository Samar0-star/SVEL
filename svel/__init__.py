"""
SVEL — Scientific Verification Engine Layer CLI & Runtime Package.

Provides the interactive developer/scientist CLI (`svel`), first-run BYOK
onboarding wizard, smart tiered model routing configuration, deterministic
zero-token verification (`svel verify`, `svel doctor`), focused multi-cycle
research/falsification (`FocusedResearchLoop`), and live Jupyter notebook
experiment authoring with skill & template imports (`NotebookExperimentBuilder`).
"""

from __future__ import annotations

from typing import Any

from svel.onboarding import (
    PROVIDER_SPECS,
    detect_configured_providers,
    has_configured_api_key,
    load_svel_env,
    mask_secret,
    run_onboarding,
)

__version__ = "1.0.0"

_LAZY_EXPORTS = {
    "FocusedLoopResult": ("backend.orchestration.focused_research_loop", "FocusedLoopResult"),
    "FocusedResearchLoop": ("backend.orchestration.focused_research_loop", "FocusedResearchLoop"),
    "LoopHypothesis": ("backend.orchestration.focused_research_loop", "LoopHypothesis"),
    "NotebookExperimentBuilder": ("svel.notebook_lab", "NotebookExperimentBuilder"),
    "SkillBundle": ("svel.notebook_lab", "SkillBundle"),
    "TemplateBundle": ("svel.notebook_lab", "TemplateBundle"),
    "import_domain_skills": ("svel.notebook_lab", "import_domain_skills"),
    "import_experiment_template": ("svel.notebook_lab", "import_experiment_template"),
    "list_available_skills": ("svel.notebook_lab", "list_available_skills"),
    "list_available_templates": ("svel.notebook_lab", "list_available_templates"),
}


def __getattr__(name: str) -> Any:
    """Resolve agent notebook & focused loop APIs lazily on first access."""
    if name in _LAZY_EXPORTS:
        import importlib

        mod_path, attr = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_path)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv=None) -> int:
    """Lazy entry point to avoid heavy backend imports at package import time."""
    from svel.cli import main as _cli_main

    return _cli_main(argv)


__all__ = [
    "__version__",
    "FocusedLoopResult",
    "FocusedResearchLoop",
    "LoopHypothesis",
    "NotebookExperimentBuilder",
    "PROVIDER_SPECS",
    "SkillBundle",
    "TemplateBundle",
    "detect_configured_providers",
    "has_configured_api_key",
    "import_domain_skills",
    "import_experiment_template",
    "list_available_skills",
    "list_available_templates",
    "load_svel_env",
    "main",
    "mask_secret",
    "run_onboarding",
]
