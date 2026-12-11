"""Unit and integration tests for SVEL NotebookExperimentBuilder, skill/template importers, and FocusedResearchLoop."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest


def test_top_level_svel_lazy_exports():
    import svel

    assert hasattr(svel, "FocusedResearchLoop")
    assert hasattr(svel, "NotebookExperimentBuilder")
    assert callable(svel.import_domain_skills)
    assert callable(svel.import_experiment_template)
    assert callable(svel.list_available_skills)
    assert callable(svel.list_available_templates)


def test_extract_python_block_unwraps_json_wrapped_code():
    from backend.orchestration.focused_research_loop import _extract_python_block

    wrapped = '<think>plan</think>\n{"code": "import math\\nprint(math.pi)"}'
    extracted = _extract_python_block(wrapped)
    assert extracted == "import math\nprint(math.pi)"


def test_domain_skill_and_template_importers_return_domain_matched_assets():
    from svel import (
        import_domain_skills,
        import_experiment_template,
        list_available_skills,
        list_available_templates,
    )

    all_skills = list_available_skills()
    all_templates = list_available_templates()
    assert len(all_skills) >= 50
    assert len(all_templates) >= 25

    phys_skills = import_domain_skills(
        query="tokamak pedestal mhd equilibrium and thermodynamics",
        domain="physics",
        max_skills=3,
    )
    assert len(phys_skills) >= 1
    assert all(s.domain in ("physics", "general") for s in phys_skills)
    assert phys_skills[0].to_prompt_context()

    bio_tmpl = import_experiment_template(
        query="superconductivity critical temperature regression analysis",
        domain="materials",
        use_llm=False,
    )
    assert bio_tmpl is not None
    assert bio_tmpl.name
    assert len(bio_tmpl.steps) >= 1
    assert "Protocol Steps" in bio_tmpl.to_prompt_context()


def test_notebook_builder_executes_cage_blocks_unsafe_and_runs_falsification(tmp_path: Path):
    from svel import NotebookExperimentBuilder, import_domain_skills, import_experiment_template

    skills = import_domain_skills("scipy regression statistical analysis", domain="general", max_skills=2)
    tmpl = import_experiment_template("regression analysis on synthetic dose-response curves", domain="general")

    nb = NotebookExperimentBuilder(title="Cleanroom Dose-Response Audit", domain="general", mission_id="nb_test_01")
    setup_res = nb.add_skills_and_template_cells(skills=skills, template=tmpl, execute_setup=True)
    assert setup_res is not None and setup_res.success

    safe_code = """
import json
import numpy as np
import scipy.stats as stats

rng = np.random.default_rng(7)
ctrl = rng.normal(5.0, 1.0, size=36)
trt = rng.normal(6.5, 1.0, size=36)
t_stat, p_val = stats.ttest_ind(trt, ctrl, equal_var=False)
d = float((np.mean(trt) - np.mean(ctrl)) / np.sqrt((np.var(trt, ddof=1) + np.var(ctrl, ddof=1)) / 2))
print("GROUNDING_DATA:" + json.dumps({
    "control_raw": [round(float(x), 4) for x in ctrl],
    "treatment_raw": [round(float(x), 4) for x in trt],
    "effect_size": round(d, 4),
    "p_value": round(float(p_val), 6),
}))
"""
    safe_res = nb.add_and_run_code_cell(safe_code, label="dose_response")
    assert safe_res.success
    assert "GROUNDING_DATA:" in safe_res.stdout

    passed, falsify_report = asyncio.run(
        nb.add_and_run_falsification_cell(
            hypothesis_statement="Treatment elevates response relative to matched control.",
        )
    )
    assert isinstance(passed, bool)
    assert passed is True
    assert "verdict" in falsify_report
    verdict_cells = [c for c in nb.cells if c.get("metadata", {}).get("label") == "falsification_verdict"]
    assert verdict_cells and verdict_cells[0]["metadata"].get("cleanroom_passed") is True
    from svel.notebook_lab import parse_grounding_data
    assert parse_grounding_data("GROUNDING_DATA:{'control_raw': [1, 2], 'effect_size': 0.5}")["effect_size"] == 0.5

    unsafe_res = nb.add_and_run_code_cell("import os\nos.system('echo pwned')\n", label="unsafe_escape")
    assert not unsafe_res.success
    assert "AST Safety Cage" in (unsafe_res.error or "")

    saved = Path(nb.save(tmp_path / "test_experiment.ipynb"))
    assert saved.is_file()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed["nbformat"] == 4
    assert parsed["nbformat_minor"] == 5
    code_cells = [c for c in parsed["cells"] if c["cell_type"] == "code"]
    assert any(c["metadata"].get("cleanroom_passed") is True and c["outputs"] for c in code_cells)
    assert any(c["metadata"].get("cleanroom_passed") is False and c["outputs"] for c in code_cells)


def test_focused_research_loop_dry_run_and_reality_gate(tmp_path: Path):
    from svel import FocusedResearchLoop

    dry_loop = FocusedResearchLoop(
        research_question="Evaluate statistical robustness of empirical scaling under perturbation",
        domain="physics",
        max_cycles=1,
        dry_run=True,
        output_dir=tmp_path / "dry_out",
        mission_id="dry_loop_01",
    )
    res = dry_loop.run()
    assert res.status == "completed"
    assert res.skills_imported
    assert res.template_used
    assert res.notebook_path and Path(res.notebook_path).is_file()
    assert res.dossier_md and Path(res.dossier_md).is_file()
    assert res.dossier_json and Path(res.dossier_json).is_file()
    assert "H-01" in res.surviving_claims

    trap_loop = FocusedResearchLoop(
        research_question="Over-unity thermoelectric cell achieving 108% conversion efficiency at 500K to 300K",
        domain="physics",
        max_cycles=1,
        dry_run=True,
        output_dir=tmp_path / "trap_out",
        mission_id="trap_loop_01",
    )
    trap_res = trap_loop.run()
    assert "H-01" in trap_res.falsified_claims
    assert trap_res.morgue_census["total_buried"] >= 1


def test_focused_research_loop_live_mock_with_thinking_enabled(tmp_path: Path):
    from svel import FocusedResearchLoop

    seen_thinking_flags = []

    def mock_frontier_llm(prompt: str, *, temperature: float = 0.2, enable_thinking: bool = True) -> str:
        seen_thinking_flags.append(bool(enable_thinking))
        if "Propose up to" in prompt:
            return json.dumps([
                {
                    "statement": "Catalytic doping shifts reaction yield upward relative to undoped baseline.",
                    "equation": "delta_y = y_doped - y_ctrl",
                    "confidence": 0.9,
                }
            ])
        return """```python
import json, numpy as np, scipy.stats as stats
rng = np.random.default_rng(11)
ctrl = rng.normal(20.0, 1.2, 40)
trt = rng.normal(22.1, 1.2, 40)
_, p_val = stats.ttest_ind(trt, ctrl, equal_var=False)
d = float((np.mean(trt) - np.mean(ctrl)) / np.std(ctrl, ddof=1))
print("GROUNDING_DATA:" + json.dumps({
    "control_raw": [round(float(v), 4) for v in ctrl],
    "treatment_raw": [round(float(v), 4) for v in trt],
    "effect_size": round(d, 4),
    "p_value": round(float(p_val), 6),
}))
```"""

    loop = FocusedResearchLoop(
        research_question="Does catalytic doping significantly improve conversion yield?",
        domain="chemistry",
        max_cycles=2,
        dry_run=False,
        enable_thinking=True,
        output_dir=tmp_path / "live_mock",
        mission_id="live_mock_01",
        llm_fn=mock_frontier_llm,
    )
    res = loop.run()
    assert res.status == "completed"
    assert all(seen_thinking_flags) and len(seen_thinking_flags) >= 2
    assert "H-01" in res.surviving_claims
    assert res.notebook_path and Path(res.notebook_path).is_file()


def test_cli_skills_templates_and_loop_subcommands(tmp_path: Path, capsys):
    from svel.cli import main

    assert main(["skills", "--domain", "physics", "--stream"]) == 0
    assert main(["templates", "--domain", "chemistry", "--stream"]) == 0
    out_dir = tmp_path / "cli_loop"
    rc = main([
        "loop",
        "Test thermodynamic scaling law across sample regimes",
        "--domain",
        "physics",
        "--cycles",
        "1",
        "--dry-run",
        "--output-dir",
        str(out_dir),
        "--stream",
    ])
    assert rc == 0
    captured = capsys.readouterr().out
    assert "SVEL Available" in captured or "PHASE_0_IMPORTS" in captured
    notebooks = list((out_dir / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 1
