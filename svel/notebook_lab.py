"""
SVEL Agent Experiment Notebook Lab & Skill/Template Importer
============================================================
Lets autonomous agents and external developer/science scripts:
1. Import domain-specific skills (`backend/skills/*/SKILL.md` + scripts/references)
2. Import domain-matched Ph.D. experiment templates (`backend/experiments/template_registry.py`)
3. Author, execute, and falsify live experiments inside valid `nbformat 4.5` Jupyter
   notebooks (`.ipynb`) via SVEL's `CleanroomExecutionCage` and `FalsificationEngine`.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from backend.core.skill_injector import (
    Skill,
    get_expert_system,
    is_skill_blocked_for_domain,
)
from backend.experiments.template_registry import get_template_registry
from backend.experiments.templates.base import TemplateBase, TemplateCustomizationParams
from backend.sandbox.ast_inspector import ASTSafetyViolation
from backend.sandbox.execution_cage import CleanroomExecutionCage, SandboxResult

logger = logging.getLogger("svel.notebook_lab")

_GROUNDING_RE = re.compile(r"GROUNDING_DATA\s*:\s*(\{.*\})")


def _normalize_lines(text: str) -> List[str]:
    """Split text into nbformat 4.5 source lines preserving newlines."""
    if not text:
        return []
    lines = text.split("\n")
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines[-1] or len(lines) == 1 else [])


def _sanitize_notebook_id(raw: str, prefix: str = "svel") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_")
    return f"{prefix}_{cleaned}" if cleaned else prefix


@dataclass
class SkillBundle:
    """Structured domain skill imported for an agent experiment session."""

    name: str
    domain: str
    description: str
    instructions: str
    code_examples: List[str] = field(default_factory=list)
    scripts: Dict[str, str] = field(default_factory=dict)
    references: Dict[str, str] = field(default_factory=dict)
    folder_path: str = ""

    def to_dict(self) -> Dict[str, Any]:
        rel_folder = self.folder_path
        if rel_folder and "backend/skills/" in rel_folder:
            rel_folder = "backend/skills/" + rel_folder.split("backend/skills/", 1)[1]
        return {
            "name": self.name,
            "domain": self.domain,
            "description": self.description,
            "code_examples_count": len(self.code_examples),
            "scripts": sorted(self.scripts.keys()),
            "references": sorted(self.references.keys()),
            "folder_path": rel_folder,
        }

    def to_prompt_context(self, max_chars: int = 1600, max_examples: int = 2) -> str:
        """Render concise, high-signal instructions and snippets for an agent prompt."""
        body = (self.instructions or "").strip()
        if len(body) > max_chars:
            body = body[:max_chars].rstrip() + "\n... [truncated]"
        parts = [f"### SKILL: {self.name} (domain: {self.domain})\nDescription: {self.description}\n{body}"]
        if self.code_examples:
            for idx, snippet in enumerate(self.code_examples[:max_examples], 1):
                parts.append(f"Example #{idx}:\n```python\n{snippet[:700]}\n```")
        if self.scripts:
            parts.append("Available helper scripts: " + ", ".join(sorted(self.scripts.keys())[:8]))
        return "\n\n".join(parts)


@dataclass
class TemplateBundle:
    """Structured experiment template & protocol imported for hypothesis falsification."""

    name: str
    title: str
    domain: str
    description: str
    suitable_for: List[str] = field(default_factory=list)
    requirements: List[str] = field(default_factory=list)
    rigor_score: float = 0.8
    steps: List[Dict[str, Any]] = field(default_factory=list)
    statistical_tests: List[Dict[str, Any]] = field(default_factory=list)
    falsification_criteria: List[str] = field(default_factory=list)
    protocol_id: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "domain": self.domain,
            "description": self.description,
            "suitable_for": list(self.suitable_for),
            "requirements": list(self.requirements),
            "rigor_score": float(self.rigor_score),
            "steps": list(self.steps),
            "statistical_tests": list(self.statistical_tests),
            "falsification_criteria": list(self.falsification_criteria),
            "protocol_id": self.protocol_id,
        }

    def to_prompt_context(self) -> str:
        """Format template steps, statistical tests, and falsification gates for agents."""
        step_lines = [
            f"  {idx}. {s.get('name', 'Step')}: {s.get('description', '')}"
            for idx, s in enumerate(self.steps[:8], 1)
        ]
        test_lines = [
            f"  - {t.get('name', t.get('test_type', 'stat_test'))} (alpha={t.get('alpha', 0.05)})"
            for t in self.statistical_tests[:5]
        ]
        lines = [
            f"### EXPERIMENT TEMPLATE: {self.name} — {self.title} (domain: {self.domain}, rigor={self.rigor_score:.2f})",
            f"Summary: {self.description[:400]}",
        ]
        if step_lines:
            lines.append("Protocol Steps:\n" + "\n".join(step_lines))
        if test_lines:
            lines.append("Statistical Tests:\n" + "\n".join(test_lines))
        if self.falsification_criteria:
            lines.append("Falsification Criteria:\n" + "\n".join(f"  - {c}" for c in self.falsification_criteria[:4]))
        return "\n".join(lines)


def _skill_to_bundle(skill: Skill) -> SkillBundle:
    return SkillBundle(
        name=skill.name,
        domain=skill.domain,
        description=skill.description,
        instructions=skill.content,
        code_examples=list(skill.code_examples or []),
        scripts=dict(skill.scripts or {}),
        references=dict(skill.reference_materials or {}),
        folder_path=str(skill.folder_path),
    )


def list_available_skills(domain: Optional[str] = None) -> List[Dict[str, str]]:
    """Return sorted skill metadata from SVEL's skill repository, optionally filtered by domain."""
    expert = get_expert_system()
    rows: List[Dict[str, str]] = []
    for name in sorted(expert.skills_cache.keys()):
        skill = expert.skills_cache[name]
        if domain and domain.lower().strip() not in ("", "all", "general"):
            if is_skill_blocked_for_domain(name, domain):
                continue
        rows.append({
            "name": skill.name,
            "domain": skill.domain,
            "tier": skill.tier,
            "description": skill.description,
        })
    return rows


def import_domain_skills(
    query: str = "",
    domain: str = "general",
    skill_names: Optional[List[str]] = None,
    max_skills: int = 3,
) -> List[SkillBundle]:
    """
    Import domain-specific scientific skills (`SKILL.md`, code examples, and scripts).

    Priority:
    1. Explicit `skill_names` requested by an agent (subject to domain safety gate).
    2. Domain keyword + density search via `get_expert_system().search_skills(...)`.
    3. Curated domain bundle fallback (`DOMAIN_BUNDLES`) when the query is brief.
    """
    expert = get_expert_system()
    selected: List[Skill] = []
    norm_domain = (domain or "general").strip().lower()

    if skill_names:
        for raw_name in skill_names:
            name = raw_name.strip().lower()
            skill = expert.get_skill_by_name(name)
            if skill and not is_skill_blocked_for_domain(skill.name, norm_domain):
                if skill not in selected:
                    selected.append(skill)

    if len(selected) < max_skills and query:
        for s in expert.search_skills(query, top_k=max_skills * 2, domain=norm_domain):
            if s not in selected:
                selected.append(s)
            if len(selected) >= max_skills:
                break

    if len(selected) < max_skills:
        bundle_keys = expert.DOMAIN_BUNDLES.get(norm_domain, [])
        for s_name in bundle_keys:
            skill = expert.get_skill_by_name(s_name)
            if skill and skill not in selected and not is_skill_blocked_for_domain(skill.name, norm_domain):
                selected.append(skill)
            if len(selected) >= max_skills:
                break

    if not selected:
        # Universal scientific rigor defaults guaranteed present in backend/skills
        for fallback_name in ("statistical-analysis", "hypothesis-generation", "scientific-critical-thinking"):
            skill = expert.get_skill_by_name(fallback_name)
            if skill and skill not in selected:
                selected.append(skill)
            if len(selected) >= max_skills:
                break

    return [_skill_to_bundle(s) for s in selected[:max_skills]]


def list_available_templates(domain: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return metadata for registered experiment templates, optionally filtered by domain."""
    registry = get_template_registry()
    norm_domain = (domain or "").strip().lower()
    rows: List[Dict[str, Any]] = []
    for name in sorted(registry.list_templates()):
        tmpl = registry.get_template(name)
        if tmpl is None:
            continue
        if norm_domain and norm_domain not in ("all", "general"):
            if tmpl.domain.lower() != norm_domain:
                continue
        rows.append({
            "name": tmpl.name,
            "title": tmpl.title,
            "domain": tmpl.domain,
            "rigor_score": float(getattr(tmpl, "rigor_score", 0.8)),
            "suitable_for": list(getattr(tmpl, "suitable_for", [])),
        })
    return rows


def _extract_protocol_summary(template: TemplateBase, query: str, hypothesis_id: str) -> TemplateBundle:
    """Safely instantiate an `ExperimentProtocol` from any `TemplateBase`."""
    steps_out: List[Dict[str, Any]] = []
    tests_out: List[Dict[str, Any]] = []
    criteria_out: List[str] = []
    protocol_id = ""
    try:
        params = TemplateCustomizationParams(
            hypothesis=query or template.title,
            hypothesis_id=hypothesis_id,
        )
        protocol = template.generate_protocol(params)
        protocol_id = str(getattr(protocol, "id", ""))
        for step in getattr(protocol, "steps", []) or []:
            steps_out.append({
                "name": getattr(step, "name", getattr(step, "title", "Step")),
                "description": getattr(step, "description", ""),
                "tools": list(getattr(step, "tools", []) or []),
            })
        for test in getattr(protocol, "statistical_tests", []) or []:
            if isinstance(test, dict):
                tests_out.append(test)
            else:
                tests_out.append({
                    "name": getattr(test, "name", getattr(test, "test_type", "test")),
                    "alpha": getattr(test, "alpha", 0.05),
                    "description": getattr(test, "description", ""),
                })
        raw_crit = getattr(protocol, "falsification_criteria", None) or getattr(protocol, "validation_checks", [])
        if isinstance(raw_crit, str):
            criteria_out = [raw_crit]
        elif isinstance(raw_crit, list):
            criteria_out = [str(c.description if hasattr(c, "description") else c) for c in raw_crit]
    except Exception as exc:
        logger.debug(f"Protocol extraction fallback for {template.name}: {exc}")

    return TemplateBundle(
        name=template.name,
        title=template.title,
        domain=template.domain,
        description=template.description,
        suitable_for=list(getattr(template, "suitable_for", []) or []),
        requirements=list(getattr(template, "requirements", []) or []),
        rigor_score=float(getattr(template, "rigor_score", 0.8)),
        steps=steps_out,
        statistical_tests=tests_out,
        falsification_criteria=criteria_out,
        protocol_id=protocol_id,
    )


def import_experiment_template(
    query: str,
    domain: str = "general",
    template_name: Optional[str] = None,
    use_llm: bool = False,
    hypothesis_id: str = "H-01",
) -> Optional[TemplateBundle]:
    """
    Import a registered domain experiment template and generate its protocol specification.
    """
    registry = get_template_registry()
    selected: Optional[TemplateBase] = None

    if template_name:
        selected = registry.get_template(template_name.strip())

    if selected is None:
        selected = registry.find_best_template(
            hypothesis=query,
            domain=domain if domain and domain != "general" else None,
            use_llm=use_llm,
        )

    if selected is None:
        # Domain-specific or general statistical fallback from registered templates
        norm_dom = (domain or "").strip().lower()
        for t_name in registry.list_templates():
            cand = registry.get_template(t_name)
            if cand and norm_dom and cand.domain.lower() == norm_dom:
                selected = cand
                break
        if selected is None:
            for fallback in ("regression_analysis", "correlation_analysis", "t_test_comparison"):
                selected = registry.get_template(fallback)
                if selected is not None:
                    break

    if selected is None:
        return None
    return _extract_protocol_summary(selected, query=query, hypothesis_id=hypothesis_id)


def parse_grounding_data(stdout: str) -> Dict[str, Any]:
    """Extract the last `GROUNDING_DATA:{...}` JSON or Python dict emitted by an experiment cell."""
    last_payload: Dict[str, Any] = {}
    for match in _GROUNDING_RE.finditer(stdout or ""):
        raw = match.group(1)
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                last_payload = parsed
                continue
        except json.JSONDecodeError:
            pass
        try:
            parsed = ast.literal_eval(raw)
            if isinstance(parsed, dict):
                last_payload = parsed
        except (ValueError, SyntaxError):
            continue
    return last_payload


class NotebookExperimentBuilder:
    """
    Builds AND executes live `nbformat 4.5` Jupyter notebooks for autonomous agent
    experiments, skill imports, template bindings, and Popperian falsification.
    """

    NBFORMAT = 4
    NBFORMAT_MINOR = 5

    def __init__(
        self,
        title: str,
        domain: str = "general",
        mission_id: Optional[str] = None,
        timeout_seconds: int = 20,
        data_dir: Optional[str] = None,
    ):
        self.title = title
        self.domain = domain
        self.mission_id = mission_id or f"svel_nb_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
        self.data_dir = data_dir
        self.cage = CleanroomExecutionCage(timeout_seconds=timeout_seconds, data_dir=data_dir)
        self.imported_skills: List[SkillBundle] = []
        self.imported_template: Optional[TemplateBundle] = None
        self.execution_records: List[Dict[str, Any]] = []
        self.cells: List[Dict[str, Any]] = []

        self.add_markdown(
            f"# SVEL Agent Experiment Notebook: {title}\n\n"
            f"- **Mission ID**: `{self.mission_id}`\n"
            f"- **Domain**: `{self.domain}`\n"
            f"- **Created**: `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}`\n"
            f"- **Execution Cage**: `ASTSecurityInspector` + `CleanroomExecutionCage` (secret-stripped)"
        )

    def add_markdown(self, content: str, metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        cell = {
            "id": _sanitize_notebook_id(f"md_{len(self.cells) + 1}"),
            "cell_type": "markdown",
            "metadata": dict(metadata or {}),
            "source": _normalize_lines(content),
        }
        self.cells.append(cell)
        return cell

    def _build_stream_outputs(self, res: SandboxResult) -> List[Dict[str, Any]]:
        outputs: List[Dict[str, Any]] = []
        if res.stdout:
            outputs.append({
                "output_type": "stream",
                "name": "stdout",
                "text": _normalize_lines(res.stdout),
            })
        if res.stderr:
            outputs.append({
                "output_type": "stream",
                "name": "stderr",
                "text": _normalize_lines(res.stderr),
            })
        if not res.success and res.error and not res.stderr:
            outputs.append({
                "output_type": "error",
                "ename": "CleanroomExecutionError",
                "evalue": str(res.error),
                "traceback": [str(res.error)],
            })
        return outputs

    def add_skills_and_template_cells(
        self,
        skills: Optional[List[SkillBundle]] = None,
        template: Optional[TemplateBundle] = None,
        execute_setup: bool = True,
    ) -> Optional[SandboxResult]:
        """Document and bind imported domain skills & experiment template into the notebook."""
        self.imported_skills = list(skills or [])
        self.imported_template = template

        md_parts = ["## 1. Imported Domain Skills & Experiment Template"]
        if self.imported_skills:
            md_parts.append("### Domain-Specific Skills (`backend/skills/`)")
            for sk in self.imported_skills:
                md_parts.append(f"- **`{sk.name}`** (`{sk.domain}`): {sk.description}")
        if template:
            md_parts.append("\n### Experiment Template (`backend/experiments/template_registry.py`)")
            md_parts.append(f"- **`{template.name}`** — *{template.title}* (`rigor={template.rigor_score:.2f}`)")
            for idx, st in enumerate(template.steps[:6], 1):
                md_parts.append(f"  {idx}. **{st.get('name', 'Step')}**: {st.get('description', '')}")

        self.add_markdown("\n".join(md_parts), metadata={"tags": ["skills", "template"]})

        skill_names = [s.name for s in self.imported_skills]
        template_id = template.name if template else None
        setup_lines = [
            "# SVEL Reproducible Environment & Skill/Template Manifest",
            "import json, math, hashlib",
            "import numpy as np",
            "import scipy.stats as stats",
            "",
            f"IMPORTED_SKILLS = {json.dumps(skill_names)}",
            f"IMPORTED_TEMPLATE = {json.dumps(template_id)}",
            "np.random.seed(42)",
            "print(json.dumps({'skills_imported': IMPORTED_SKILLS, 'template': IMPORTED_TEMPLATE, 'seed': 42}))",
        ]
        setup_code = "\n".join(setup_lines)
        if execute_setup:
            return self.add_and_run_code_cell(setup_code, label="setup_manifest")
        self.cells.append({
            "id": _sanitize_notebook_id(f"code_{len(self.cells) + 1}"),
            "cell_type": "code",
            "execution_count": None,
            "metadata": {"label": "setup_manifest"},
            "outputs": [],
            "source": _normalize_lines(setup_code),
        })
        return None

    def add_and_run_code_cell(
        self,
        code: str,
        label: str = "experiment",
        session_id: Optional[str] = None,
    ) -> SandboxResult:
        """
        Validate a Python code cell via AST inspection, run it inside SVEL's secret-stripped
        `CleanroomExecutionCage`, and append the executed cell with captured outputs.
        """
        exec_count = sum(1 for c in self.cells if c.get("cell_type") == "code") + 1
        sid = session_id or f"{self.mission_id}_{label}_{exec_count}"

        try:
            res = self.cage.execute_experiment(code, session_id=sid)
        except ASTSafetyViolation as exc:
            res = SandboxResult(
                success=False,
                returncode=-1,
                session_id=sid,
                error=str(exc),
            )

        code_sha = hashlib.sha256(code.encode("utf-8")).hexdigest()[:16]
        grounding = parse_grounding_data(res.stdout) if res.success else {}

        cell = {
            "id": _sanitize_notebook_id(f"code_{exec_count}_{label}"),
            "cell_type": "code",
            "execution_count": exec_count,
            "metadata": {
                "label": label,
                "sha256": code_sha,
                "elapsed_seconds": round(float(res.elapsed_seconds), 4),
                "cleanroom_passed": bool(res.success),
            },
            "outputs": self._build_stream_outputs(res),
            "source": _normalize_lines(code),
        }
        self.cells.append(cell)

        self.execution_records.append({
            "label": label,
            "execution_count": exec_count,
            "code_sha256": code_sha,
            "success": bool(res.success),
            "elapsed_seconds": round(float(res.elapsed_seconds), 4),
            "stdout": res.stdout,
            "error": res.error,
            "grounding_data": grounding,
        })
        return res

    async def add_and_run_falsification_cell(
        self,
        hypothesis_statement: str,
        grounding_data: Optional[Dict[str, Any]] = None,
        original_effect: Optional[float] = None,
        original_p: Optional[float] = None,
        experiment_id: Optional[str] = None,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Execute SVEL's `FalsificationEngine` battery (`run_falsification_gate`) over the
        latest experiment's arrays and embed an executable audit cell + verdict in the notebook.
        """
        from backend.experiments.kernels.falsification_engine import run_falsification_gate

        merged_grounding: Dict[str, Any] = dict(grounding_data or {})
        if not merged_grounding:
            for rec in reversed(self.execution_records):
                if rec.get("grounding_data"):
                    merged_grounding = dict(rec["grounding_data"])
                    break

        eff = float(original_effect if original_effect is not None else merged_grounding.get("effect_size", merged_grounding.get("cohens_d", 0.0)))
        pval = float(original_p if original_p is not None else merged_grounding.get("p_value", merged_grounding.get("p_val", 0.05)))
        exp_tag = experiment_id or f"{self.mission_id}_FALSIFY"

        passed, report = await run_falsification_gate(
            grounding_data=merged_grounding,
            hypothesis_statement=hypothesis_statement,
            original_effect=eff,
            original_p=pval,
            experiment_id=exp_tag,
        )

        verdict = report.get("verdict") or ("SKIPPED" if report.get("status") == "skipped" else ("SURVIVES" if passed else "DESTROYED"))
        robustness = report.get("robustness_score", 0.0)

        self.add_markdown(
            f"### Popperian Falsification Audit (`{exp_tag}`)\n\n"
            f"- **Target Claim**: {hypothesis_statement}\n"
            f"- **Falsification Verdict**: `{verdict}` | **Passed Gate**: `{passed}` | **Robustness**: `{robustness}`",
            metadata={"tags": ["falsification"]},
        )

        # Embed compact reproducible verification snippet and run inside the cage
        summary_payload = {
            "experiment_id": exp_tag,
            "verdict": verdict,
            "passed_falsification": bool(passed),
            "robustness_score": robustness,
            "status": report.get("status", verdict),
        }
        audit_code = (
            "# Reproducible Falsification Verdict Snapshot\n"
            "import json\n"
            f"FALSIFICATION_REPORT = json.loads({json.dumps(json.dumps(summary_payload))})\n"
            "print('FALSIFICATION_VERDICT:', FALSIFICATION_REPORT['verdict'])\n"
            "print(json.dumps(FALSIFICATION_REPORT))"
        )
        self.add_and_run_code_cell(audit_code, label="falsification_verdict")
        return bool(passed), report

    def to_notebook_dict(self) -> Dict[str, Any]:
        """Return valid `nbformat 4.5` JSON dictionary."""
        return {
            "nbformat": self.NBFORMAT,
            "nbformat_minor": self.NBFORMAT_MINOR,
            "metadata": {
                "kernelspec": {
                    "display_name": "Python 3",
                    "language": "python",
                    "name": "python3",
                },
                "language_info": {
                    "name": "python",
                    "version": "3.9+",
                    "mimetype": "text/x-python",
                    "file_extension": ".py",
                },
                "svel": {
                    "mission_id": self.mission_id,
                    "title": self.title,
                    "domain": self.domain,
                    "skills": [s.to_dict() for s in self.imported_skills],
                    "template": self.imported_template.to_dict() if self.imported_template else None,
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                },
            },
            "cells": list(self.cells),
        }

    def save(self, output_path: str | Path) -> str:
        """Persist the executed experiment notebook to disk as UTF-8 `.ipynb` JSON."""
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_notebook_dict()
        target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return str(target)


__all__ = [
    "NotebookExperimentBuilder",
    "SkillBundle",
    "TemplateBundle",
    "import_domain_skills",
    "import_experiment_template",
    "list_available_skills",
    "list_available_templates",
    "parse_grounding_data",
]
