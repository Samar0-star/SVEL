"""
SVEL Interactive & One-Shot Research CLI.

Provides a Gemini-CLI / Claude-Code style terminal experience for scientific
discovery and deterministic zero-token verification:
- Interactive REPL (`svel> `) with slash commands (`/help`, `/keys`, `/model`,
  `/status`, `/doctor`, `/verify`, `/exit`)
- First-run BYOK onboarding wizard (automatically invoked when no key is set or
  when `--setup` is passed)
- One-shot research campaigns (`svel "Investigate ..." --domain biology --hours 2.0 --cycles 4`)
- Zero-token verification (`svel verify ...`, `svel --verify-only ...`, `svel doctor`, `--dry-run`)
- Live wiring to `DeepResearchOrchestrator`, `jupyter_exporter`, and `epistemic_dossier`
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Ensure repository root (containing `backend/`) is importable from any working dir
_REPO_ROOT = Path(__file__).resolve().parent.parent
if (_REPO_ROOT / "backend").is_dir() and str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from svel.onboarding import (  # noqa: E402
    PROVIDER_SPECS,
    apply_runtime_config,
    detect_configured_providers,
    get_active_runtime_summary,
    get_provider_defaults,
    get_provider_spec,
    has_configured_api_key,
    load_svel_env,
    prompt_model_selection,
    run_onboarding,
)

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich import box

    HAS_RICH = True
except ImportError:
    Console = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    box = None  # type: ignore[assignment]
    HAS_RICH = False


@dataclass
class SessionState:
    """Tracks interactive CLI session defaults and most recent artifacts."""

    domain: str = "general"
    hours: float = 2.0
    cycles: int = 4
    workers: int = 4
    mode: str = "discovery"
    dry_run: bool = False
    last_notebook_path: Optional[str] = None
    last_dossier_md: Optional[str] = None
    last_dossier_json: Optional[str] = None
    last_mission_id: Optional[str] = None


def _make_console() -> Any:
    return Console() if HAS_RICH and Console is not None else None


def _configure_cli_logging(verbose: bool = False) -> None:
    """Suppress noisy module-import INFO logs in CLI views unless verbose is requested."""
    if verbose or os.environ.get("SVEL_VERBOSE", "").strip() in ("1", "true", "TRUE"):
        return
    logging.basicConfig(level=logging.ERROR)
    logging.getLogger().setLevel(logging.ERROR)
    for name in (
        "backend",
        "backend.core",
        "backend.graphs",
        "backend.discovery",
        "backend.orchestration",
        "faiss",
        "faiss.loader",
        "sentence_transformers",
        "httpx",
        "ultron",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


def _emit(console: Any, message: str, plain: Optional[str] = None) -> None:
    """Print to Rich console when available, otherwise plain stdout."""
    if console is not None:
        console.print(message)
    else:
        print(plain if plain is not None else message)


def _get_llm_health() -> Dict[str, Any]:
    """Query `backend.llm_manager` health without crashing if optional deps are missing."""
    try:
        from backend.llm_manager import get_llm_manager

        mgr = get_llm_manager()
        if hasattr(mgr, "health"):
            return mgr.health()
    except Exception as exc:
        return {"status": "unavailable", "error": str(exc), "providers": {}}
    return {"status": "unknown", "providers": {}}


def run_doctor(console: Any = None) -> int:
    """
    Execute zero-token system, package, backend, and provider diagnostics.

    Returns 0 when core verification & CLI components are operational.
    """
    load_svel_env()
    runtime = get_active_runtime_summary()
    health = _get_llm_health()

    deps = ("numpy", "scipy", "rich", "pydantic", "yaml", "openai", "anthropic", "dotenv")
    dep_status: List[Tuple[str, str]] = []
    for pkg in deps:
        mod_name = "yaml" if pkg == "yaml" else pkg
        try:
            importlib.import_module(mod_name)
            dep_status.append((pkg, "OK"))
        except ImportError:
            dep_status.append((pkg, "missing"))

    gates: List[Tuple[str, str]] = []
    gate_targets = (
        ("Reality Constraints", "backend.discovery.reality_constraints"),
        ("AST Sandbox Inspector", "backend.sandbox.ast_inspector"),
        ("Falsification Engine", "backend.experiments.kernels.falsification_engine"),
        ("Statistical Grounding", "backend.core.validation.statistical_grounding"),
        ("Deep Research Orchestrator", "backend.orchestration.deep_research_orchestrator"),
        ("Jupyter Exporter", "backend.tools.jupyter_exporter"),
    )
    core_ok = True
    for label, mod_path in gate_targets:
        try:
            importlib.import_module(mod_path)
            gates.append((label, "OK"))
        except Exception as exc:
            gates.append((label, f"ERROR: {exc}"))
            if label in ("Reality Constraints", "AST Sandbox Inspector"):
                core_ok = False

    data_dir = _REPO_ROOT / "data"
    reports_dir = Path.cwd() / "reports"
    reports_writable = True
    try:
        reports_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        reports_writable = False

    if console is not None and Table is not None and Panel is not None:
        table = Table(title="SVEL Doctor Diagnostics", box=box.ROUNDED, border_style="cyan")
        table.add_column("Component", style="bold white")
        table.add_column("Status", style="cyan")
        table.add_column("Details", style="dim")

        table.add_row("Python", "OK", sys.version.split()[0])
        table.add_row(
            "Active Provider",
            runtime["provider"],
            f"key={runtime['masked_key']} | complex={runtime['complex_model']} | normal={runtime['fast_model']}",
        )
        table.add_row(
            "LLMManager Health",
            str(health.get("status", "unknown")),
            json.dumps(health.get("providers", {})),
        )
        for pkg, st in dep_status:
            color = "green" if st == "OK" else "yellow"
            table.add_row(f"Package: {pkg}", f"[{color}]{st}[/]", "")
        for label, st in gates:
            color = "green" if st == "OK" else "red"
            table.add_row(f"Engine: {label}", f"[{color}]{st}[/]", "")
        table.add_row(
            "Data Vault",
            "OK" if data_dir.is_dir() else "not_found",
            str(data_dir),
        )
        table.add_row(
            "Reports Dir",
            "writable" if reports_writable else "read_only",
            str(reports_dir),
        )
        console.print(table)
    else:
        print("=== SVEL Doctor Diagnostics ===")
        print(f"Python: {sys.version.split()[0]}")
        print(
            f"Active Provider: {runtime['provider']} (key={runtime['masked_key']}, "
            f"complex={runtime['complex_model']}, normal={runtime['fast_model']})"
        )
        print(f"LLMManager Health: {health}")
        for pkg, st in dep_status:
            print(f"  Package {pkg}: {st}")
        for label, st in gates:
            print(f"  Engine {label}: {st}")
        print(f"  Data Vault ({data_dir}): {'OK' if data_dir.is_dir() else 'not_found'}")
        print(f"  Reports Dir ({reports_dir}): {'writable' if reports_writable else 'read_only'}")

    return 0 if core_ok else 1


async def _verify_claim_async(claim: str) -> Dict[str, Any]:
    """Evaluate a single scientific claim through SVEL's zero-token deterministic gates."""
    from backend.discovery.reality_constraints import (
        DerivationGate,
        check_reality_constraints,
    )

    t0 = time.perf_counter()
    ok_reality, ctype, reason = await check_reality_constraints(claim)
    if not ok_reality:
        return {
            "passed": False,
            "gate": f"RealityConstraint:{ctype.value if ctype else 'unknown'}",
            "diagnostic": reason or "Physical constraint violated",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    ok_num, num_reason = await DerivationGate.validate_number_claim(claim)
    if not ok_num:
        return {
            "passed": False,
            "gate": "DerivationGate",
            "diagnostic": num_reason,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    return {
        "passed": True,
        "gate": "Reality+Derivation",
        "diagnostic": "Passed deterministic reality and numeric derivation gates (0 LLM tokens).",
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _verify_file(target_path: Path) -> Tuple[int, Dict[str, Any]]:
    """Verify a `.py`, `.ipynb`, or text/claim file using zero-token deterministic gates."""
    suffix = target_path.suffix.lower()
    if suffix == ".py":
        from backend.sandbox.ast_inspector import inspect_code_safety

        code = target_path.read_text(encoding="utf-8", errors="replace")
        safe, violations = inspect_code_safety(code)
        return 0, {
            "mode": "ast_security",
            "path": str(target_path),
            "passed": bool(safe),
            "violations": violations,
        }

    if suffix == ".ipynb":
        from backend.sandbox.ast_inspector import inspect_code_safety

        nb = json.loads(target_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        all_violations: List[str] = []
        code_cells = 0
        for idx, cell in enumerate(cells):
            if cell.get("cell_type") == "code":
                code_cells += 1
                src = "".join(cell.get("source", []))
                safe, violations = inspect_code_safety(src)
                if not safe:
                    all_violations.extend([f"Cell {idx}: {v}" for v in violations])
        return 0, {
            "mode": "notebook_audit",
            "path": str(target_path),
            "cells_total": len(cells),
            "code_cells": code_cells,
            "passed": len(all_violations) == 0,
            "violations": all_violations,
        }

    text = target_path.read_text(encoding="utf-8", errors="replace").strip()
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    results = []
    for line in lines[:25]:
        res = asyncio.run(_verify_claim_async(line))
        res["claim"] = line[:120]
        results.append(res)
    return 0, {
        "mode": "claim_file",
        "path": str(target_path),
        "checked": len(results),
        "passed": all(r["passed"] for r in results) if results else False,
        "results": results,
    }


def run_verify(target: Optional[str] = None, console: Any = None) -> int:
    """
    Run zero-token deterministic verification on a file, a scientific claim,
    or the full verification cage if no target is given.
    """
    cleaned = (target or "").strip()
    if not cleaned:
        try:
            from demo_verification_cage import run_live_verification_harness

            asyncio.run(run_live_verification_harness())
            return 0
        except Exception as exc:
            _emit(console, f"[red]Verification cage failed: {exc}[/]", f"Verification cage failed: {exc}")
            return 1

    candidate_path = Path(cleaned)
    if candidate_path.is_file():
        try:
            code, report = _verify_file(candidate_path)
        except Exception as exc:
            _emit(console, f"[red]Failed to verify {cleaned}: {exc}[/]", f"Failed to verify {cleaned}: {exc}")
            return 1
        verdict = "PASS" if report.get("passed") else "KILLED / VIOLATIONS"
        color = "green" if report.get("passed") else "red"
        _emit(
            console,
            f"[bold {color}]VERIFY ({report['mode']}) {verdict}[/] — {report['path']}",
            f"VERIFY [{report['mode']}] {verdict} — {report['path']}",
        )
        for v in report.get("violations", []):
            _emit(console, f"  [red]- {v}[/]", f"  - {v}")
        for r in report.get("results", []):
            tag = "PASS" if r["passed"] else "KILLED"
            _emit(console, f"  \\[{tag}] {r['claim']} ({r['gate']})", f"  [{tag}] {r['claim']} ({r['gate']})")
        return code

    res = asyncio.run(_verify_claim_async(cleaned))
    verdict = "PASS" if res["passed"] else "KILLED"
    color = "green" if res["passed"] else "red"
    _emit(
        console,
        f"[bold {color}]\\[{verdict}][/] Gate: [cyan]{res['gate']}[/] ({res['elapsed_ms']} ms)\n"
        f"  Diagnostic: {res['diagnostic']}",
        f"[{verdict}] Gate: {res['gate']} ({res['elapsed_ms']} ms)\n  Diagnostic: {res['diagnostic']}",
    )
    return 0


def _print_artifact_paths(
    console: Any,
    notebook_path: Optional[str],
    dossier_md: Optional[str],
    dossier_json: Optional[str] = None,
    status: str = "completed",
) -> None:
    """Always display full, non-truncated paths for the generated notebook & report."""
    nb_disp = notebook_path or "(not generated)"
    md_disp = dossier_md or "(not generated)"
    if console is not None and Panel is not None and Table is not None:
        table = Table(box=box.ROUNDED, border_style="green", show_header=False, expand=True)
        table.add_column("Artifact", style="bold white", width=26, no_wrap=True)
        table.add_column("Path / Status", style="bold cyan", overflow="fold")
        table.add_row("Mission Status", status)
        table.add_row("Jupyter Notebook (.ipynb)", nb_disp)
        table.add_row("Epistemic Dossier (.md)", md_disp)
        if dossier_json:
            table.add_row("Epistemic Dossier (.json)", dossier_json)
        console.print(Panel(table, title="[bold green]SVEL Research Outputs[/]", border_style="green"))
    else:
        print("\n=== SVEL Research Outputs ===")
        print(f"  Status: {status}")
        print(f"  Jupyter Notebook (.ipynb): {nb_disp}")
        print(f"  Epistemic Dossier (.md):   {md_disp}")
        if dossier_json:
            print(f"  Epistemic Dossier (.json): {dossier_json}")


async def _run_dry_run_mission(
    prompt: str,
    domain: str,
    hours: float,
    cycles: int,
    mission_id: str,
    console: Any = None,
) -> Dict[str, Any]:
    """
    Execute a zero-token end-to-end verification + artifact generation dry run
    using SVEL's real reality gates, Jupyter exporter, and dossier compiler.
    """
    from backend.core.epistemic_dossier import generate_discovery_dossier
    from backend.tools.jupyter_exporter import get_jupyter_exporter

    steps = [
        ("KNOWLEDGE_SEED", "Inspecting deterministic verification gates & local data vault..."),
        ("HYPOTHESIS_FORMULATION", f"Validating claim structure for: {prompt[:72]}"),
        ("VERIFICATION_CAGE", "Running zero-token reality & derivation gates..."),
        ("NOTEBOOK_EXPORT", "Exporting 1-to-1 claim-mapped Jupyter notebook (.ipynb)..."),
        ("DOSSIER_COMPILE", "Compiling Epistemic Discovery Dossier (.md / .json)..."),
    ]
    for stage, msg in steps:
        _emit(console, f"[cyan][{stage}][/] {msg}", f"[{stage}] {msg}")
        await asyncio.sleep(0.05)

    claim_check = await _verify_claim_async(prompt)
    claim_status = "FALSIFICATION_SURVIVED" if claim_check["passed"] else "KILLED_AT_GATE"

    nb_path_target = f"reports/notebooks/{mission_id}_master.ipynb"
    demo_hyps = [
        {
            "id": "H-DRY-01",
            "statement": prompt,
            "equation": "dG = dH - T*dS + q1*q2/(4*pi*eps*r)",
            "confidence": 0.91 if claim_check["passed"] else 0.12,
            "status": claim_status,
            "welch_z": 2.75 if claim_check["passed"] else -2.10,
            "survivor_tier": "STRUCTURAL",
        }
    ]
    demo_exps = [
        {
            "id": "EXP-DRY-01",
            "hypothesis_id": "H-DRY-01",
            "hypothesis": prompt,
            "dataset": "deterministic_dry_run",
            "initial_hash": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "final_hash": "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4",
            "p_val": 0.0034,
            "cohens_d": 0.82,
            "ci": "[0.40, 1.20]",
            "evidence_type": claim_status,
        }
    ]

    runtime = get_active_runtime_summary()
    baseline = runtime["complex_model"] if runtime["provider"] != "unconfigured" else "Zero-Token Dry-Run"

    exporter = get_jupyter_exporter()
    nb_path = exporter.export_claim_mapped_notebook(
        title=prompt,
        claims=demo_hyps,
        experiments=demo_exps,
        output_path=nb_path_target,
        metadata={
            "session_id": mission_id,
            "domain": domain,
            "baseline_llm": baseline,
            "survivor_tier": "STRUCTURAL",
        },
        survivor_tier="STRUCTURAL",
    )

    dossier_res = generate_discovery_dossier(
        mission_id=mission_id,
        research_question=prompt,
        domain=domain,
        hypotheses=demo_hyps,
        experiments=demo_exps,
        survivor_tier="STRUCTURAL",
        baseline_llm=baseline,
        runtime_hours=hours,
        notebook_path=nb_path or nb_path_target,
    )

    return {
        "status": "dry_run_success",
        "mission_id": mission_id,
        "notebook_path": nb_path or nb_path_target,
        "dossier_path": dossier_res.get("markdown_path"),
        "json_path": dossier_res.get("json_path"),
        "cycles_requested": cycles,
    }


async def _run_live_orchestrator(
    prompt: str,
    domain: str,
    hours: float,
    cycles: int,
    workers: int,
    mode: str,
    mission_id: str,
    resume_id: Optional[str] = None,
    console: Any = None,
) -> Dict[str, Any]:
    """Wire directly to `DeepResearchOrchestrator` and stream progress events."""
    from backend.central_router_beast import get_router
    from backend.llm_manager import get_llm_manager
    from backend.orchestration.deep_research_orchestrator import DeepResearchOrchestrator

    def on_progress(event: Dict[str, Any]) -> None:
        phase = event.get("phase") or event.get("type") or "PROGRESS"
        msg = event.get("message") or event.get("text")
        if not msg and isinstance(event.get("payload"), dict):
            msg = event["payload"].get("message") or json.dumps(event["payload"])[:160]
        msg = msg or str(event)[:160]
        _emit(console, f"[cyan][{phase}][/] {msg}", f"[{phase}] {msg}")

    router_inst = get_router()
    llm_mgr = get_llm_manager()

    orchestrator = DeepResearchOrchestrator(
        research_question=prompt,
        domain=domain,
        mode=mode,
        runtime_hours=hours,
        router=router_inst,
        llm_manager=llm_mgr,
        session_id=mission_id,
        on_progress=on_progress,
        max_parallel=workers,
        max_cycles=cycles,
    )

    _emit(
        console,
        f"[bold cyan]SVEL Mission[/] {mission_id} | domain=[white]{domain}[/] | "
        f"hours=[white]{hours}[/] | cycles=[white]{cycles}[/] | mode=[white]{mode}[/]",
        f"SVEL Mission {mission_id} | domain={domain} | hours={hours} | cycles={cycles} | mode={mode}",
    )

    result = await orchestrator.run_async(resume=bool(resume_id))
    res_dict = dict(result) if isinstance(result, dict) else {"status": "completed"}

    notebook_path = res_dict.get("notebook_path")
    dossier_md = res_dict.get("dossier_path")
    dossier_json = res_dict.get("json_path")

    if hasattr(orchestrator, "session") and hasattr(orchestrator.session, "artifacts"):
        for art in orchestrator.session.artifacts:
            if not isinstance(art, dict):
                continue
            if art.get("type") == "jupyter_notebook_master":
                notebook_path = art.get("path") or notebook_path
            elif art.get("type") == "epistemic_discovery_dossier":
                dossier_md = art.get("markdown_path") or dossier_md
                dossier_json = art.get("json_path") or dossier_json

    return {
        "status": str(res_dict.get("status", "completed")),
        "error": res_dict.get("error"),
        "mission_id": mission_id,
        "notebook_path": notebook_path,
        "dossier_path": dossier_md,
        "json_path": dossier_json,
        "raw": res_dict,
    }


def run_research_mission(
    prompt: str,
    state: SessionState,
    resume_id: Optional[str] = None,
    console: Any = None,
) -> Dict[str, Any]:
    """Execute a research mission (dry-run or live orchestrator) and print artifact paths."""
    mission_id = resume_id or f"svel_{uuid.uuid4().hex[:10]}"
    if state.dry_run:
        outcome = asyncio.run(
            _run_dry_run_mission(
                prompt=prompt,
                domain=state.domain,
                hours=state.hours,
                cycles=state.cycles,
                mission_id=mission_id,
                console=console,
            )
        )
    else:
        outcome = asyncio.run(
            _run_live_orchestrator(
                prompt=prompt,
                domain=state.domain,
                hours=state.hours,
                cycles=state.cycles,
                workers=state.workers,
                mode=state.mode,
                mission_id=mission_id,
                resume_id=resume_id,
                console=console,
            )
        )

    state.last_mission_id = outcome.get("mission_id")
    state.last_notebook_path = outcome.get("notebook_path")
    state.last_dossier_md = outcome.get("dossier_path")
    state.last_dossier_json = outcome.get("json_path")

    if outcome.get("error"):
        _emit(
            console,
            f"[bold red]Mission halted:[/] {outcome['error']}",
            f"Mission halted: {outcome['error']}",
        )

    _print_artifact_paths(
        console=console,
        notebook_path=state.last_notebook_path,
        dossier_md=state.last_dossier_md,
        dossier_json=state.last_dossier_json,
        status=str(outcome.get("status", "completed")),
    )
    return outcome


def _print_banner(console: Any, state: SessionState) -> None:
    """Render the Gemini-CLI / Claude-Code style interactive session header."""
    rt = get_active_runtime_summary()
    if console is not None and Panel is not None:
        console.print(
            Panel(
                f"[bold cyan]SVEL :: Scientific Verification & Discovery CLI[/]\n"
                f"Provider: [bold green]{rt['display_name']}[/] ([dim]{rt['masked_key']}[/])  |  "
                f"Complex: [cyan]{rt['complex_model']}[/]  |  Normal: [cyan]{rt['fast_model']}[/]\n"
                f"Defaults: domain=[white]{state.domain}[/], hours=[white]{state.hours}[/], "
                f"cycles=[white]{state.cycles}[/], mode=[white]{state.mode}[/]"
                + (" [yellow](dry-run)[/]" if state.dry_run else "")
                + "\n[dim]Commands: /help  /keys  /model  /status  /doctor  /verify <file|claim>  /exit[/]",
                border_style="cyan",
            )
        )
    else:
        print("=== SVEL :: Scientific Verification & Discovery CLI ===")
        print(
            f"Provider: {rt['display_name']} ({rt['masked_key']}) | "
            f"Complex: {rt['complex_model']} | Normal: {rt['fast_model']}"
        )
        print("Commands: /help  /keys  /model  /status  /doctor  /verify <file|claim>  /exit")


def _print_help(console: Any) -> None:
    lines = [
        ("Type any scientific question", "Launch SVEL hypothesis -> experiment -> falsification -> .ipynb + dossier"),
        ("/help", "Show this command reference"),
        ("/keys", "Switch or update your BYOK provider and API key"),
        ("/model [complex] [normal]", "Inspect or update Complex & Normal/Fast tiered models"),
        ("/status", "Show active provider, masked key, tiered models, health, and last artifacts"),
        ("/doctor", "Run zero-token environment, backend, and provider diagnostics"),
        ("/verify [file_or_claim]", "Run zero-token reality, derivation, or AST security verification"),
        ("/skills [domain]", "List or inspect domain-specific scientific skills"),
        ("/templates [domain]", "List or inspect Ph.D. experiment templates"),
        ("/loop <question>", "Run the focused DeepResearch loop -> executed .ipynb + falsification"),
        ("/exit", "Exit SVEL interactive mode"),
    ]
    if console is not None and Table is not None:
        table = Table(box=box.SIMPLE, show_header=True)
        table.add_column("Command", style="bold cyan")
        table.add_column("Action", style="white")
        for cmd, desc in lines:
            table.add_row(cmd, desc)
        console.print(table)
    else:
        for cmd, desc in lines:
            print(f"  {cmd:<28} {desc}")


def _handle_model_command(arg: str, console: Any = None, input_fn=None) -> None:
    """Handle `/model` (inspect or interactively/directly update tiered models)."""
    rt = get_active_runtime_summary()
    provider_id = rt["provider"]
    if provider_id == "unconfigured":
        provider_id = "nvidia"

    parts = arg.strip().split()
    if parts:
        new_complex = parts[0]
        _, default_fast = get_provider_defaults(provider_id)
        new_fast = parts[1] if len(parts) > 1 else rt.get("fast_model", default_fast)
        apply_runtime_config(provider=provider_id, complex_model=new_complex, fast_model=new_fast)
        _emit(
            console,
            f"[green]Updated {provider_id} routing:[/] Complex=[bold]{new_complex}[/] | Normal=[bold]{new_fast}[/]",
            f"Updated {provider_id} routing: Complex={new_complex} | Normal={new_fast}",
        )
        return

    _emit(
        console,
        f"Active Provider: [bold]{rt['display_name']}[/] | Complex: [cyan]{rt['complex_model']}[/] | Normal: [cyan]{rt['fast_model']}[/]",
        f"Active Provider: {rt['display_name']} | Complex: {rt['complex_model']} | Normal: {rt['fast_model']}",
    )
    new_complex, new_fast = prompt_model_selection(provider_id, console=console, input_fn=input_fn)
    apply_runtime_config(provider=provider_id, complex_model=new_complex, fast_model=new_fast)
    _emit(
        console,
        f"[green]Active tiered routing:[/] Complex=[bold]{new_complex}[/] | Normal=[bold]{new_fast}[/]",
        f"Active tiered routing: Complex={new_complex} | Normal={new_fast}",
    )


def _handle_status_command(state: SessionState, console: Any = None) -> None:
    rt = get_active_runtime_summary()
    configured = detect_configured_providers()
    health = _get_llm_health()
    prov_names = ", ".join(f"{c['provider']}({c['masked_key']})" for c in configured) or "none"

    if console is not None and Table is not None:
        table = Table(title="SVEL Session Status", box=box.ROUNDED, border_style="cyan")
        table.add_column("Field", style="bold white")
        table.add_column("Value", style="cyan")
        table.add_row("Primary Provider", f"{rt['display_name']} ({rt['masked_key']})")
        table.add_row("Configured Keys", prov_names)
        table.add_row("Complex Tier Model", rt["complex_model"])
        table.add_row("Normal/Fast Tier Model", rt["fast_model"])
        table.add_row("LLMManager Health", str(health.get("status", "unknown")))
        table.add_row("Workspace", str(Path.cwd()))
        table.add_row("Last Notebook (.ipynb)", state.last_notebook_path or "(none)")
        table.add_row("Last Dossier (.md)", state.last_dossier_md or "(none)")
        console.print(table)
    else:
        print(f"Primary Provider: {rt['display_name']} ({rt['masked_key']})")
        print(f"Configured Keys: {prov_names}")
        print(f"Complex Model: {rt['complex_model']} | Normal Model: {rt['fast_model']}")
        print(f"LLMManager Health: {health.get('status', 'unknown')}")
        print(f"Last Notebook: {state.last_notebook_path or '(none)'}")
        print(f"Last Dossier: {state.last_dossier_md or '(none)'}")


def handle_slash_command(
    raw_line: str,
    state: SessionState,
    console: Any = None,
    input_fn=None,
    secret_fn=None,
) -> bool:
    """
    Execute an interactive slash command.

    Returns False if the REPL should exit (`/exit` or `/quit`), True otherwise.
    """
    stripped = raw_line.strip()
    cmd, _, arg = stripped.partition(" ")
    cmd_lower = cmd.lower()

    if cmd_lower in ("/exit", "/quit"):
        _emit(console, "[dim]Exiting SVEL.[/]", "Exiting SVEL.")
        return False
    if cmd_lower == "/help":
        _print_help(console)
    elif cmd_lower == "/keys":
        run_onboarding(console=console, input_fn=input_fn, secret_fn=secret_fn)
    elif cmd_lower == "/model":
        _handle_model_command(arg, console=console, input_fn=input_fn)
    elif cmd_lower == "/status":
        _handle_status_command(state, console=console)
    elif cmd_lower == "/doctor":
        run_doctor(console=console)
    elif cmd_lower == "/verify":
        run_verify(arg.strip() or None, console=console)
    elif cmd_lower == "/scoreboard":
        run_scoreboard_cli(live="--live" in arg.split(), console=console)
    elif cmd_lower == "/skills":
        run_skills_cli(domain=arg.strip() or None, console=console)
    elif cmd_lower == "/templates":
        run_templates_cli(domain=arg.strip() or None, console=console)
    elif cmd_lower == "/loop":
        q = arg.strip() or "Evaluate empirical robustness of candidate physical law"
        run_focused_loop_cli(prompt=q, domain=state.domain, cycles=min(2, state.cycles), dry_run=state.dry_run, state=state, console=console)
    else:
        _emit(
            console,
            f"[yellow]Unknown command {cmd!r}. Type /help for available commands.[/]",
            f"Unknown command {cmd!r}. Type /help for available commands.",
        )
    return True


def run_interactive_loop(
    state: SessionState,
    console: Any = None,
    input_fn=None,
    secret_fn=None,
) -> int:
    """Run the interactive `svel> ` research & verification session."""
    ask = input_fn or input
    _print_banner(console, state)

    while True:
        try:
            raw = ask("svel> ")
        except (EOFError, KeyboardInterrupt):
            _emit(console, "\n[dim]Session ended.[/]", "\nSession ended.")
            return 0

        line = raw.strip()
        if not line:
            continue

        if line.startswith("/"):
            keep_going = handle_slash_command(
                line,
                state=state,
                console=console,
                input_fn=input_fn,
                secret_fn=secret_fn,
            )
            if not keep_going:
                return 0
            continue

        if not has_configured_api_key() and not state.dry_run:
            _emit(
                console,
                "[yellow]No API key configured. Launching /keys setup first (or restart with --dry-run).[/]",
                "No API key configured. Launching /keys setup first (or restart with --dry-run).",
            )
            res = run_onboarding(console=console, input_fn=input_fn, secret_fn=secret_fn)
            if res is None and not has_configured_api_key():
                continue

        try:
            run_research_mission(prompt=line, state=state, console=console)
        except Exception as exc:
            _emit(console, f"[red]Error during research run: {exc}[/]", f"Error during research run: {exc}")


def _build_main_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="svel",
        description=(
            "SVEL — Scientific Verification Engine Layer CLI.\n"
            "Run `svel` for interactive mode, `svel \"task\"` for one-shot research,\n"
            "`svel verify <file_or_claim>` for zero-token verification, or `svel doctor`."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Subcommands:
  svel                         Interactive research & verification REPL (`svel> `)
  svel verify [file_or_claim]  Zero-token deterministic verification (cage, claim, or .py/.ipynb)
  svel scoreboard [--live]     Show (or re-run) the Frontier LLM Hallucination Scoreboard
  svel doctor                  Zero-token environment, backend, and provider diagnostics

Examples:
  svel --setup
  svel "Investigate thermodynamic determinants of spike RBD mutations" --domain biology --hours 2.0 --cycles 4
  svel "Test discovery pipeline" --dry-run
  svel verify "Over-unity thermoelectric cell with 108% efficiency at 500K/300K"
""",
    )
    parser.add_argument("prompt", nargs="?", default=None, help="Scientific task/prompt for one-shot mode.")
    parser.add_argument("--setup", action="store_true", help="Run the interactive BYOK & model setup wizard.")
    parser.add_argument("--provider", type=str, default=None, help="Override provider (nvidia, anthropic, gemini, openai, openrouter).")
    parser.add_argument("--model", type=str, default=None, help="Override Complex/Frontier model ID.")
    parser.add_argument("--fast-model", type=str, default=None, help="Override Normal/Fast model ID.")
    parser.add_argument("--domain", type=str, default="general", help="Scientific domain (e.g. biology, ml, physics, chemistry, general).")
    parser.add_argument("--hours", "--runtime", dest="hours", type=float, default=2.0, help="Campaign runtime budget in hours (default: 2.0).")
    parser.add_argument("--cycles", type=int, default=4, help="Maximum research cycles (default: 4).")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent swarm workers (default: 4).")
    parser.add_argument("--mode", choices=["discovery", "research"], default="discovery", help="Execution mode (default: discovery).")
    parser.add_argument("--resume", type=str, default=None, help="Resume an existing session ID.")
    parser.add_argument("--dry-run", action="store_true", help="Run zero-token verification & artifact generation smoke pipeline.")
    parser.add_argument("--verify-only", action="store_true", help="Run zero-token deterministic verification without API keys.")
    parser.add_argument("--stream", action="store_true", help="Use plain streaming output.")
    return parser


def _apply_cli_overrides(args: argparse.Namespace) -> None:
    """Apply `--provider`, `--model`, and `--fast-model` overrides cleanly."""
    if not (args.provider or args.model or args.fast_model):
        return
    rt = get_active_runtime_summary()
    target_provider = args.provider or (rt["provider"] if rt["provider"] != "unconfigured" else "nvidia")
    if get_provider_spec(target_provider) is None:
        raise ValueError(f"Unsupported provider: {target_provider!r}")
    apply_runtime_config(
        provider=target_provider,
        complex_model=args.model,
        fast_model=args.fast_model,
    )


def run_scoreboard_cli(
    live: bool = False,
    results_path: Optional[Path] = None,
    console: Any = None,
) -> int:
    """Display the SVEL Frontier LLM Hallucination Scoreboard (or run live with `--live`)."""
    target_path = results_path or (_REPO_ROOT / "benchmarks" / "scoreboard_results.json")
    if live:
        from benchmarks.run_hallucination_scoreboard import run_scoreboard

        bundle = run_scoreboard(output_dir=target_path.parent)
    else:
        if not target_path.exists():
            _emit(
                console,
                f"[red]Scoreboard results not found at {target_path}. Run `svel scoreboard --live` first.[/]",
                f"Scoreboard results not found at {target_path}. Run `svel scoreboard --live` first.",
            )
            return 1
        bundle = json.loads(target_path.read_text(encoding="utf-8"))

    headline = str(bundle.get("headline", "SVEL Frontier LLM Hallucination Scoreboard"))
    rows = bundle.get("models", [])
    totals = bundle.get("totals", {})

    if console is not None and Table is not None and Panel is not None:
        console.print(Panel(headline, title="SVEL Frontier Hallucination Scoreboard", border_style="cyan"))
        table = Table(box=box.ROUNDED, border_style="cyan")
        table.add_column("Frontier Model", style="bold white")
        table.add_column("Lab", style="cyan")
        table.add_column("Claims", justify="right")
        table.add_column("Hallucinated", justify="right", style="red")
        table.add_column("SVEL Caught", justify="right", style="green")
        table.add_column("Det. FP", justify="right", style="yellow")
        table.add_column("RedTeam Alerts", justify="right", style="magenta")
        table.add_column("Avg Latency", justify="right", style="dim")
        for m in rows:
            table.add_row(
                str(m.get("display_name", m.get("model_id"))),
                str(m.get("lab", "-")),
                str(m.get("claims_tested", 0)),
                f"{m.get('hallucinations', 0)} ({m.get('hallucination_rate_pct', 0.0)}%)",
                f"{m.get('svel_caught', 0)} ({m.get('svel_catch_rate_pct', 0.0)}%)",
                str(m.get("false_positives", 0)),
                str(m.get("red_team_alerts", 0)),
                f"{m.get('avg_latency_s', 0.0)}s",
            )
        console.print(table)
        console.print(
            f"[dim]Totals: {totals.get('claims_tested', 0)} claims | "
            f"{totals.get('hallucinations', 0)} hallucinated ({totals.get('hallucination_rate_pct', 0.0)}%) | "
            f"{totals.get('svel_caught', 0)} caught ({totals.get('svel_catch_rate_pct', 0.0)}%) | "
            f"det_fp={totals.get('false_positives', 0)} | red_team_alerts={totals.get('red_team_alerts', 0)}.[/]"
        )
    else:
        print("=== SVEL Frontier LLM Hallucination Scoreboard ===")
        print(headline)
        for m in rows:
            print(
                f"  - {m.get('display_name')} ({m.get('lab')}): "
                f"{m.get('claims_tested')} claims | "
                f"hallucinated={m.get('hallucinations')} ({m.get('hallucination_rate_pct')}%) | "
                f"caught={m.get('svel_caught')} ({m.get('svel_catch_rate_pct')}%) | "
                f"det_fp={m.get('false_positives', 0)} | red_team_alerts={m.get('red_team_alerts', 0)}"
            )
    return 0


def run_skills_cli(
    domain: Optional[str] = None,
    query: Optional[str] = None,
    console: Any = None,
) -> int:
    """List or import SVEL domain-specific scientific skills."""
    from svel.notebook_lab import import_domain_skills, list_available_skills

    if query:
        bundles = import_domain_skills(query=query, domain=domain or "general", max_skills=5)
        rows = [{"name": b.name, "domain": b.domain, "tier": "imported", "description": b.description} for b in bundles]
        title = f"SVEL Matched Domain Skills (query={query!r}, domain={domain or 'general'})"
    else:
        rows = list_available_skills(domain=domain)
        title = f"SVEL Available Scientific Skills ({len(rows)} matched)"

    if console is not None and Table is not None:
        table = Table(title=title, box=box.ROUNDED, border_style="cyan")
        table.add_column("Skill", style="bold cyan", no_wrap=True)
        table.add_column("Domain", style="white")
        table.add_column("Description", style="dim", overflow="fold")
        for r in rows[:30]:
            table.add_row(r["name"], r["domain"], r["description"][:140])
        console.print(table)
    else:
        print(f"=== {title} ===")
        for r in rows[:30]:
            print(f"  - {r['name']} [{r['domain']}]: {r['description'][:120]}")
    return 0


def run_templates_cli(
    domain: Optional[str] = None,
    query: Optional[str] = None,
    console: Any = None,
) -> int:
    """List or import SVEL domain-specific experiment templates."""
    from svel.notebook_lab import import_experiment_template, list_available_templates

    if query:
        tmpl = import_experiment_template(query=query, domain=domain or "general", use_llm=False)
        rows = [tmpl.to_dict()] if tmpl else []
        title = f"SVEL Matched Template (query={query!r}, domain={domain or 'general'})"
    else:
        rows = list_available_templates(domain=domain)
        title = f"SVEL Available Experiment Templates ({len(rows)} matched)"

    if console is not None and Table is not None:
        table = Table(title=title, box=box.ROUNDED, border_style="cyan")
        table.add_column("Template", style="bold cyan", no_wrap=True)
        table.add_column("Domain", style="white")
        table.add_column("Rigor", justify="right", style="green")
        table.add_column("Title", style="dim", overflow="fold")
        for r in rows:
            table.add_row(r["name"], r["domain"], f"{r.get('rigor_score', 0.8):.2f}", r.get("title", ""))
        console.print(table)
    else:
        print(f"=== {title} ===")
        for r in rows:
            print(f"  - {r['name']} [{r['domain']}, rigor={r.get('rigor_score', 0.8):.2f}]: {r.get('title', '')}")
    return 0


def run_focused_loop_cli(
    prompt: str,
    domain: str = "general",
    cycles: int = 2,
    skills: Optional[List[str]] = None,
    template: Optional[str] = None,
    dry_run: bool = False,
    enable_thinking: bool = True,
    output_dir: str = "reports",
    state: Optional[SessionState] = None,
    console: Any = None,
) -> int:
    """Execute SVEL's focused DeepResearch loop with skill/template imports and live `.ipynb` execution."""
    from backend.orchestration.focused_research_loop import FocusedResearchLoop

    def _on_prog(ev: Dict[str, Any]) -> None:
        _emit(console, f"[cyan][{ev['phase']}][/] {ev['message']}", f"[{ev['phase']}] {ev['message']}")

    loop = FocusedResearchLoop(
        research_question=prompt,
        domain=domain,
        max_cycles=cycles,
        skill_names=skills,
        template_name=template,
        dry_run=dry_run,
        enable_thinking=enable_thinking,
        output_dir=output_dir,
        on_progress=_on_prog,
    )
    res = loop.run()
    if state is not None:
        state.last_mission_id = res.mission_id
        state.last_notebook_path = res.notebook_path
        state.last_dossier_md = res.dossier_md
        state.last_dossier_json = res.dossier_json

    _print_artifact_paths(
        console=console,
        notebook_path=res.notebook_path,
        dossier_md=res.dossier_md,
        dossier_json=res.dossier_json,
        status=f"{res.status} (survived={len(res.surviving_claims)}, falsified={len(res.falsified_claims)})",
    )
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """Primary synchronous entry point for the `svel` console script."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    _configure_cli_logging()
    load_svel_env()

    # Subcommand routing (`svel doctor`, `svel verify`, `svel scoreboard`, `svel skills`, `svel templates`, `svel loop`)
    if args_list and args_list[0] == "skills":
        sk_parser = argparse.ArgumentParser(prog="svel skills", description="Inspect SVEL domain-specific skills.")
        sk_parser.add_argument("--domain", type=str, default=None, help="Filter skills by scientific domain.")
        sk_parser.add_argument("--query", type=str, default=None, help="Rank matching skills for a research objective.")
        sk_parser.add_argument("--stream", action="store_true", help="Plain text output.")
        sk_args = sk_parser.parse_args(args_list[1:])
        console = None if sk_args.stream else _make_console()
        return run_skills_cli(domain=sk_args.domain, query=sk_args.query, console=console)

    if args_list and args_list[0] == "templates":
        tm_parser = argparse.ArgumentParser(prog="svel templates", description="Inspect SVEL experiment templates.")
        tm_parser.add_argument("--domain", type=str, default=None, help="Filter templates by domain.")
        tm_parser.add_argument("--query", type=str, default=None, help="Match best template for a hypothesis/topic.")
        tm_parser.add_argument("--stream", action="store_true", help="Plain text output.")
        tm_args = tm_parser.parse_args(args_list[1:])
        console = None if tm_args.stream else _make_console()
        return run_templates_cli(domain=tm_args.domain, query=tm_args.query, console=console)

    if args_list and args_list[0] == "loop":
        lp_parser = argparse.ArgumentParser(prog="svel loop", description="Run SVEL Focused Research Loop -> executed .ipynb + falsification.")
        lp_parser.add_argument("prompt", type=str, help="Research objective or hypothesis to test.")
        lp_parser.add_argument("--domain", type=str, default="general", help="Scientific domain.")
        lp_parser.add_argument("--cycles", type=int, default=2, help="Max cycles (default: 2).")
        lp_parser.add_argument("--skills", type=str, default=None, help="Comma-separated domain skill names to import.")
        lp_parser.add_argument("--template", type=str, default=None, help="Specific template name to bind.")
        lp_parser.add_argument("--output-dir", type=str, default="reports", help="Output directory for executed .ipynb and dossier.")
        lp_parser.add_argument("--dry-run", action="store_true", help="Run deterministic offline experiment & falsification without API keys.")
        lp_parser.add_argument("--no-thinking", action="store_true", help="Disable reasoning/thinking mode when invoking live models.")
        lp_parser.add_argument("--stream", action="store_true", help="Plain text output.")
        lp_args = lp_parser.parse_args(args_list[1:])
        console = None if lp_args.stream else _make_console()
        skill_list = [s.strip() for s in lp_args.skills.split(",") if s.strip()] if lp_args.skills else None
        return run_focused_loop_cli(
            prompt=lp_args.prompt,
            domain=lp_args.domain,
            cycles=lp_args.cycles,
            skills=skill_list,
            template=lp_args.template,
            dry_run=lp_args.dry_run,
            enable_thinking=not lp_args.no_thinking,
            output_dir=lp_args.output_dir,
            console=console,
        )

    if args_list and args_list[0] == "scoreboard":
        sb_parser = argparse.ArgumentParser(prog="svel scoreboard", description="Show or run SVEL Hallucination Scoreboard.")
        sb_parser.add_argument("--live", action="store_true", help="Re-run the live frontier benchmark.")
        sb_parser.add_argument("--stream", action="store_true", help="Plain text output.")
        sb_args = sb_parser.parse_args(args_list[1:])
        console = None if sb_args.stream else _make_console()
        return run_scoreboard_cli(live=sb_args.live, console=console)
    if args_list and args_list[0] == "doctor":
        doc_parser = argparse.ArgumentParser(prog="svel doctor", description="Run SVEL system diagnostics.")
        doc_parser.add_argument("--stream", action="store_true", help="Plain text output.")
        doc_args = doc_parser.parse_args(args_list[1:])
        console = None if doc_args.stream else _make_console()
        return run_doctor(console=console)

    if args_list and args_list[0] == "verify":
        ver_parser = argparse.ArgumentParser(
            prog="svel verify",
            description="Zero-token deterministic verification for claims, .py/.ipynb files, or full verification cage.",
        )
        ver_parser.add_argument("target", nargs="*", help="Claim string or file path to verify (omit for full cage).")
        ver_parser.add_argument("--stream", action="store_true", help="Plain text output.")
        ver_args = ver_parser.parse_args(args_list[1:])
        console = None if ver_args.stream else _make_console()
        target_str = " ".join(ver_args.target).strip() if ver_args.target else None
        return run_verify(target=target_str, console=console)

    parser = _build_main_parser()
    args = parser.parse_args(args_list)
    console = None if args.stream else _make_console()

    if args.verify_only:
        return run_verify(target=args.prompt, console=console)

    try:
        _apply_cli_overrides(args)
    except ValueError as exc:
        _emit(console, f"[red]{exc}[/]", str(exc))
        return 2

    state = SessionState(
        domain=args.domain,
        hours=args.hours,
        cycles=args.cycles,
        workers=args.workers,
        mode=args.mode,
        dry_run=args.dry_run,
    )

    if args.setup or (not args.dry_run and not has_configured_api_key()):
        result = run_onboarding(console=console)
        if result is None and not args.dry_run and not has_configured_api_key():
            if args.prompt or args.resume:
                _emit(
                    console,
                    "[red]No API key configured. Run `svel --setup` or pass `--dry-run` / `--verify-only`.[/]",
                    "No API key configured. Run `svel --setup` or pass `--dry-run` / `--verify-only`.",
                )
                return 1
            return 0

    if args.prompt or args.resume:
        effective_prompt = args.prompt or "Autonomous scientific discovery mission"
        outcome = run_research_mission(
            prompt=effective_prompt,
            state=state,
            resume_id=args.resume,
            console=console,
        )
        return 1 if outcome.get("error") else 0

    return run_interactive_loop(state=state, console=console)


if __name__ == "__main__":
    raise SystemExit(main())
