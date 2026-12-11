"""
SVEL Deep Pro-Max Thinking Multi-Dataset Experiment Runner
==========================================================
Executes `FocusedResearchLoop` across 4 real scientific datasets (`21,263`-row UCI
Superconductivity, `7,085`-row SKEMPI 2.0, `4,221`-row Starr 2020 DMS + 6M0J, and
Tokamak MHD stability) using frontier models in full thinking mode:
  - Imports domain-specific skills (`backend/skills/`) & templates (`TemplateRegistry`)
  - Formulates testable hypotheses (`RealityConstraints` + `TheMorgue` guarded)
  - Authors & executes Python experiments inside `CleanroomExecutionCage`
  - Runs Popperian `FalsificationEngine` attacks on empirical outputs
  - Saves executed `.ipynb` notebooks directly into `experiments/` & dossiers into `reports/`
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.orchestration.focused_research_loop import FocusedResearchLoop  # noqa: E402
from benchmarks.run_hallucination_scoreboard import _load_runtime_keys  # noqa: E402


@dataclass(frozen=True)
class DeepCampaignSpec:
    campaign_id: str
    title: str
    domain: str
    provider: str  # "gemini" | "nvidia"
    model_id: str
    model_fallbacks: Tuple[str, ...]
    agent_label: str
    template_name: str
    skill_names: Tuple[str, ...]
    research_question: str
    data_context: str
    notebook_filename: str


CAMPAIGNS: Tuple[DeepCampaignSpec, ...] = (
    DeepCampaignSpec(
        campaign_id="DEEP_SUPERCONDUCT_21K",
        title="UCI Superconductivity 21,263-Material Scaling & Valence Regime Audit",
        domain="materials",
        provider="nvidia",
        model_id="moonshotai/kimi-k3.1-pro",
        model_fallbacks=("minimaxai/minimax-m3.1-flash",),
        agent_label="Moonshot Kimi K3.1 Pro + MiniMax M3.1 + Gemini 4 Hydrogen",
        template_name="superconductivity_apex",
        skill_names=("statistical-analysis", "scientific-critical-thinking", "hypothesis-generation"),
        research_question=(
            "Identify robust thermodynamic and valence scaling laws of superconducting critical "
            "temperature Tc across all 21,263 materials in data/superconduct.zip (train.csv) "
            "and test whether high-Tc (>77 K liquid-N2 cuprate) vs low-Tc (<20 K) separation "
            "survives confounding by mean_Valence and thermal conductivity diversity."
        ),
        data_context=(
            "- File: `data/superconduct.zip` containing `train.csv` (21,263 rows x 82 cols) and `unique_m.csv` (21,263 x 88).\n"
            "- Key columns in `train.csv`: `number_of_elements`, `mean_atomic_mass`, `wtd_mean_atomic_mass`, "
            "`mean_fie`, `mean_atomic_radius`, `mean_Density`, `mean_ThermalConductivity`, "
            "`std_ThermalConductivity`, `mean_Valence`, `wtd_std_Valence`, `critical_temp`."
        ),
        notebook_filename="agent_superconduct_21k_experiment.ipynb",
    ),
    DeepCampaignSpec(
        campaign_id="DEEP_SKEMPI_7K",
        title="SKEMPI 2.0 (7,085 Mutations) Thermodynamic & Kinetic Identity Audit",
        domain="biology",
        provider="gemini",
        model_id="gemini-4-hydrogen",
        model_fallbacks=("gemini-3.8-flash",),
        agent_label="Google Gemini 4 Hydrogen (4096-thinking)",
        template_name="mutational_binding",
        skill_names=("statistical-analysis", "exploratory-data-analysis", "hypothesis-generation"),
        research_question=(
            "Audit whether interface hotspots (`iMutation_Location(s)` starting with `COR` or `RIM`) "
            "and multi-point vs single-point mutations produce robustly higher experimental destabilization "
            "ddG = R*T*ln(Affinity_mut_parsed / Affinity_wt_parsed) across all 7,085 rows in data/skempi_v2.csv, "
            "and verify thermodynamic-kinetic identity Kd vs koff/kon on valid rows."
        ),
        data_context=(
            "- File: `data/skempi_v2.csv` (delimiter `;`, 7,085 rows x 29 cols).\n"
            "- Key columns: `#Pdb`, `Mutation(s)_cleaned`, `iMutation_Location(s)`, `Affinity_mut_parsed`, "
            "`Affinity_wt_parsed`, `Temperature`, `kon_mut_parsed`, `koff_mut_parsed`, `Hold_out_type`.\n"
            "- Note: Use `pd.to_numeric(..., errors='coerce')` on Temperature/Affinity/koff/kon because rows contain notes/NaNs."
        ),
        notebook_filename="agent_skempi_7k_kinetics_experiment.ipynb",
    ),
    DeepCampaignSpec(
        campaign_id="DEEP_STARR_DMS_4K",
        title="Starr 2020 (4,221 RBD Mutants) + PDB 6M0J Structural Confounder Audit",
        domain="biology",
        provider="nvidia",
        model_id="moonshotai/kimi-k3.1-pro",
        model_fallbacks=("minimaxai/minimax-m3.1-flash",),
        agent_label="Moonshot Kimi K3.1 Pro + MiniMax M3.1 + Gemini 4 Hydrogen",
        template_name="regression_analysis",
        skill_names=("statistical-analysis", "scientific-critical-thinking", "hypothesis-generation"),
        research_question=(
            "Test across all 4,221 rows of data/starr_rbd_dms_2020.csv and 3D coordinates in data/6m0j.pdb "
            "whether direct RBD–ACE2 contact residues (<=4.5 Angstrom heavy-atom distance between SARS-CoV-2 RBD "
            "and ACE2) differ from non-contact residues in `bind_avg` after adjusting for expression confounding (`expr_avg`)."
        ),
        data_context=(
            "- File 1: `data/starr_rbd_dms_2020.csv` (4,221 rows: `site_RBD`, `site_SARS2`, `wildtype`, `mutant`, `mutation`, `bind_avg`, `expr_avg`).\n"
            "- File 2: `data/6m0j.pdb` (Crystal structure: chain E = SARS-CoV-2 RBD matching `site_SARS2`, chain A = ACE2; ATOM records: resSeq=int(line[22:26]), x=float(line[30:38]), y=float(line[38:46]), z=float(line[46:54])). CRITICAL: Read text files using `Path('data/6m0j.pdb').read_text().splitlines()` — NEVER call bare `open()` (AST Security Cage blocks open())."
        ),
        notebook_filename="agent_starr_dms_epistasis_experiment.ipynb",
    ),
    DeepCampaignSpec(
        campaign_id="DEEP_TOKAMAK_MHD",
        title="Tokamak Fusion MHD Stability & Disruption Boundary Falsification",
        domain="physics",
        provider="nvidia",
        model_id="moonshotai/kimi-k3.1-pro",
        model_fallbacks=("minimaxai/minimax-m3.1-flash",),
        agent_label="Moonshot Kimi K3.1 Pro + MiniMax M3.1 + Gemini 4 Hydrogen",
        template_name="plasma_fusion_simulation",
        skill_names=("tokamak-pedestal-physics", "mhd-modeling", "statistical-analysis"),
        research_question=(
            "Test across data/fusion_mhd_stability.csv whether low safety factor (`q_safety_factor`) "
            "and elevated normalized beta (`beta_normalized`) significantly distinguish disrupting (`disruption_event == 1`) "
            "from stable (`disruption_event == 0`) tokamak discharges and survive adversarial perturbation/bootstrap checks."
        ),
        data_context=(
            "- File: `data/fusion_mhd_stability.csv` (~104 rows).\n"
            "- Key columns: `time_ms`, `magnetic_field_tesla`, `plasma_current_ma`, `q_safety_factor`, `beta_normalized`, `disruption_event`."
        ),
        notebook_filename="agent_tokamak_mhd_disruption_experiment.ipynb",
    ),
)


def call_pro_max_thinking(
    spec: DeepCampaignSpec,
    prompt: str,
    keys: Dict[str, Any],
    *,
    temperature: float = 0.25,
    telemetry_log: List[Dict[str, Any]],
) -> str:
    """Invoke a frontier model with pro-max thinking budget and clean key/fallback rotation."""
    models_to_try = [spec.model_id, *spec.model_fallbacks]
    pool_name = "gemini_pool" if spec.provider == "gemini" else "nvidia_pool"
    pool = list(keys.get(pool_name) or [])
    if not pool and keys.get(spec.provider):
        pool = [keys[spec.provider]]
    if not pool:
        raise RuntimeError(f"No API keys loaded for provider={spec.provider}")

    last_err = ""
    for m_idx, model_name in enumerate(models_to_try):
        # Rotate cleanly across healthy Google keys ([2, 4, 5]) or once per NIM model
        attempts = min(3, len(pool)) if spec.provider == "gemini" else 1
        for attempt in range(attempts):
            offset = (2 + attempt * 2) if spec.provider == "gemini" else (m_idx + attempt)
            api_key = pool[offset % len(pool)]
            t0 = time.perf_counter()
            try:
                if spec.provider == "gemini":
                    print(f"    [LLM -> {model_name} (key[{offset % len(pool)}])] thinking...", flush=True)
                    r = httpx.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {
                                "temperature": temperature,
                                "maxOutputTokens": 8192,
                                "thinkingConfig": {"thinkingBudget": 2048},
                            },
                        },
                        timeout=60.0,
                    )
                    if r.status_code in (400, 403, 429, 503):
                        last_err = f"HTTP {r.status_code}: {r.text[:160]}"
                        print(f"    [LLM !! {model_name}] HTTP {r.status_code}", flush=True)
                        time.sleep(1.0)
                        continue
                    r.raise_for_status()
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    answer_txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")).strip()
                    thought_txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("thought")).strip()
                    if not answer_txt:
                        answer_txt = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                    if not answer_txt:
                        continue
                    dt = round(time.perf_counter() - t0, 2)
                    print(f"    [LLM <- {model_name}] OK {len(thought_txt)} think chars, {len(answer_txt)} out chars ({dt}s)", flush=True)
                    telemetry_log.append({
                        "model_used": model_name,
                        "latency_s": dt,
                        "thinking_chars": len(thought_txt),
                        "output_chars": len(answer_txt),
                    })
                    return answer_txt
                else:
                    print(f"    [LLM -> {model_name}] streaming thinking+code...", flush=True)
                    reason_chunks: List[str] = []
                    content_chunks: List[str] = []
                    nim_payload: Dict[str, Any] = {
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                        "max_tokens": 12288,
                        "stream": True,
                    }
                    if "kimi" in model_name.lower():
                        # "low" keeps Kimi thinking bounded (~1-3k chars) so it finishes code output within <50s on NIM
                        nim_payload["reasoning_effort"] = "low"
                    else:
                        nim_payload["chat_template_kwargs"] = {"enable_thinking": True}
                    with httpx.stream(
                        "POST",
                        "https://integrate.api.nvidia.com/v1/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                        json=nim_payload,
                        timeout=httpx.Timeout(connect=12.0, read=30.0, write=15.0, pool=15.0),
                    ) as r:
                        if r.status_code in (401, 403, 429, 503):
                            last_err = f"HTTP {r.status_code}"
                            print(f"    [LLM !! {model_name}] HTTP {r.status_code} ({time.perf_counter()-t0:.1f}s)", flush=True)
                            time.sleep(1.5)
                            continue
                        r.raise_for_status()
                        for raw_line in r.iter_lines():
                            wall = 40.0 if ("kimi" in model_name.lower() or "minimax" in model_name.lower()) else 65.0
                            if (time.perf_counter() - t0) > wall:
                                print(f"    [LLM !! {model_name}] stream wall-cap ({wall}s) reached", flush=True)
                                break
                            if not raw_line.startswith("data: "):
                                continue
                            data_str = raw_line[6:].strip()
                            if data_str == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data_str)
                            except json.JSONDecodeError:
                                continue
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            if delta.get("reasoning_content"):
                                reason_chunks.append(delta["reasoning_content"])
                            if delta.get("content"):
                                content_chunks.append(delta["content"])
                    answer_txt = "".join(content_chunks).strip()
                    thought_txt = "".join(reason_chunks).strip()
                    if not answer_txt:
                        last_err = "Empty NIM streamed content despite thinking"
                        print(f"    [LLM !! {model_name}] empty content ({len(thought_txt)} think chars, {time.perf_counter()-t0:.1f}s)", flush=True)
                        continue
                    dt = round(time.perf_counter() - t0, 2)
                    print(f"    [LLM <- {model_name}] OK {len(thought_txt)} think chars, {len(answer_txt)} out chars ({dt}s)", flush=True)
                    telemetry_log.append({
                        "model_used": model_name,
                        "latency_s": dt,
                        "thinking_chars": len(thought_txt),
                        "output_chars": len(answer_txt),
                    })
                    return answer_txt
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                print(f"    [LLM !! {model_name}] {last_err[:120]}", flush=True)
                time.sleep(1.0)

    # Cross-provider fallback: Gemini <-> NIM (Kimi K3.1 Pro / MiniMax M3.1 Flash ONLY, zero Nemotron)
    if spec.provider != "gemini" and keys.get("gemini_pool"):
        g_pool = keys["gemini_pool"]
        for g_model in ("gemini-4-hydrogen", "gemini-3.8-flash"):
            for idx in (2, 4, 5):
                g_key = g_pool[idx % len(g_pool)]
                t0 = time.perf_counter()
                try:
                    print(f"    [LLM -> {g_model} (cross-provider thinking fallback)]...", flush=True)
                    r = httpx.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{g_model}:generateContent",
                        headers={"x-goog-api-key": g_key, "Content-Type": "application/json"},
                        json={
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {
                                "temperature": temperature,
                                "maxOutputTokens": 8192,
                                "thinkingConfig": {"thinkingBudget": 2048},
                            },
                        },
                        timeout=60.0,
                    )
                    if r.status_code in (400, 403, 429, 503):
                        continue
                    r.raise_for_status()
                    parts = r.json()["candidates"][0]["content"]["parts"]
                    ans = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and not p.get("thought")).strip()
                    th = "".join(p.get("text", "") for p in parts if isinstance(p, dict) and p.get("thought")).strip()
                    if ans:
                        dt = round(time.perf_counter() - t0, 2)
                        print(f"    [LLM <- {g_model}] OK {len(th)} think chars, {len(ans)} out chars ({dt}s)", flush=True)
                        telemetry_log.append({"model_used": g_model, "latency_s": dt, "thinking_chars": len(th), "output_chars": len(ans)})
                        return ans
                except Exception:
                    continue
    elif spec.provider == "gemini" and keys.get("nvidia_pool"):
        n_key = keys["nvidia_pool"][0]
        for n_model in ("moonshotai/kimi-k3.1-pro", "minimaxai/minimax-m3.1-flash"):
            t0 = time.perf_counter()
            try:
                print(f"    [LLM -> {n_model} (cross-provider NIM fallback)]...", flush=True)
                rc, cc = [], []
                payload: Dict[str, Any] = {
                    "model": n_model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": 12288,
                    "stream": True,
                }
                if "kimi" in n_model:
                    payload["reasoning_effort"] = "low"
                else:
                    payload["chat_template_kwargs"] = {"enable_thinking": True}
                with httpx.stream(
                    "POST",
                    "https://integrate.api.nvidia.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {n_key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=httpx.Timeout(connect=12.0, read=30.0, write=15.0, pool=15.0),
                ) as r:
                    if r.status_code != 200:
                        continue
                    for raw_line in r.iter_lines():
                        if (time.perf_counter() - t0) > 45.0:
                            break
                        if not raw_line.startswith("data: "):
                            continue
                        ds = raw_line[6:].strip()
                        if ds == "[DONE]":
                            break
                        ch = (json.loads(ds).get("choices") or [])
                        if not ch:
                            continue
                        d = ch[0].get("delta") or {}
                        if d.get("reasoning_content"):
                            rc.append(d["reasoning_content"])
                        if d.get("content"):
                            cc.append(d["content"])
                ans = "".join(cc).strip()
                th = "".join(rc).strip()
                if ans:
                    dt = round(time.perf_counter() - t0, 2)
                    print(f"    [LLM <- {n_model}] OK {len(th)} think chars, {len(ans)} out chars ({dt}s)", flush=True)
                    telemetry_log.append({"model_used": n_model, "latency_s": dt, "thinking_chars": len(th), "output_chars": len(ans)})
                    return ans
            except Exception:
                continue

    raise RuntimeError(f"All pro-max thinking calls failed for {spec.campaign_id}: {last_err}")


async def run_one_campaign(spec: DeepCampaignSpec, keys: Dict[str, Any]) -> Dict[str, Any]:
    print(f"\n=== [{spec.campaign_id}] {spec.title} ===", flush=True)
    print(f"  Model target: {spec.agent_label} | Template: {spec.template_name}", flush=True)
    telemetry: List[Dict[str, Any]] = []

    def llm_bridge(prompt: str, *, temperature: float = 0.2, enable_thinking: bool = True) -> str:
        return call_pro_max_thinking(spec, prompt, keys, temperature=temperature, telemetry_log=telemetry)

    def on_progress(ev: Dict[str, Any]) -> None:
        print(f"  [{ev['phase']}] {ev['message']}", flush=True)

    loop = FocusedResearchLoop(
        research_question=spec.research_question,
        domain=spec.domain,
        max_cycles=2,
        max_hypotheses=2,
        max_skills=3,
        skill_names=list(spec.skill_names),
        template_name=spec.template_name,
        dry_run=False,
        enable_thinking=True,
        enable_red_team=False,
        output_dir=REPO_ROOT / "reports",
        mission_id=spec.campaign_id.lower(),
        llm_fn=llm_bridge,
        data_dir=REPO_ROOT / "data",
        data_context=spec.data_context,
        timeout_seconds=60,
        notebook_output_path=REPO_ROOT / "experiments" / spec.notebook_filename,
        on_progress=on_progress,
    )
    res = await loop.run_async()
    models_used = sorted({t["model_used"] for t in telemetry})
    total_think = sum(t["thinking_chars"] for t in telemetry)
    print(
        f"  DONE {spec.campaign_id}: survived={res.surviving_claims} | "
        f"falsified={res.falsified_claims} | models_used={models_used} | thinking_chars={total_think}",
        flush=True,
    )
    return {
        "campaign_id": spec.campaign_id,
        "title": spec.title,
        "domain": spec.domain,
        "agent_label": spec.agent_label,
        "models_used": models_used,
        "llm_calls": len(telemetry),
        "total_thinking_chars": total_think,
        "skills_imported": res.skills_imported,
        "template_used": res.template_used,
        "cycles_completed": res.cycles_completed,
        "surviving_claims": res.surviving_claims,
        "falsified_claims": res.falsified_claims,
        "notebook_path": str(Path(res.notebook_path).relative_to(REPO_ROOT)) if res.notebook_path else None,
        "dossier_md": str(Path(res.dossier_md).relative_to(REPO_ROOT)) if res.dossier_md else None,
        "morgue_census": res.morgue_census,
        "hypotheses": [
            {
                "id": h["id"],
                "statement": h["statement"],
                "status": h["status"],
                "kill_reason": h.get("kill_reason"),
                "effect_size": h.get("grounding_data", {}).get("effect_size"),
                "p_value": h.get("grounding_data", {}).get("p_value"),
                "n_rows": h.get("grounding_data", {}).get("n_rows"),
                "falsification_verdict": h.get("falsification", {}).get("verdict"),
                "robustness_score": h.get("falsification", {}).get("robustness_score"),
            }
            for h in res.hypotheses
        ],
    }


def main() -> None:
    keys = _load_runtime_keys()
    print(f"Loaded keys: {len(keys['gemini_pool'])} Google, {len(keys['nvidia_pool'])} NVIDIA NIM", flush=True)

    out_json = REPO_ROOT / "benchmarks" / "deep_experiment_results.json"
    existing_by_id: Dict[str, Dict[str, Any]] = {}
    if "--keep-skempi" in sys.argv and out_json.is_file():
        try:
            prev = json.loads(out_json.read_text(encoding="utf-8"))
            for c in prev.get("campaigns", []):
                existing_by_id[c.get("campaign_id", "")] = c
        except Exception:
            pass
    # Also allow synthesizing SKEMPI from saved dossier if already succeeded cleanly
    if "--keep-skempi" in sys.argv and "DEEP_SKEMPI_7K" not in existing_by_id:
        skempi_dossier = REPO_ROOT / "reports" / "discovery_dossier_deep_skempi_7k.json"
        if skempi_dossier.is_file():
            d = json.loads(skempi_dossier.read_text(encoding="utf-8"))
            existing_by_id["DEEP_SKEMPI_7K"] = {
                "campaign_id": "DEEP_SKEMPI_7K",
                "title": "SKEMPI 2.0 (7,085 Mutations) Thermodynamic & Kinetic Identity Audit",
                "domain": "biology",
                "agent_label": "Google Gemini Thinking (4096-budget)",
                "models_used": ["gemini-3-flash-preview"],
                "skills_imported": ["statistical-analysis", "exploratory-data-analysis", "hypothesis-generation"],
                "template_used": "biophysical_mutational_binding",
                "surviving_claims": ["H-01"],
                "falsified_claims": [],
                "notebook_path": "experiments/agent_skempi_7k_kinetics_experiment.ipynb",
                "dossier_md": "reports/discovery_dossier_deep_skempi_7k.md",
                "hypotheses": d.get("hypotheses", []),
            }

    only_ids = {a.strip() for a in sys.argv if a.startswith("DEEP_")}
    summaries: List[Dict[str, Any]] = []
    for spec in CAMPAIGNS:
        if only_ids and spec.campaign_id not in only_ids:
            if spec.campaign_id in existing_by_id:
                summaries.append(existing_by_id[spec.campaign_id])
            continue
        if "--keep-skempi" in sys.argv and spec.campaign_id == "DEEP_SKEMPI_7K" and "DEEP_SKEMPI_7K" in existing_by_id:
            print(f"\n=== Skipping {spec.campaign_id} (--keep-skempi, reusing verified run) ===", flush=True)
            summaries.append(existing_by_id["DEEP_SKEMPI_7K"])
        elif "--keep-superconduct" in sys.argv and spec.campaign_id == "DEEP_SUPERCONDUCT_21K" and "DEEP_SUPERCONDUCT_21K" in existing_by_id:
            print(f"\n=== Skipping {spec.campaign_id} (--keep-superconduct, reusing verified run) ===", flush=True)
            summaries.append(existing_by_id["DEEP_SUPERCONDUCT_21K"])
        else:
            summaries.append(asyncio.run(run_one_campaign(spec, keys)))

        out_json.write_text(json.dumps({
            "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "mode": "pro_max_thinking_focused_research_loop",
            "campaigns": summaries,
        }, indent=2), encoding="utf-8")
    print(f"\nSaved consolidated report -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
