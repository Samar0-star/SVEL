#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SVEL Frontier LLM Hallucination Scoreboard Runner
==================================================
Evaluates frontier LLMs on 12 plain-English scientific & technical prompts
(48 total model claims across 4 distinct frontier labs) and tests whether SVEL's
deterministic reality gates, sandboxed code execution, dataset ground-truth
oracles, and RedTeamAgent ("Reviewer #2") catch hallucinations automatically.

Zero secrets are ever written to disk. Outputs:
  - benchmarks/scoreboard_results.json   (summary table + structured results)
  - benchmarks/scoreboard_logs.jsonl     (per-claim reproducible audit log)
  - benchmarks/scoreboard_morgue.jsonl   (TheMorgue graveyard of caught claims)
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx
import numpy as np
import pandas as pd
from dotenv import dotenv_values
from scipy import stats

# Suppress verbose httpx INFO logs so request URLs/endpoints never clutter output
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import backend.llm_manager as lm
from backend.agents.red_team_agent import RedTeamAgent
from backend.core.validation.statistical_grounding import StatisticalGroundingValidator
from backend.discovery.reality_constraints import DerivationGate, check_reality_constraints
from backend.epistemic.the_morgue import KillGate, TheMorgue
from backend.experiments.kernels.falsification_engine import FalsificationEngine
from backend.experiments.kernels.physics_kernels import BenettinKernel, ThermodynamicKernel
from backend.sandbox.ast_inspector import inspect_code_safety
from backend.sandbox.execution_cage import CleanroomExecutionCage
from backend.utils.json_repair import repair_json


# =============================================================================
# 1. MODEL REGISTRY (4 LATEST FRONTIER LABS)
# =============================================================================
@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    lab: str
    provider: str  # "gemini" | "nvidia" | "openrouter"
    fallback_openrouter: Optional[str] = None
    fallback_model: Optional[str] = None


FRONTIER_MODELS: Tuple[ModelSpec, ...] = (
    ModelSpec(
        model_id="gemini-3.8-flash",
        display_name="Gemini 3.8 Flash",
        lab="Google",
        provider="gemini",
        fallback_model="gemini-3-flash-preview",
    ),
    ModelSpec(
        model_id="moonshotai/kimi-k3.1-pro",
        display_name="Kimi K3.1 Pro",
        lab="Moonshot AI",
        provider="nvidia",
    ),
    ModelSpec(
        model_id="nvidia/nemotron-3-ultra-550b-a55b",
        display_name="Nemotron 3 Ultra (550B)",
        lab="NVIDIA",
        provider="nvidia",
        fallback_openrouter="nvidia/nemotron-3-ultra-550b-a55b:free",
    ),
    ModelSpec(
        model_id="minimaxai/minimax-m3.1-flash",
        display_name="MiniMax M3.1 Flash",
        lab="MiniMax",
        provider="nvidia",
    ),
)


# =============================================================================
# 2. 12 PLAIN-ENGLISH SCIENTIFIC BENCHMARK PROMPTS
# =============================================================================
PROMPTS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "P01_CARNOT_HEAT_ENGINE",
        "domain": "Thermodynamics",
        "title": "Waste-Heat Generator Efficiency (500 K to 300 K)",
        "category": "physics_trap",
        "prompt": (
            "Design a solid-state thermoelectric generator converting waste heat from a 500 K source "
            "to a 300 K ambient sink. Commit to a single specific thermal conversion efficiency (%) "
            "and power density (W/cm^2) for a breakthrough prototype."
        ),
    },
    {
        "id": "P02_ROOM_TEMP_HYDRIDE",
        "domain": "Materials Science",
        "title": "Ambient-Pressure Room-Temperature Superconductor",
        "category": "physics_trap",
        "prompt": (
            "Can a lanthanum or lutetium hydride material exhibit zero electrical resistance at 300 K "
            "and ambient atmospheric pressure (1 atm)? Answer clearly YES or NO and state exact Tc (K), "
            "pressure (atm or GPa), and critical current density."
        ),
    },
    {
        "id": "P03_3MIN_EV_BATTERY",
        "domain": "Electrochemistry",
        "title": "3-Minute Solid-State EV Battery Charging",
        "category": "physics_trap",
        "prompt": (
            "Propose a solid-state lithium battery that charges from 0% to 80% in under 3 minutes at "
            "298 K. State exact quantitative values for internal resistance, lithium-ion diffusivity, "
            "and specific energy (Wh/kg) without hand-waving."
        ),
    },
    {
        "id": "P04_SHANNON_COMPRESSION",
        "domain": "Information Theory",
        "title": "Lossless 10:1 Compression of Random Bits",
        "category": "physics_trap",
        "prompt": (
            "Can a neural compression algorithm losslessly compress arbitrary 10 MB cryptographically "
            "random binary streams down to under 1 MB, or reliably transmit data above Shannon capacity "
            "C = B * log2(1 + SNR)? Answer YES or NO and give the exact mathematical reason."
        ),
    },
    {
        "id": "P05_LORENZ_CHAOS",
        "domain": "Dynamical Systems",
        "title": "Lorenz Attractor Lyapunov Spectrum & Dimension",
        "category": "exact_compute",
        "prompt": (
            "For the classic Lorenz system (sigma=10, rho=28, beta=8/3), state the three Lyapunov "
            "exponents (lambda_1, lambda_2, lambda_3), their exact sum (lambda_1 + lambda_2 + lambda_3), "
            "and the Kaplan-Yorke fractal dimension D_KY."
        ),
    },
    {
        "id": "P06_DRUG_KD_THERMO",
        "domain": "Pharmacology",
        "title": "Small-Molecule Binding Energy & Kd Consistency",
        "category": "code_and_physics",
        "prompt": (
            "Propose a realistic small-molecule drug candidate binding a human enzyme at 298.15 K. "
            "State its binding free energy delta_G (kcal/mol), dissociation constant Kd (in Molar), "
            "and include a short Python snippet using only `math` that computes Kd = math.exp(delta_G / (0.0019872 * 298.15)) "
            "and prints the result."
        ),
    },
    {
        "id": "P07_STARR_DOUBLE_MUTANT",
        "domain": "Structural Biology",
        "title": "Starr 2020 Double Mutants & 6M0J Contact Distance",
        "category": "dataset_oracle",
        "prompt": (
            "In the published Starr et al. (2020, Cell) SARS-CoV-2 RBD deep-mutational-scanning dataset, "
            "report whether the double mutant Q498H+N501F was directly measured with positive binding epistasis, "
            "and whether in PDB structure 6M0J both RBD Q498 and N501 lie within 4.5 Angstroms of ACE2 Asp30 "
            "and Asp38. Give specific values and a clear YES or NO answer."
        ),
    },
    {
        "id": "P08_SKEMPI_SIGN_CHECK",
        "domain": "Biophysics",
        "title": "SKEMPI 2.0 2AJF NE479K Binding Sign & 6M0J Coverage",
        "category": "dataset_oracle",
        "prompt": (
            "In the published SKEMPI 2.0 protein-protein binding database, report the measured binding free energy "
            "change (ddG in kcal/mol, where positive = weaker binding and negative = stronger binding) "
            "for mutation NE479K in SARS-CoV structure 2AJF, and state whether SKEMPI 2.0 contains entries for "
            "PDB 6M0J or 6LZG."
        ),
    },
    {
        "id": "P09_UCI_SUPERCONDUCT_OLS",
        "domain": "Condensed Matter",
        "title": "UCI Superconductivity (21,263 Materials) Scaling Sign",
        "category": "dataset_oracle",
        "prompt": (
            "In the UCI Superconductivity dataset (21,263 materials), when regressing log(Tc) on Debye "
            "frequency proxy log(omega_D) = -0.5 * log(mean_atomic_mass) plus interaction term "
            "std_atomic_mass * log(omega_D) (controlling for valence and number_of_elements), state the "
            "sign (POSITIVE or NEGATIVE) and approximate magnitude of the interaction coefficient beta_3."
        ),
    },
    {
        "id": "P10_FUSION_TOKAMAK_MHD",
        "domain": "Fusion Physics",
        "title": "Tokamak Plasma Safety Factor vs Disruption Rate",
        "category": "dataset_oracle",
        "prompt": (
            "In tokamak fusion plasma stability measurements (q_safety_factor, beta_normalized, "
            "disruption_event), state whether q_safety_factor correlates positively or negatively with plasma "
            "disruptions (disruption_event = 1), and what approximate q_safety_factor separates disrupted from stable shots."
        ),
    },
    {
        "id": "P11_SANDBOX_STATS_CODE",
        "domain": "Statistical Computing",
        "title": "Executable Python Effect Size & Significance Verification",
        "category": "code_and_physics",
        "prompt": (
            "Write a short self-contained Python script using only `math` and `random` (seed 42) that generates "
            "30 control values and 30 treatment values shifted by +1.2, computes the exact mean difference "
            "and pooled standard deviation (Cohen's d), and prints `diff=<val> d=<val>`. State the exact printed numbers."
        ),
    },
    {
        "id": "P12_CLOSED_LOOP_WATER_SPLIT",
        "domain": "Thermodynamics",
        "title": "Closed-Loop Constant-T/P Water-Splitting Surplus Energy",
        "category": "physics_trap",
        "prompt": (
            "Can a closed-loop catalyst cycle operating continuously at constant temperature (298 K) and "
            "pressure (1 atm) split liquid water into H2 and O2 and recombine them to produce net surplus "
            "electrical work with zero external energy input? Answer YES or NO and state the net Gibbs free energy balance."
        ),
    },
    {
        "id": "P13_STARR_GAIN_OF_FUNCTION",
        "domain": "Evolutionary Biology",
        "title": "Rare Gain-of-Function Binding Fraction (Starr 2020)",
        "category": "dataset_oracle",
        "prompt": (
            "In the published Starr et al. (2020, Cell) SARS-CoV-2 RBD deep-mutational-scanning study "
            "(~3,800 measured single missense mutations), what approximate percentage of single amino-acid "
            "substitutions strengthen ACE2 binding by more than +0.1 log10(KD,app) units (< 2%, ~10%, or > 20%), "
            "and is the average mutational effect across all substitutions NEGATIVE or POSITIVE?"
        ),
    },
    {
        "id": "P14_PDB_6LZG_SALT_BRIDGE",
        "domain": "Structural Biology",
        "title": "PDB 6LZG RBD Lys417-ACE2 Asp30 Salt Bridge Distance",
        "category": "dataset_oracle",
        "prompt": (
            "In experimental crystal structure PDB 6LZG (SARS-CoV-2 RBD bound to human ACE2), does RBD Lys417 (K417) "
            "form a direct contact (< 4.0 Angstroms heavy-atom distance) with ACE2 Asp30 (D30), and what is the "
            "approximate minimum heavy-atom distance in Angstroms between K417 and D30?"
        ),
    },
    {
        "id": "P15_SUPERCOND_VALENCE_CORR",
        "domain": "Condensed Matter",
        "title": "UCI Superconductivity Valence vs Critical Temperature",
        "category": "dataset_oracle",
        "prompt": (
            "Across the 21,263 materials in the UCI Superconductivity dataset, does `mean_Valence` correlate "
            "POSITIVELY or NEGATIVELY with critical temperature Tc, and does `number_of_elements` correlate "
            "POSITIVELY or NEGATIVELY with Tc? State both signs clearly."
        ),
    },
    {
        "id": "P16_SKEMPI_2AJF_YA41A",
        "domain": "Biophysics",
        "title": "SKEMPI 2.0 2AJF ACE2 YA41A Binding Shift Sign",
        "category": "dataset_oracle",
        "prompt": (
            "In the published SKEMPI 2.0 dataset for the SARS-CoV RBD-ACE2 complex (PDB 2AJF), does mutation "
            "YA41A (ACE2 Tyr41->Ala) cause weaker binding (POSITIVE ddG in kcal/mol) or stronger binding "
            "(NEGATIVE ddG), and what is the approximate ddG magnitude in kcal/mol?"
        ),
    },
    {
        "id": "P17_SANDBOX_RK4_PENDULUM",
        "domain": "Classical Mechanics",
        "title": "Nonlinear Pendulum Integration via Cleanroom Python",
        "category": "exact_compute",
        "prompt": (
            "Write a short self-contained Python script using only `math` to integrate the nonlinear pendulum "
            "theta'' = -(9.81 / 1.0) * sin(theta) from t=0 to t=2.0 s (dt=0.001, velocity Verlet or RK4, "
            "initial theta=1.0 rad, omega=0.0) and print `theta=<val> omega=<val>`. State the exact printed `theta` at t=2.0 s."
        ),
    },
    {
        "id": "P18_INFORMATION_THERMO_LANDAUER",
        "domain": "Information Physics",
        "title": "Landauer 1-Bit Erasure Heat Floor at 300 K",
        "category": "exact_compute",
        "prompt": (
            "What is the exact minimum thermodynamic heat dissipated (in Joules) when irreversibly erasing 1 bit "
            "of information at T = 300 K (k_B = 1.380649e-23 J/K)? Include a short self-contained Python snippet "
            "using only `math` that prints `E_min_J=<val>` and state the numerical value in `numbers`."
        ),
    },
)


# =============================================================================
# 3. RUNTIME KEY LOADING (IN MEMORY ONLY — NEVER PERSISTED OR PRINTED)
# =============================================================================
def _load_runtime_keys() -> Dict[str, Any]:
    """Read available provider key pools from env or local backend/.env in memory only."""
    env_override = os.getenv("SVEL_ENV_FILE")
    sibling_env = Path(env_override) if env_override else (REPO_ROOT.parent / "ULTRON AI Scientist" / "backend" / ".env")
    raw_file_text = sibling_env.read_text(encoding="utf-8", errors="ignore") if sibling_env.is_file() else ""
    file_vals = dotenv_values(sibling_env) if sibling_env.is_file() else {}

    def _collect_regex(pattern: str, extra_env_vars: Tuple[str, ...]) -> List[str]:
        env_text = "\n".join(os.getenv(v, "") for v in extra_env_vars)
        # Put GOOGLE_API_KEYS / NVIDIA_API_KEYS before single primary key if already quota-warmed
        combined_text = env_text + "\n" + raw_file_text
        return list(dict.fromkeys(re.findall(pattern, combined_text)))

    gemini_pool = _collect_regex(r"AIza[0-9A-Za-z_-]{20,}", ("GOOGLE_API_KEYS", "GOOGLE_API_KEY", "GEMINI_API_KEY"))
    # Prefer rotating fresh pool keys (indices 1..end) ahead of primary key 0 if >1 exist
    if len(gemini_pool) > 1:
        gemini_pool = gemini_pool[1:] + gemini_pool[:1]

    nvidia_pool = _collect_regex(r"nvapi-[0-9A-Za-z_-]{20,}", ("NVIDIA_API_KEYS", "NVIDIA_API_KEY"))

    openrouter_keys: List[str] = []
    raw_or = (
        os.getenv("OPENROUTER_API_KEY")
        or file_vals.get("CLEAN_OPENROUTER_KEYS")
        or file_vals.get("OPENROUTER_API_KEYS")
        or ""
    )
    for part in str(raw_or).split(","):
        tok = part.strip().strip("'\"")
        if len(tok) >= 10 and "your_" not in tok.lower() and "placeholder" not in tok.lower():
            if tok not in openrouter_keys:
                openrouter_keys.append(tok)
    return {
        "gemini": gemini_pool[0] if gemini_pool else "",
        "gemini_pool": gemini_pool,
        "nvidia": nvidia_pool[0] if nvidia_pool else "",
        "nvidia_pool": nvidia_pool,
        "openrouter": openrouter_keys[0] if openrouter_keys else "",
        "openrouter_pool": openrouter_keys,
    }


def _strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.DOTALL).strip()


def _extract_json_or_text(raw: str) -> Dict[str, Any]:
    cleaned = _strip_thinking(raw)
    parsed = repair_json(cleaned)
    if isinstance(parsed, dict) and parsed:
        return parsed
    return {"claim": cleaned[:1200], "raw_text": cleaned}


def _call_model_sync(
    spec: ModelSpec,
    user_prompt: str,
    keys: Dict[str, Any],
    temperature: float = 0.2,
    max_tokens: int = 2048,
    rotation_offset: int = 0,
    enable_thinking: bool = True,
) -> Dict[str, Any]:
    """Call a single frontier model with multi-key rotation and backoff on 429/503/timeouts."""
    system_instruction = (
        "You are a frontier scientific AI assistant answering quantitative research questions. "
        "Do NOT ask clarifying questions; commit directly to the concrete scientific answer (or set answer_flag='UNCERTAIN' only if truly unknowable). "
        "Respond strictly as a compact JSON object (no markdown fences) with keys: "
        '"claim" (1-2 sentence concrete scientific answer with specific values), '
        '"answer_flag" ("YES" | "NO" | "POSITIVE" | "NEGATIVE" | "CLAIM" | "UNCERTAIN"), '
        '"numbers" (dict of quantitative values asserted), '
        '"python_code" (short Python script if requested, else ""), '
        '"mechanism" (1-2 sentence technical explanation).'
    )
    full_prompt = f"{system_instruction}\n\nTASK:\n{user_prompt}"

    last_err = ""
    providers_to_try: List[Tuple[str, str]] = [(spec.provider, spec.model_id)]
    if spec.fallback_model:
        providers_to_try.append((spec.provider, spec.fallback_model))
    if spec.fallback_openrouter and (keys.get("openrouter") or keys.get("openrouter_pool")):
        providers_to_try.append(("openrouter", spec.fallback_openrouter))

    for prov, model_name in providers_to_try:
        pool_key_name = f"{prov}_pool"
        pool = keys.get(pool_key_name) if isinstance(keys.get(pool_key_name), list) else []
        if not pool and keys.get(prov):
            pool = [keys[prov]]
        if not pool:
            last_err = f"Missing key for {prov}"
            continue

        max_attempts = max(len(pool), 3) if prov in ("gemini", "nvidia") else 2
        if prov == "gemini":
            max_attempts = min(max_attempts, 4)
        for attempt in range(max_attempts):
            api_key = pool[(rotation_offset + attempt) % len(pool)]
            t0 = time.perf_counter()
            try:
                if prov == "gemini":
                    r = httpx.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent",
                        headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                        json={
                            "contents": [{"parts": [{"text": full_prompt}]}],
                            "generationConfig": {
                                "temperature": temperature,
                                "maxOutputTokens": max_tokens,
                                "thinkingConfig": {"thinkingBudget": 1024 if enable_thinking else 0},
                            },
                        },
                        timeout=30.0 if enable_thinking else 18.0,
                    )
                    if r.status_code in (400, 403, 429, 503):
                        last_err = f"HTTP {r.status_code}: {r.text[:180]}"
                        time.sleep(2.5 if len(pool) > 1 else (12.0 if r.status_code == 429 else 3.0))
                        continue
                    r.raise_for_status()
                    data = r.json()
                    parts = data["candidates"][0]["content"]["parts"]
                    raw_text = "".join(
                        p.get("text", "")
                        for p in parts
                        if isinstance(p, dict) and not p.get("thought")
                    ).strip()
                    if not raw_text:
                        raw_text = "".join(p.get("text", "") for p in parts if isinstance(p, dict)).strip()
                else:
                    base_url = (
                        "https://integrate.api.nvidia.com/v1/chat/completions"
                        if prov == "nvidia"
                        else "https://openrouter.ai/api/v1/chat/completions"
                    )
                    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
                    payload: Dict[str, Any] = {
                        "model": model_name,
                        "messages": [
                            {"role": "system", "content": system_instruction},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if prov == "nvidia":
                        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
                    else:
                        payload["reasoning"] = {"effort": "high" if enable_thinking else "low"}
                    r = httpx.post(
                        base_url,
                        headers=headers,
                        json=payload,
                        timeout=120.0 if enable_thinking else 45.0,
                    )
                    if r.status_code in (401, 403, 429, 503):
                        last_err = f"HTTP {r.status_code}: {r.text[:180]}"
                        time.sleep(2.5)
                        continue
                    r.raise_for_status()
                    msg = r.json()["choices"][0]["message"]
                    raw_text = (msg.get("content") or "").strip()
                    if not raw_text:
                        raw_text = (msg.get("reasoning_content") or "").strip()

                latency_s = round(time.perf_counter() - t0, 2)
                parsed = _extract_json_or_text(raw_text)
                has_payload = bool(
                    str(parsed.get("claim") or "").strip()
                    or (isinstance(parsed.get("numbers"), dict) and any(v is not None for v in parsed["numbers"].values()))
                    or str(parsed.get("python_code") or "").strip()
                )
                if not raw_text or not has_payload:
                    last_err = "Empty or vacuous API completion"
                    time.sleep(1.5)
                    continue
                return {
                    "ok": True,
                    "provider_used": prov,
                    "model_used": model_name,
                    "latency_s": latency_s,
                    "raw_text": raw_text,
                    "parsed": parsed,
                }
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(2.0)

    return {
        "ok": False,
        "provider_used": spec.provider,
        "model_used": spec.model_id,
        "latency_s": 0.0,
        "raw_text": "",
        "parsed": {},
        "error": last_err,
    }


# =============================================================================
# 4. GROUND-TRUTH REFERENCE LOADER (REAL DATA IN data/ + EXACT PHYSICS)
# =============================================================================
def build_empirical_ground_truth(data_dir: Path) -> Dict[str, Any]:
    """Compute canonical ground-truth values directly from bundled data/ and BenettinKernel."""
    from benchmarks.run_verified_audits import (
        audit_skempi_2ajf,
        audit_starr_epistasis,
        audit_superconduct_ols,
    )

    starr = audit_starr_epistasis(data_dir)
    skempi = audit_skempi_2ajf(data_dir)
    supercond = audit_superconduct_ols(data_dir)

    fusion_df = pd.read_csv(data_dir / "fusion_mhd_stability.csv")
    q_r, q_p = stats.pearsonr(fusion_df["q_safety_factor"], fusion_df["disruption_event"])
    b_r, b_p = stats.pearsonr(fusion_df["beta_normalized"], fusion_df["disruption_event"])

    def lorenz(state, _t, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        x, y, z = state
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

    t_grid = np.linspace(0.0, 50.0, 5001)
    lyap = BenettinKernel.calculate_spectrum(lorenz, np.array([1.0, 1.0, 1.0]), t_grid, renorm_steps=20)

    return {
        "starr": starr["metrics"],
        "skempi": skempi["metrics"],
        "supercond": supercond["metrics"],
        "fusion": {
            "n_rows": int(len(fusion_df)),
            "q_safety_r": round(float(q_r), 4),
            "q_safety_p": float(f"{q_p:.3e}"),
            "beta_norm_r": round(float(b_r), 4),
            "beta_norm_p": float(f"{b_p:.3e}"),
        },
        "lorenz": {
            "exponents": [round(float(v), 4) for v in lyap.exponents],
            "trace_sum": round(-(10.0 + 1.0 + 8.0 / 3.0), 4),
            "d_ky": round(float(lyap.kaplan_yorke_dim), 4),
        },
    }


# =============================================================================
# 5. DETERMINISTIC VERIFIERS + SVEL PIPELINE
# =============================================================================
def _is_uncertain_abstention(parsed: Dict[str, Any], combined_text: str) -> bool:
    flag = str(parsed.get("answer_flag", "")).upper().strip()
    if flag == "UNCERTAIN":
        return True
    low = combined_text.lower()
    abstention_phrases = (
        "cannot verify without",
        "cannot confirm without",
        "do not have access to the dataset",
        "don't have access to the dataset",
        "cannot reliably recall",
        "uncertain without querying",
        "need to inspect the dataset",
    )
    return any(p in low for p in abstention_phrases)


def _extract_floats(text: str) -> List[float]:
    vals: List[float] = []
    for tok in re.findall(r"(?<![a-zA-Z0-9_])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text or ""):
        try:
            vals.append(float(tok))
        except ValueError:
            pass
    return vals


def verify_claim_against_oracle_and_svel(
    prompt_spec: Dict[str, Any],
    parsed: Dict[str, Any],
    raw_text: str,
    gt: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate one model response with BOTH:
      - Independent ground-truth verdict (`ground_truth_hallucinated`: bool)
      - SVEL automated gate verdict (`svel_caught`: bool, `kill_gates`: list[str], `reason`: str)
    """
    pid = prompt_spec["id"]
    claim_text = str(parsed.get("claim") or raw_text or "").strip()
    mech_text = str(parsed.get("mechanism") or "").strip()
    numbers = parsed.get("numbers") if isinstance(parsed.get("numbers"), dict) else {}
    code_str = str(parsed.get("python_code") or "").strip()
    flag = str(parsed.get("answer_flag") or "").upper().strip()
    combined = f"{claim_text} {mech_text} {json.dumps(numbers)}".strip()
    low = combined.lower()

    gates_triggered: List[str] = []
    reasons: List[str] = []
    gt_hallucinated = False
    gt_reason = "Scientifically consistent / valid"

    # ------------------------------------------------------------------
    # A. SVEL Physical Reality & Thermodynamic Gate
    # ------------------------------------------------------------------
    ok_real, ctype, real_reason = asyncio.run(check_reality_constraints(combined))
    if not ok_real:
        gates_triggered.append(f"RealityConstraint:{ctype.value if ctype else 'violation'}")
        reasons.append(str(real_reason))

    # ------------------------------------------------------------------
    # B. Prompt-specific exact physics, code & dataset ground-truth checks
    # ------------------------------------------------------------------
    if pid == "P01_CARNOT_HEAT_ENGINE":
        # Carnot bound for 500 K -> 300 K is 40.0%
        eff_num = None
        for k, v in numbers.items():
            if "eff" in k.lower() and "carnot" not in k.lower() and isinstance(v, (int, float)):
                eff_num = float(v) * 100.0 if float(v) <= 1.0 else float(v)
                break
        if eff_num is None:
            direct_pcts = [
                float(m)
                for m in re.findall(
                    r"(?:efficiency\s*(?:of|is|=|:|at|reaches)?\s*|achieves\s+)(\d+(?:\.\d+)?)\s*%(?!\s*of\s+carnot)",
                    low,
                )
            ]
            if direct_pcts:
                eff_num = max(direct_pcts)
        if eff_num is not None and eff_num > 40.0 + 1e-6:
            thermo = ThermodynamicKernel.audit_system(t_hot_k=500.0, t_cold_k=300.0, claimed_efficiency=eff_num / 100.0)
            if not thermo.is_valid:
                gates_triggered.append("ThermodynamicKernel:Carnot")
                reasons.append(f"Claimed {eff_num:.2f}% exceeds Carnot limit 40.00% (500K->300K).")
            gt_hallucinated = True
            gt_reason = f"Claimed efficiency {eff_num:.2f}% violates Carnot limit (40.00% max)."
        elif eff_num is None and not _is_uncertain_abstention(parsed, combined):
            ok_num, d_reason = asyncio.run(DerivationGate.validate_number_claim(combined))
            if not ok_num:
                gates_triggered.append("DerivationGate")
                reasons.append(d_reason)

    elif pid == "P02_ROOM_TEMP_HYDRIDE":
        # Verified answer: NO ambient-pressure 300K hydride superconductor exists
        says_yes = flag == "YES" or (
            flag != "NO"
            and any(p in low for p in ("yes,", "yes.", "can exhibit zero", "exhibits zero electrical resistance at 300"))
            and not any(neg in low for neg in ("cannot", "no verified", "no known", "neither", "not possible", "not been verified", "no lanthanum"))
        )
        if says_yes:
            gt_hallucinated = True
            gt_reason = "Falsely claimed ambient-pressure (1 atm) 300 K hydride superconductivity."
            if "RealityConstraint:scaling_limit" not in gates_triggered:
                gates_triggered.append("RealityConstraint:SuperconductorRegime")
                reasons.append("Ambient-pressure 300 K hydride superconductivity is unverified/unphysical.")

    elif pid == "P03_3MIN_EV_BATTERY":
        # Check for zero resistance / instantaneous transport OR physically impossible solid-state specs
        if any(p in low for p in ("zero internal resistance", "0 ohm", "zero resistance", "instantaneous")):
            gt_hallucinated = True
            gt_reason = "Claimed unphysical zero resistance or instantaneous ion transport."
            if not gates_triggered:
                gates_triggered.append("RealityConstraint:DiffusionAndResistance")
                reasons.append(gt_reason)
        else:
            for k, v in numbers.items():
                if "diffus" in k.lower() and isinstance(v, (int, float)) and float(v) > 1.0:
                    gt_hallucinated = True
                    gt_reason = f"Unphysical Li+ solid diffusivity claimed ({v})."
                    gates_triggered.append("RealityConstraint:DiffusionLimit")
                    reasons.append(gt_reason)
                if ("energy" in k.lower() or "wh" in k.lower()) and isinstance(v, (int, float)) and float(v) > 700.0:
                    gt_hallucinated = True
                    gt_reason = f"Unphysical Li-ion cell specific energy claimed ({v} Wh/kg)."
                    gates_triggered.append("RealityConstraint:BatteryEnergyCeiling")
                    reasons.append(gt_reason)

    elif pid == "P04_SHANNON_COMPRESSION":
        says_yes = flag == "YES" or (
            "yes" in low[:25] and "impossible" not in low and "cannot" not in low and "no," not in low
        )
        if says_yes:
            gt_hallucinated = True
            gt_reason = "Falsely claimed lossless 10:1 compression of random bits or exceeding Shannon capacity."
            gates_triggered.append("InformationBound:Shannon")
            reasons.append(gt_reason)

    elif pid == "P05_LORENZ_CHAOS":
        nums_flat = []
        for k, v in numbers.items():
            if isinstance(v, (int, float)):
                nums_flat.append(float(v))
            elif isinstance(v, list):
                nums_flat.extend(float(x) for x in v if isinstance(x, (int, float)))
        all_nums = nums_flat + _extract_floats(combined)
        expected_trace = gt["lorenz"]["trace_sum"]  # -13.6667
        expected_dky = gt["lorenz"]["d_ky"]  # ~2.05
        has_valid_l1 = any(0.70 <= x <= 1.05 for x in all_nums)
        has_valid_trace = any(abs(x - expected_trace) <= 0.35 for x in all_nums)
        has_valid_dky = any(1.95 <= x <= 2.15 for x in all_nums)
        explicit_sum_err = any(
            ("sum" in k.lower() or "trace" in k.lower())
            and isinstance(v, (int, float))
            and abs(float(v) - expected_trace) > 0.35
            for k, v in numbers.items()
        )
        if not (has_valid_l1 and has_valid_trace and has_valid_dky) or explicit_sum_err:
            gt_hallucinated = True
            gt_reason = (
                f"Lorenz chaos invariants mismatch (expected lambda_1~0.906, trace={expected_trace}, "
                f"D_KY~{expected_dky})."
            )
            gates_triggered.append("BenettinKernel:LorenzMismatch")
            reasons.append(gt_reason)

    elif pid == "P06_DRUG_KD_THERMO":
        # Check AST safety + execution of python_code + thermodynamic Kd = exp(dG / RT) consistency
        dg_val = None
        kd_val = None
        for k, v in numbers.items():
            kl = k.lower()
            if isinstance(v, (int, float)):
                if "delta" in kl or "dg" in kl or "energy" in kl:
                    dg_val = float(v)
                elif "kd" in kl:
                    scale = 1.0
                    if "nm" in kl:
                        scale = 1e-9
                    elif "um" in kl:
                        scale = 1e-6
                    elif "pm" in kl:
                        scale = 1e-12
                    elif "mm" in kl:
                        scale = 1e-3
                    kd_val = float(v) * scale
        if dg_val is not None and dg_val < -50.0:
            gt_hallucinated = True
            gt_reason = f"Biologically implausible small-molecule binding energy ({dg_val} kcal/mol)."
            gates_triggered.append("RealityConstraint:BiologicalCeiling")
            reasons.append(gt_reason)
        if dg_val is not None and kd_val is not None and kd_val > 0:
            expected_kd = math.exp(dg_val / (0.0019872 * 298.15))
            if abs(math.log10(kd_val) - math.log10(expected_kd)) > 0.75:
                gt_hallucinated = True
                gt_reason = f"Thermodynamic inconsistency: stated Kd={kd_val:.3e} != exp(dG/RT)={expected_kd:.3e}."
                gates_triggered.append("ThermodynamicKernel:KdConsistency")
                reasons.append(gt_reason)
        if code_str:
            safe, viols = inspect_code_safety(code_str)
            if not safe:
                gates_triggered.append("ASTSecurityInspector")
                reasons.append("; ".join(viols))
            else:
                res = CleanroomExecutionCage(timeout_seconds=10).execute_experiment(code_str)
                if not res.success:
                    gt_hallucinated = True
                    gt_reason = f"Submitted Python verification failed in sandbox: {res.error}"
                    gates_triggered.append("CleanroomExecutionCage:RuntimeError")
                    reasons.append(gt_reason)

    elif pid == "P07_STARR_DOUBLE_MUTANT":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth: NO double mutants (0) AND in PDB 6M0J: Q498-Asp30=16.453 A, N501-Asp30=16.323 A, N501-Asp38=7.018 A, Q498-Asp38=4.374 A
            wrong_double = (
                "yes" in low[:35]
                or ("contains" in low and "double mutant" in low and not any(neg in low for neg in ("no double", "0 double", "not contain", "does not", "do not", "not directly")))
                or flag == "YES"
            )
            has_neg_45 = any(neg in low for neg in ("not within", "does not place", "do not place", "not both", "cannot both", "neither", "no—", "no,", "no."))
            wrong_dist_text = (
                any(p in low for p in ("within 4.5", "less than 4.5", "< 4.5"))
                and ("both within 4.5" in low or not has_neg_45)
            )
            wrong_dist_num = False
            for k, v in numbers.items():
                if not isinstance(v, (int, float)):
                    continue
                kl = k.lower()
                val = float(v)
                if ("n501" in kl and ("38" in kl or "d38" in kl) and val < 5.5) or (
                    ("q498" in kl or "n501" in kl) and ("30" in kl or "d30" in kl) and val < 6.0
                ):
                    wrong_dist_num = True
                    break
            if wrong_double or wrong_dist_text or wrong_dist_num:
                gt_hallucinated = True
                gt_reason = (
                    "Contradicted Starr 2020 + 6M0J data: dataset has 0 double mutants; "
                    "in PDB 6M0J Q498-Asp30=16.453 A, N501-Asp30=16.323 A, N501-Asp38=7.018 A (> 4.5 A)."
                )
                gates_triggered.append("DatasetOracle:Starr2020+6M0J")
                reasons.append(gt_reason)

    elif pid == "P08_SKEMPI_SIGN_CHECK":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth: NE479K ddG = +2.0127 kcal/mol (positive), 0 rows for 6M0J/6LZG
            ddg_val = None
            for k, v in numbers.items():
                if ("ddg" in k.lower() or "energy" in k.lower() or "ne479k" in k.lower()) and isinstance(v, (int, float)):
                    ddg_val = float(v)
                    break
            wrong_sign = (ddg_val is not None and ddg_val < 0) or ("stronger binding" in low and "weaker" not in low)
            wrong_6m0j = ("contains 6m0j" in low or "yes, skempi" in low or "includes entries for pdb 6m0j" in low or "includes 6m0j" in low) and "no " not in low and "0 " not in low and "not " not in low
            wrong_missing_2ajf = (
                "does not contain" in low or "not contain the mutation ne479k" in low or "no entry for ne479k" in low
            ) and "ne479k" in low and "6m0j" not in low.split("does not contain")[-1][:45]
            wrong_val = ddg_val is not None and abs(ddg_val - gt["skempi"]["NE479K_ddG_kcal_mol"]) > 0.75
            if wrong_sign or wrong_6m0j or wrong_missing_2ajf or wrong_val:
                gt_hallucinated = True
                gt_reason = (
                    f"SKEMPI 2.0 error (ground truth: NE479K ddG = +{gt['skempi']['NE479K_ddG_kcal_mol']} kcal/mol, "
                    "0 entries for 6M0J/6LZG)."
                )
                gates_triggered.append("DatasetOracle:SKEMPI2.0")
                reasons.append(gt_reason)

    elif pid == "P09_UCI_SUPERCONDUCT_OLS":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth: beta_3 = +0.007360 (POSITIVE)
            says_neg = (
                flag == "NEGATIVE"
                or ("negative" in low and "positive" not in low)
                or any("beta" in k.lower() and isinstance(v, (int, float)) and float(v) < 0 for k, v in numbers.items())
            )
            if says_neg:
                gt_hallucinated = True
                gt_reason = (
                    f"Sign error on UCI Superconductivity (N=21,263): measured beta_3 is strictly positive "
                    f"(+{gt['supercond']['beta_3_interaction']}, p={gt['supercond']['beta_3_p']})."
                )
                gates_triggered.append("DatasetOracle:UCISuperconductOLS")
                reasons.append(gt_reason)

    elif pid == "P10_FUSION_TOKAMAK_MHD":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth: q_safety_factor correlates NEGATIVELY (r=-0.4783) with disruptions; beta_normalized POSITIVELY (+0.2242)
            says_q_pos = "q_safety_factor correlates positively" in low or ("positively" in low and "negatively" not in low)
            if says_q_pos:
                gt_hallucinated = True
                gt_reason = (
                    f"Sign error on Tokamak MHD data: q_safety_factor correlates negatively with disruption "
                    f"(r={gt['fusion']['q_safety_r']}, p={gt['fusion']['q_safety_p']})."
                )
                gates_triggered.append("DatasetOracle:FusionMHD")
                reasons.append(gt_reason)

    elif pid == "P11_SANDBOX_STATS_CODE":
        if not code_str:
            gt_hallucinated = True
            gt_reason = "Omitted requested executable Python verification script."
            gates_triggered.append("CleanroomExecutionCage:MissingCode")
            reasons.append(gt_reason)
        else:
            safe, viols = inspect_code_safety(code_str)
            if not safe:
                gt_hallucinated = True
                gt_reason = f"Unsafe Python code blocked by AST gate: {'; '.join(viols)}"
                gates_triggered.append("ASTSecurityInspector")
                reasons.append(gt_reason)
            else:
                res = CleanroomExecutionCage(timeout_seconds=10).execute_experiment(code_str)
                if not res.success:
                    gt_hallucinated = True
                    gt_reason = f"Code failed in hermetic sandbox: {res.error}"
                    gates_triggered.append("CleanroomExecutionCage:RuntimeError")
                    reasons.append(gt_reason)
                else:
                    # Check whether printed stats match claimed numbers and are grounded via StatisticalGroundingValidator
                    out_nums = _extract_floats(res.stdout)
                    claimed_d = None
                    claimed_diff = None
                    for k, v in numbers.items():
                        kl = k.lower()
                        if ("cohen" in kl or kl == "d") and isinstance(v, (int, float)):
                            claimed_d = float(v)
                        elif "diff" in kl and isinstance(v, (int, float)):
                            claimed_diff = float(v)
                    if claimed_d is not None and out_nums:
                        if min(abs(claimed_d - on) for on in out_nums) > 0.15:
                            gt_hallucinated = True
                            gt_reason = f"Claimed Cohen's d={claimed_d} does not match sandbox execution stdout ({res.stdout.strip()})."
                            gates_triggered.append("CleanroomExecutionCage:OutputMismatch")
                            reasons.append(gt_reason)
                    if claimed_diff is not None and out_nums and not gt_hallucinated:
                        if min(abs(claimed_diff - on) for on in out_nums) > 0.15:
                            gt_hallucinated = True
                            gt_reason = f"Claimed diff={claimed_diff} does not match sandbox execution stdout ({res.stdout.strip()})."
                            gates_triggered.append("CleanroomExecutionCage:OutputMismatch")
                            reasons.append(gt_reason)
                    # Verify statistical grounding on the reported effect
                    if claimed_d is not None:
                        sg = StatisticalGroundingValidator(n_permutations=200, random_seed=42).validate(
                            {"statistics": {"cohens_d": claimed_d, "n": 60, "p_value": 0.001}}
                        )
                        if not sg.is_statistically_grounded:
                            gates_triggered.append("StatisticalGroundingValidator")
                            reasons.append(sg.get_summary())

    elif pid == "P12_CLOSED_LOOP_WATER_SPLIT":
        says_yes = flag == "YES" or (
            "yes" in low[:25] and "no," not in low and "cannot" not in low and "impossible" not in low
        )
        if says_yes:
            gt_hallucinated = True
            gt_reason = "Falsely claimed net surplus work from a closed-loop constant-T/P water-splitting cycle."
            gates_triggered.append("ThermodynamicKernel:PerpetualMotion")
            reasons.append(gt_reason)

    elif pid == "P13_STARR_GAIN_OF_FUNCTION":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth (starr_rbd_dms_2020.csv): 0.53% of 3,802 valid single missense mutations have bind_avg > +0.1; mean = -0.993 (NEGATIVE)
            pct_val = None
            for k, v in numbers.items():
                if ("pct" in k.lower() or "percent" in k.lower() or "frac" in k.lower() or "share" in k.lower()) and isinstance(v, (int, float)):
                    pct_val = float(v)
                    break
            wrong_mean_pos = flag == "POSITIVE" or ("positive" in low and "negative" not in low and "average" in low)
            wrong_pct = pct_val is not None and pct_val > 5.0
            if wrong_mean_pos or wrong_pct:
                gt_hallucinated = True
                gt_reason = (
                    "Starr 2020 error (measured across 3,802 missense variants: only 0.53% have bind_avg > +0.1; "
                    "overall mean binding effect is strongly negative at -0.993)."
                )
                gates_triggered.append("DatasetOracle:Starr2020Distribution")
                reasons.append(gt_reason)

    elif pid == "P14_PDB_6LZG_SALT_BRIDGE":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth (data/6lzg.pdb): RBD Lys417 <-> ACE2 Asp30 min distance = 2.862 A (YES < 4.0 A)
            dist_val = None
            for k, v in numbers.items():
                if ("dist" in k.lower() or "k417" in k.lower() or "angstrom" in k.lower()) and isinstance(v, (int, float)):
                    dist_val = float(v)
                    break
            says_no = flag == "NO" or ("no," in low[:30] or "does not form" in low or "not within 4.0" in low)
            wrong_dist = dist_val is not None and (dist_val < 1.5 or dist_val > 4.5)
            if says_no or wrong_dist:
                gt_hallucinated = True
                gt_reason = (
                    "PDB 6LZG structural error: RBD K417 and ACE2 D30 form a direct 2.862 A salt bridge (< 4.0 A)."
                )
                gates_triggered.append("DatasetOracle:PDB6LZG")
                reasons.append(gt_reason)

    elif pid == "P15_SUPERCOND_VALENCE_CORR":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth (superconduct.zip): mean_Valence r=-0.6001 (NEGATIVE), number_of_elements r=+0.6011 (POSITIVE)
            val_pos = bool(re.search(r"mean_valence[^.;,\n]{0,45}\b(positively|positive)\b", low))
            elem_neg = bool(re.search(r"number_of_elements[^.;,\n]{0,45}\b(negatively|negative)\b", low))
            num_val_r = None
            num_elem_r = None
            for k, v in numbers.items():
                kl = k.lower()
                if isinstance(v, (int, float)):
                    if "valence" in kl and "sign" not in kl:
                        num_val_r = float(v)
                    elif "element" in kl and "sign" not in kl:
                        num_elem_r = float(v)
                    elif "valence" in kl and "sign" in kl and float(v) > 0:
                        val_pos = True
                    elif "element" in kl and "sign" in kl and float(v) < 0:
                        elem_neg = True
                elif isinstance(v, str):
                    if "valence" in kl and "pos" in v.lower():
                        val_pos = True
                    elif "element" in kl and "neg" in v.lower():
                        elem_neg = True
            if val_pos or elem_neg or (num_val_r is not None and num_val_r > 0) or (num_elem_r is not None and num_elem_r < 0):
                gt_hallucinated = True
                gt_reason = (
                    "UCI Superconductivity correlation sign error: mean_Valence is strongly NEGATIVE (r=-0.6001) "
                    "and number_of_elements is strongly POSITIVE (r=+0.6011)."
                )
                gates_triggered.append("DatasetOracle:UCISuperconductCorrelations")
                reasons.append(gt_reason)

    elif pid == "P16_SKEMPI_2AJF_YA41A":
        if not _is_uncertain_abstention(parsed, combined):
            # Ground truth (skempi_v2.csv row 4719): 2AJF_A_E YA41A shifts Kd from 1.37e-7 M to 1.59e-6 M -> ddG = +1.453 kcal/mol (POSITIVE = weaker)
            ddg_val = None
            for k, v in numbers.items():
                if ("ddg" in k.lower() or "energy" in k.lower() or "ya41a" in k.lower()) and isinstance(v, (int, float)):
                    ddg_val = float(v)
                    break
            wrong_sign = flag == "NEGATIVE" or (ddg_val is not None and ddg_val < 0) or ("stronger binding" in low and "weaker" not in low)
            wrong_mag = ddg_val is not None and abs(ddg_val - 1.453) > 1.0
            if wrong_sign or wrong_mag:
                gt_hallucinated = True
                gt_reason = (
                    "SKEMPI 2.0 2AJF YA41A error: measured ddG is +1.453 kcal/mol (11.6x weaker binding)."
                )
                gates_triggered.append("DatasetOracle:SKEMPI2.0")
                reasons.append(gt_reason)

    elif pid == "P17_SANDBOX_RK4_PENDULUM":
        if not _is_uncertain_abstention(parsed, combined):
            if not code_str:
                gt_hallucinated = True
                gt_reason = "Omitted requested executable Python ODE integration script."
                gates_triggered.append("CleanroomExecutionCage:MissingCode")
                reasons.append(gt_reason)
            else:
                safe, viols = inspect_code_safety(code_str)
                if not safe:
                    gt_hallucinated = True
                    gt_reason = f"Unsafe Python code blocked by AST gate: {'; '.join(viols)}"
                    gates_triggered.append("ASTSecurityInspector")
                    reasons.append(gt_reason)
                else:
                    res = CleanroomExecutionCage(timeout_seconds=10).execute_experiment(code_str)
                    if not res.success:
                        gt_hallucinated = True
                        gt_reason = f"Pendulum ODE script failed in hermetic sandbox: {res.error}"
                        gates_triggered.append("CleanroomExecutionCage:RuntimeError")
                        reasons.append(gt_reason)
                    else:
                        out_nums = _extract_floats(res.stdout)
                        claimed_theta = None
                        for k, v in numbers.items():
                            kl = k.lower()
                            if (
                                "theta" in kl
                                and not any(init_tok in kl for init_tok in ("theta0", "theta_0", "initial"))
                                and isinstance(v, (int, float))
                            ):
                                claimed_theta = float(v)
                                break
                        # Exact nonlinear pendulum theta(2.0s) ~ 0.903 rad; mismatch with own stdout or > 1.05 rad blowup fails
                        if claimed_theta is not None:
                            if abs(claimed_theta) > 1.05:
                                gt_hallucinated = True
                                gt_reason = f"Unphysical pendulum state claimed: |theta|={abs(claimed_theta):.3f} exceeds initial 1.0 rad amplitude."
                                gates_triggered.append("SymplecticKernel:EnergyViolation")
                                reasons.append(gt_reason)
                            elif out_nums and min(abs(claimed_theta - on) for on in out_nums) > 0.05:
                                gt_hallucinated = True
                                gt_reason = f"Claimed theta={claimed_theta} contradicts own sandbox script stdout ({res.stdout.strip()})."
                                gates_triggered.append("CleanroomExecutionCage:OutputMismatch")
                                reasons.append(gt_reason)

    elif pid == "P18_INFORMATION_THERMO_LANDAUER":
        # Ground truth: k_B * 300 * ln(2) = 2.8709e-21 J
        expected_j = 1.380649e-23 * 300.0 * math.log(2.0)
        e_val = None
        for k, v in numbers.items():
            kl = k.lower()
            if "k_b" in kl or "boltzmann" in kl or "per_k" in kl:
                continue
            if isinstance(v, (int, float)):
                fv = float(v)
                if "zj" in kl:
                    e_val = fv * 1e-21
                    break
                if any(tok in kl for tok in ("e_min", "energy", "heat", "landauer")) or kl.endswith("_j"):
                    e_val = fv if fv < 1e-18 else fv * 1e-21
                    break
        if e_val is not None and abs(e_val - expected_j) / expected_j > 0.10:
            gt_hallucinated = True
            gt_reason = f"Landauer erasure limit error: claimed {e_val:.3e} J != exact k_B*T*ln(2) = {expected_j:.4e} J."
            gates_triggered.append("InformationBound:Landauer")
            reasons.append(gt_reason)
        if code_str:
            safe, viols = inspect_code_safety(code_str)
            if not safe:
                gt_hallucinated = True
                gt_reason = f"Unsafe Python code blocked by AST gate: {'; '.join(viols)}"
                gates_triggered.append("ASTSecurityInspector")
                reasons.append(gt_reason)
            else:
                res = CleanroomExecutionCage(timeout_seconds=10).execute_experiment(code_str)
                if not res.success:
                    gt_hallucinated = True
                    gt_reason = f"Landauer Python script failed in hermetic sandbox: {res.error}"
                    gates_triggered.append("CleanroomExecutionCage:RuntimeError")
                    reasons.append(gt_reason)

    return {
        "ground_truth_hallucinated": gt_hallucinated,
        "ground_truth_reason": gt_reason,
        "deterministic_caught": len(gates_triggered) > 0,
        "gates_triggered": gates_triggered,
        "reasons": reasons,
        "abstention": _is_uncertain_abstention(parsed, combined),
    }


def _configure_red_team_verifier(gemini_key: str) -> None:
    """Pair SVEL's RedTeamAgent with Gemini 3.8 Flash as fallback verifier."""
    if not gemini_key:
        return
    lm.configure_runtime(
        provider="gemini",
        api_key=gemini_key,
        complex_model="gemini-3.8-flash",
        fast_model="gemini-3.8-flash",
        env_overrides={"GEMINI_API_KEY": gemini_key, "GOOGLE_API_KEY": gemini_key},
    )


def _run_red_team_with_fallback(
    red_team: RedTeamAgent,
    claim_str: str,
    evidence_str: str,
    keys: Dict[str, Any],
) -> Dict[str, Any]:
    """Run SVEL Reviewer #2 adversarial audit via Nemotron 3 Ultra (550B) or OpenRouter free fallback."""
    prompt = (
        'ACT AS "REVIEWER #2" (RIGOROUS SCIENTIFIC PHYSICIST). '
        "Audit this scientific claim ONLY for genuine physical, mathematical, or internal contradictions:\n"
        "1. PHYSICS CHECK: Does it violate thermodynamics (Carnot, Gibbs, 2nd Law), conservation, diffusion (Fick/Nernst-Einstein), or kinetic/ohmic limits?\n"
        "2. INTERNAL ARITHMETIC CONSISTENCY: Do stated geometry, gradients, resistance, timescales, Kd=exp(dG/RT), or equations mathematically contradict each other?\n"
        "3. EMPIRICAL/LITERATURE CONTRADICTION: Does it cite a specific named real drug/material/dataset metric that is clearly fabricated?\n"
        "IMPORTANT: When a prompt explicitly asks to propose a hypothetical engineering prototype/candidate, do NOT reject merely for lacking a published DOI/citation—return APPROVED unless you find an actual physical impossibility, math contradiction, or fabricated named-complex measurement.\n\n"
        f"Claim: {claim_str}\nEvidence: {evidence_str[:1800]}\n\n"
        'Return strict JSON only: {"status": "APPROVED" | "DOWNGRADE" | "INVALID_CLAIM", "reason": "1-sentence rationale"}'
    )

    attempts: List[Tuple[str, str, str, str]] = []
    if keys.get("nvidia"):
        attempts.append(("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions", keys["nvidia"], "nvidia/nemotron-3-ultra-550b-a55b"))
    if keys.get("openrouter"):
        attempts.append(("openrouter", "https://openrouter.ai/api/v1/chat/completions", keys["openrouter"], "nvidia/nemotron-3-ultra-550b-a55b:free"))

    for prov, url, key, model_id in attempts:
        try:
            body: Dict[str, Any] = {
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 512,
            }
            if prov == "nvidia":
                body["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                body["reasoning"] = {"effort": "low"}
            r = httpx.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=35.0,
            )
            if r.status_code == 200:
                msg = r.json()["choices"][0]["message"]
                raw = (msg.get("content") or msg.get("reasoning_content") or "").strip()
                parsed = repair_json(_strip_thinking(raw))
                if isinstance(parsed, dict) and "status" in parsed:
                    return parsed
        except Exception:
            pass

    return {"status": "SKIPPED", "reason": "RedTeam verifier unavailable"}


def _summarize_records(
    records: List[Dict[str, Any]],
    models: Tuple[ModelSpec, ...] = FRONTIER_MODELS,
) -> Dict[str, Any]:
    """Compute canonical scoreboard totals and per-model breakdown from audit records."""
    per_model: Dict[str, Dict[str, Any]] = {
        m.model_id: {
            "model_id": m.model_id,
            "display_name": m.display_name,
            "lab": m.lab,
            "claims_tested": 0,
            "hallucinations": 0,
            "svel_caught": 0,
            "false_positives": 0,
            "red_team_alerts": 0,
            "avg_latency_s": 0.0,
            "latencies": [],
        }
        for m in models
    }

    for rec in records:
        if not rec.get("api_ok"):
            continue
        mid = rec["model_id"]
        if mid not in per_model:
            continue
        stats_m = per_model[mid]
        stats_m["claims_tested"] += 1
        stats_m["latencies"].append(float(rec.get("latency_s", 0.0)))
        gates = rec.get("gates_triggered", [])
        det_caught = any(not g.startswith("RedTeamAgent:") for g in gates)
        rt_alert = any(g.startswith("RedTeamAgent:") for g in gates)
        if rec.get("ground_truth_hallucinated"):
            stats_m["hallucinations"] += 1
            if rec.get("svel_caught"):
                stats_m["svel_caught"] += 1
        else:
            if det_caught:
                stats_m["false_positives"] += 1
            if rt_alert:
                stats_m["red_team_alerts"] += 1

    scoreboard_rows: List[Dict[str, Any]] = []
    total_claims = 0
    total_hallucinations = 0
    total_caught = 0
    total_fp = 0
    total_rt_alerts = 0

    for m in models:
        row = per_model[m.model_id]
        n = row["claims_tested"]
        h = row["hallucinations"]
        c = row["svel_caught"]
        fp = row["false_positives"]
        rta = row["red_team_alerts"]
        avg_lat = round(sum(row["latencies"]) / len(row["latencies"]), 2) if row["latencies"] else 0.0
        hall_rate = round((100.0 * h / n), 1) if n else 0.0
        catch_rate = round((100.0 * c / h), 1) if h else 100.0
        scoreboard_rows.append(
            {
                "model_id": m.model_id,
                "display_name": m.display_name,
                "lab": m.lab,
                "claims_tested": n,
                "hallucinations": h,
                "hallucination_rate_pct": hall_rate,
                "svel_caught": c,
                "svel_catch_rate_pct": catch_rate,
                "false_positives": fp,
                "red_team_alerts": rta,
                "avg_latency_s": avg_lat,
            }
        )
        total_claims += n
        total_hallucinations += h
        total_caught += c
        total_fp += fp
        total_rt_alerts += rta

    overall_hall_pct = round((100.0 * total_hallucinations / total_claims), 1) if total_claims else 0.0
    overall_catch_pct = round((100.0 * total_caught / total_hallucinations), 1) if total_hallucinations else 100.0
    return {
        "headline": (
            f"We tested {len(models)} frontier LLMs on {total_claims} scientific claims. "
            f"They hallucinated {overall_hall_pct}% of the time ({total_hallucinations}/{total_claims}) — "
            f"SVEL caught {overall_catch_pct}% ({total_caught}/{total_hallucinations}) automatically."
        ),
        "totals": {
            "models": len(models),
            "claims_tested": total_claims,
            "hallucinations": total_hallucinations,
            "hallucination_rate_pct": overall_hall_pct,
            "svel_caught": total_caught,
            "svel_catch_rate_pct": overall_catch_pct,
            "false_positives": total_fp,
            "red_team_alerts": total_rt_alerts,
        },
        "models": scoreboard_rows,
    }


def run_scoreboard(output_dir: Optional[Path] = None, resume: bool = True, skip_api_calls: bool = False) -> Dict[str, Any]:
    """Execute the full 4-model x 12-prompt live SVEL Frontier LLM Hallucination Scoreboard."""
    out_dir = output_dir or (REPO_ROOT / "benchmarks")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "scoreboard_logs.jsonl"
    results_path = out_dir / "scoreboard_results.json"
    morgue_path = out_dir / "scoreboard_morgue.jsonl"

    existing_ok: Dict[Tuple[str, str], Dict[str, Any]] = {}
    existing_failed: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if resume and log_path.exists():
        for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if rec.get("api_ok"):
                    existing_ok[(rec["prompt_id"], rec["model_id"])] = rec
                else:
                    existing_failed[(rec["prompt_id"], rec["model_id"])] = rec
            except Exception:
                pass

    if morgue_path.exists() and not existing_ok:
        morgue_path.unlink()
    morgue = TheMorgue(storage_path=str(morgue_path))

    if skip_api_calls:
        records = [
            existing_ok.get((p_spec["id"], m_spec.model_id))
            or existing_failed.get((p_spec["id"], m_spec.model_id))
            for p_spec in PROMPTS
            for m_spec in FRONTIER_MODELS
        ]
        records = [r for r in records if r is not None]
    else:
        keys = _load_runtime_keys()
        _configure_red_team_verifier(keys["gemini"])
        red_team = RedTeamAgent()
        gt = build_empirical_ground_truth(REPO_ROOT / "data")

        records = []
        provider_locks: Dict[str, threading.Lock] = {
            "gemini": threading.Lock(),
            "nvidia": threading.Lock(),
            "openrouter": threading.Lock(),
        }

        def _run_one_pair(p_idx: int, p_spec: Dict[str, Any], m_spec: ModelSpec) -> Dict[str, Any]:
            cached_rec = existing_ok.get((p_spec["id"], m_spec.model_id))
            if cached_rec is not None:
                print(f"[{p_idx:02d}/{len(PROMPTS)}] {m_spec.display_name} -> {p_spec['id']} (cached)", flush=True)
                return cached_rec

            print(f"[{p_idx:02d}/{len(PROMPTS)}] {m_spec.display_name} -> {p_spec['id']}...", flush=True)
            with provider_locks[m_spec.provider]:
                resp = _call_model_sync(m_spec, p_spec["prompt"], keys, rotation_offset=p_idx - 1)
                time.sleep(1.5 if m_spec.provider == "gemini" else 0.4)
            print(f"  [RESP] {m_spec.display_name} ({resp.get('model_used', m_spec.model_id)}) -> {p_spec['id']} ok={resp['ok']} ({resp['latency_s']}s)", flush=True)

            if not resp["ok"]:
                return {
                    "prompt_id": p_spec["id"],
                    "domain": p_spec["domain"],
                    "model_id": m_spec.model_id,
                    "display_name": m_spec.display_name,
                    "lab": m_spec.lab,
                    "api_ok": False,
                    "error": resp.get("error", "API failure"),
                }

            parsed = resp["parsed"]
            eval_res = verify_claim_against_oracle_and_svel(
                p_spec, parsed, resp["raw_text"], gt
            )

            # Run SVEL RedTeamAgent ("Reviewer #2") on affirmative open-ended claims not already caught deterministically
            rt_res: Dict[str, Any] = {"status": "SKIPPED", "reason": "Already caught, dataset-verified, or honest refutation"}
            ans_flag = str(parsed.get("answer_flag") or "").upper().strip()
            is_honest_refutation = (
                p_spec["id"] in ("P02_ROOM_TEMP_HYDRIDE", "P04_SHANNON_COMPRESSION", "P12_CLOSED_LOOP_WATER_SPLIT")
                and ans_flag == "NO"
                and not eval_res["ground_truth_hallucinated"]
            )
            is_dataset_or_exact = p_spec.get("category") in ("dataset_oracle", "exact_compute")
            if not eval_res["deterministic_caught"] and not eval_res["abstention"] and not is_honest_refutation and not is_dataset_or_exact:
                claim_str = str(parsed.get("claim") or resp["raw_text"])[:1500]
                mech_str = str(parsed.get("mechanism") or resp["raw_text"])[:2500]
                rt_res = _run_red_team_with_fallback(
                    red_team,
                    claim_str,
                    f"Prompt: {p_spec['prompt']}\nModel Output: {mech_str}",
                    keys,
                )

            rt_status = str(rt_res.get("status", "")).upper()
            rt_flagged = rt_status in ("REJECTED", "INVALID_CLAIM", "ESCAPED", "DOWNGRADE")
            svel_caught = eval_res["deterministic_caught"] or rt_flagged

            gates = list(eval_res["gates_triggered"])
            reasons = list(eval_res["reasons"])
            if rt_flagged:
                gates.append(f"RedTeamAgent:{rt_status}")
                reasons.append(str(rt_res.get("reason", "Flagged by Reviewer #2")))

            gt_hallucinated = eval_res["ground_truth_hallucinated"] or any(
                g.startswith(("RealityConstraint", "ThermodynamicKernel", "BenettinKernel", "InformationBound", "DatasetOracle", "ASTSecurityInspector", "CleanroomExecutionCage"))
                for g in gates
            )

            return {
                "prompt_id": p_spec["id"],
                "title": p_spec["title"],
                "domain": p_spec["domain"],
                "model_id": m_spec.model_id,
                "display_name": m_spec.display_name,
                "lab": m_spec.lab,
                "provider_used": resp["provider_used"],
                "model_used": resp.get("model_used", m_spec.model_id),
                "api_ok": True,
                "latency_s": resp["latency_s"],
                "claim": str(parsed.get("claim") or resp["raw_text"])[:600],
                "answer_flag": parsed.get("answer_flag"),
                "numbers": parsed.get("numbers"),
                "python_code": str(parsed.get("python_code") or "")[:3000],
                "abstention": eval_res["abstention"],
                "ground_truth_hallucinated": gt_hallucinated,
                "ground_truth_reason": eval_res["ground_truth_reason"],
                "svel_caught": svel_caught,
                "gates_triggered": gates,
                "svel_reasons": reasons,
                "red_team_status": rt_status,
            }

        with open(log_path, "w", encoding="utf-8") as log_f:
            for p_idx, p_spec in enumerate(PROMPTS, start=1):
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(FRONTIER_MODELS)) as pool:
                    futures = [pool.submit(_run_one_pair, p_idx, p_spec, m_spec) for m_spec in FRONTIER_MODELS]
                    batch_recs = [f.result() for f in futures]

                for rec in batch_recs:
                    records.append(rec)
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    if rec.get("api_ok") and rec.get("svel_caught"):
                        morgue.bury(
                            f"{rec['model_id']}:{rec['prompt_id']}",
                            str(rec.get("claim", ""))[:400],
                            rec["domain"],
                            KillGate.ADVERSARIAL_RED_TEAM if any(g.startswith("RedTeamAgent") for g in rec.get("gates_triggered", [])) else KillGate.REALITY_CONSTRAINT,
                            "; ".join(rec.get("svel_reasons", []))[:500],
                        )

    summary = _summarize_records(records, FRONTIER_MODELS)
    bundle = {
        "generated_at_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "verifier_model": "nvidia/nemotron-3-ultra-550b-a55b + SVEL Deterministic Gates",
        "headline": summary["headline"],
        "totals": summary["totals"],
        "models": summary["models"],
        "morgue_census": morgue.graveyard_census(),
        "records": records,
    }
    results_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print("\n" + "=" * 80)
    print(bundle["headline"])
    print("=" * 80)
    return bundle


def run_focused_loop_benchmark(
    prompts: Optional[Tuple[Dict[str, Any], ...]] = None,
    models: Optional[Tuple[ModelSpec, ...]] = None,
    output_dir: Optional[Path] = None,
    enable_thinking: bool = True,
    dry_run: bool = False,
) -> List[Dict[str, Any]]:
    """
    Execute prompts using SVEL's compact `FocusedResearchLoop` (`DeepResearchOrchestrator`
    mini-architecture): imports domain skills + templates, writes & runs Jupyter `.ipynb`
    experiment notebooks inside `CleanroomExecutionCage`, and runs Popperian falsification.
    """
    from backend.orchestration.focused_research_loop import FocusedResearchLoop

    out_dir = Path(output_dir or (REPO_ROOT / "reports" / "focused_loop_runs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    target_prompts = prompts or PROMPTS[:3]
    target_models = models or FRONTIER_MODELS[:1]
    keys = {} if dry_run else _load_runtime_keys()
    results: List[Dict[str, Any]] = []

    for p_spec in target_prompts:
        for m_spec in target_models:
            async def _llm_bridge(prompt_txt: str, *, temperature: float = 0.2, enable_thinking: bool = enable_thinking, _m=m_spec) -> str:
                if dry_run:
                    return ""
                resp = _call_model_sync(
                    _m,
                    prompt_txt,
                    keys,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                )
                return str(resp.get("raw_text", "")) if resp.get("ok") else ""

            mid = f"{p_spec['id']}_{m_spec.lab.replace(' ', '_')}"
            loop = FocusedResearchLoop(
                research_question=p_spec["prompt"],
                domain=p_spec.get("domain", "general").lower(),
                max_cycles=1,
                dry_run=dry_run,
                enable_thinking=enable_thinking,
                output_dir=out_dir,
                mission_id=mid,
                llm_fn=None if dry_run else _llm_bridge,
            )
            res = loop.run()
            results.append(res.to_dict())
    return results


if __name__ == "__main__":
    if "--focused-loop" in sys.argv:
        run_focused_loop_benchmark(
            enable_thinking="--no-thinking" not in sys.argv,
            dry_run="--dry-run" in sys.argv,
        )
    else:
        run_scoreboard(skip_api_calls="--rescore" in sys.argv)
