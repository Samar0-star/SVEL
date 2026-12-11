"""
SVEL Live Internet Dataset Rediscovery: NASA Exoplanet Archive (6,476 Planets)
=============================================================================
Downloads/reads `data/nasa_exoplanets_live.csv` (`pscomppars`, 6,476 confirmed
exoplanets from NASA's public TAP API) and launches `FocusedResearchLoop` in
Pro-Max Thinking Mode (`thinking` ON) with `astropy` + `statistical-analysis` +
`scientific-critical-thinking` domain skills and `astrophysics_spectral` template
to blindly discover and rigorously falsify empirical scaling laws & demographic gaps.
"""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

import httpx
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.orchestration.focused_research_loop import FocusedResearchLoop  # noqa: E402
from benchmarks.run_deep_experiments import DeepCampaignSpec, call_pro_max_thinking  # noqa: E402
from benchmarks.run_hallucination_scoreboard import _load_runtime_keys  # noqa: E402

NASA_TAP_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+pl_name,discoverymethod,disc_year,pl_orbper,pl_orbsmax,pl_rade,"
    "pl_bmasse,pl_orbeccen,pl_eqt,pl_insol,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist"
    "+from+pscomppars&format=csv"
)


def ensure_nasa_dataset(data_dir: Path) -> Path:
    target = data_dir / "nasa_exoplanets_live.csv"
    if target.is_file() and target.stat().st_size > 100_000:
        return target
    r = httpx.get(NASA_TAP_URL, timeout=45.0)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


NASA_SPEC = DeepCampaignSpec(
    campaign_id="DEEP_NASA_EXOPLANETS_6K",
    title="NASA Exoplanet Archive (6,476 Planets) Blind Scaling & Demographic Rediscovery",
    domain="physics",
    provider="nvidia",
    model_id="moonshotai/kimi-k3.1-pro",
    model_fallbacks=("minimaxai/minimax-m3.1-flash",),
    agent_label="Moonshot Kimi K3.1 Pro / MiniMax M3.1 / Gemini 4 Hydrogen",
    template_name="astrophysics_spectral",
    skill_names=("statistical-analysis", "exploratory-data-analysis", "scientific-critical-thinking"),
    research_question=(
        "Perform blind quantitative scientific rediscovery across all 6,476 confirmed exoplanets in "
        "data/nasa_exoplanets_live.csv. Propose 2 non-trivial physical/demographic hypotheses (e.g., bimodal "
        "planet radius gaps, mass-radius density transition regimes, orbital eccentricity tidal circularization "
        "boundaries, or host-star metallicity [Fe/H] effects on planet mass) — explicitly testing and controlling "
        "for observational confounders (`discoverymethod`, `sy_dist`, `st_mass`) before Popperian falsification."
    ),
    data_context=(
        "- Source URL: https://exoplanetarchive.ipac.caltech.edu/TAP/sync (NASA Exoplanet Archive `pscomppars`, 6,476 rows).\n"
        "- Local File: `data/nasa_exoplanets_live.csv`\n"
        "- Columns: `pl_name`, `discoverymethod`, `disc_year`, `pl_orbper` (days), `pl_orbsmax` (AU), "
        "`pl_rade` (Earth radii), `pl_bmasse` (Earth masses), `pl_orbeccen`, `pl_eqt` (K), `pl_insol` (Earth flux), "
        "`st_teff` (K), `st_rad` (Solar), `st_mass` (Solar), `st_met` (dex [Fe/H]), `st_logg`, `sy_dist` (pc).\n"
        "- Installed Python Libraries: numpy, pandas, scipy, sklearn, statsmodels, math, pathlib (do NOT `import astropy`; use pure numpy/scipy/pandas math)."
    ),
    notebook_filename="agent_nasa_exoplanets_6k_rediscovery.ipynb",
)


TESS_TOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+toi,toipfx,tid,tfopwg_disp,pl_orbper,pl_trandurh,pl_trandep,"
    "pl_rade,pl_insol,pl_eqt,st_tmag,st_dist,st_teff,st_logg,st_rad,ra,dec+from+toi&format=csv"
)


def ensure_tess_dataset(data_dir: Path) -> Path:
    target = data_dir / "nasa_tess_toi_live.csv"
    if target.is_file() and target.stat().st_size > 100_000:
        return target
    r = httpx.get(TESS_TOI_URL, timeout=45.0)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target


NASA_TESS_SPEC = DeepCampaignSpec(
    campaign_id="DEEP_NASA_TESS_TOI_8K",
    title="NASA TESS TOI (8,175 Objects of Interest) Habitable-Zone Candidate Triage",
    domain="physics",
    provider="gemini",
    model_id="gemini-4-hydrogen",
    model_fallbacks=("gemini-3.8-flash",),
    agent_label="Google Gemini 4 Hydrogen (4096-thinking)",
    template_name="astrophysics_spectral",
    skill_names=("statistical-analysis", "exploratory-data-analysis", "scientific-critical-thinking"),
    research_question=(
        "Across all 8,175 live NASA TESS Objects of Interest in data/nasa_tess_toi_live.csv "
        "(tfopwg_disp: CP/KP confirmed vs FP false positives vs 4,828 unconfirmed PC candidates): "
        "(1) Test whether transit depth (`pl_trandep`), transit duration (`pl_trandurh`), and host-star "
        "surface gravity (`st_logg`) separate confirmed planets (CP+KP) from false positives (FP), and "
        "(2) screen all unconfirmed `PC` candidates for temperate rocky/super-Earth targets "
        "(0.7 <= pl_rade <= 2.2 R_earth, 200 <= pl_eqt <= 330 K, st_logg >= 4.0) and print the top "
        "concrete unconfirmed TOI IDs matching confirmed planet parameter distributions."
    ),
    data_context=(
        "- Source URL: NASA Exoplanet Archive `toi` table (8,175 rows; PC=4,828, FP=1,322, CP=822, KP=609).\n"
        "- Local File: `data/nasa_tess_toi_live.csv` (read via `pd.read_csv(resolve_data_path('data/nasa_tess_toi_live.csv'))` — NEVER call bare `open()`).\n"
        "- Key columns: `toi`, `tid`, `tfopwg_disp`, `pl_orbper`, `pl_trandurh`, `pl_trandep`, `pl_rade`, `pl_insol`, `pl_eqt`, `st_tmag`, `st_dist`, `st_teff`, `st_logg`, `st_rad`.\n"
        "- Print the top 10 concrete unconfirmed `PC` TOI rows (`toi`, `tid`, `pl_orbper`, `pl_rade`, `pl_eqt`, `st_tmag`) BEFORE the final `GROUNDING_DATA:{...}` line!"
    ),
    notebook_filename="agent_tess_toi_8k_discovery.ipynb",
)


NASA_G4H_SPEC = DeepCampaignSpec(
    campaign_id="DEEP_NASA_FULTON_G4H",
    title="NASA Exoplanet Archive (6,476 Planets) Gemini 4 Hydrogen Deep Rediscovery",
    domain="physics",
    provider="gemini",
    model_id="gemini-4-hydrogen",
    model_fallbacks=("gemini-3.8-flash", "gemini-3-flash-preview"),
    agent_label="Google Gemini 4 Hydrogen (4096-thinking)",
    template_name="astrophysics_spectral",
    skill_names=("statistical-analysis", "exploratory-data-analysis", "scientific-critical-thinking"),
    research_question=(
        "Across all 6,476 confirmed exoplanets in data/nasa_exoplanets_live.csv, test whether short-period "
        "small transiting planets (pl_orbper < 100 days, pl_rade <= 4.0 R_earth) separate cleanly around the "
        "1.7-1.9 R_earth radius gap and whether Jovian gas giants (pl_bmasse > 100 M_earth) exhibit robustly "
        "higher host-star metallicity [Fe/H] (`st_met`) than sub-Neptune/terrestrial planets (`pl_bmasse < 30 M_earth`) "
        "after controlling for discovery method and stellar mass."
    ),
    data_context=NASA_SPEC.data_context,
    notebook_filename="agent_nasa_exoplanets_fulton_g4h.ipynb",
)


async def run_nasa_rediscovery(use_gemini_4: bool = False, use_tess: bool = False) -> Dict[str, Any]:
    spec = NASA_TESS_SPEC if use_tess else (NASA_G4H_SPEC if use_gemini_4 else NASA_SPEC)
    data_path = ensure_tess_dataset(REPO_ROOT / "data") if use_tess else ensure_nasa_dataset(REPO_ROOT / "data")
    df_shape = pd.read_csv(data_path).shape
    print(f"NASA Exoplanet dataset ready: {data_path} shape={df_shape} | agent={spec.agent_label}", flush=True)

    keys = _load_runtime_keys()
    telemetry: List[Dict[str, Any]] = []

    def llm_bridge(prompt: str, *, temperature: float = 0.25, enable_thinking: bool = True) -> str:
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
    summary = {
        "campaign_id": spec.campaign_id,
        "title": spec.title,
        "dataset_url": NASA_TAP_URL,
        "dataset_rows": int(df_shape[0]),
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
    out_name = (
        "nasa_tess_toi_results.json"
        if use_tess
        else ("nasa_g4h_rediscovery_results.json" if use_gemini_4 else "nasa_rediscovery_results.json")
    )
    out_path = REPO_ROOT / "benchmarks" / out_name
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nNASA Rediscovery complete! survived={res.surviving_claims} | falsified={res.falsified_claims}", flush=True)
    print(f"Notebook -> {summary['notebook_path']}", flush=True)
    print(f"Summary  -> {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    asyncio.run(run_nasa_rediscovery(use_gemini_4="--gemini4" in sys.argv, use_tess="--tess" in sys.argv))
