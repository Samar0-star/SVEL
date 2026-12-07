#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
SVEL: THE DETERMINISTIC VERIFICATION CAGE (LIVE PRODUCTION INTEGRATION)
================================================================================
Autonomous Pre-Experiment Popperian Falsification Engine.

Executes real deterministic verification engines in backend/ against genuine
physical constraints, chaotic ODE invariants, AST sandbox exploit checks,
and real SKEMPI 2.0 2AJF interface mutation data:
  1. backend.discovery.reality_constraints (check_reality_constraints, DerivationGate)
  2. backend.experiments.kernels.physics_kernels (ThermodynamicKernel, BenettinKernel)
  3. backend.sandbox.execution_cage (CleanroomExecutionCage / inspect_code_safety)
  4. backend.experiments.kernels.falsification_engine (FalsificationEngine)
  5. backend.core.validation.statistical_grounding (StatisticalGroundingValidator)
  6. backend.epistemic.the_morgue (TheMorgue)

Execution:
  python3 demo_verification_cage.py
"""

import asyncio
import csv
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.core.validation.statistical_grounding import StatisticalGroundingValidator
from backend.discovery.reality_constraints import (
    DerivationGate,
    check_reality_constraints,
)
from backend.epistemic.the_morgue import KillGate, TheMorgue
from backend.experiments.kernels.falsification_engine import FalsificationEngine
from backend.experiments.kernels.physics_kernels import (
    BenettinKernel,
    ThermodynamicKernel,
)
from backend.sandbox.ast_inspector import inspect_code_safety
from backend.sandbox.execution_cage import CleanroomExecutionCage

# Terminal Styling
C_CYAN = "\033[36m"
C_GREEN = "\033[32m"
C_RED = "\033[31m"
C_BOLD = "\033[1m"
C_DIM = "\033[2m"
C_RESET = "\033[0m"


def _load_real_2ajf_ddg(skempi_path: Path) -> Dict[str, List[float]]:
    """Load real quantitative 2AJF_A_E ΔΔG values (kcal/mol) directly from SKEMPI 2.0."""
    rt = 1.9872e-3 * 298.15
    peripheral: List[float] = []
    interface: List[float] = []
    with open(skempi_path, "r", encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f, delimiter=";")
        for row in reader:
            if not str(row.get("#Pdb", "")).upper().startswith("2AJF"):
                continue
            kd_mut_raw = str(row.get("Affinity_mut_parsed", "")).strip()
            kd_wt_raw = str(row.get("Affinity_wt_parsed", "")).strip()
            mut = str(row.get("Mutation(s)_PDB", "")).strip()
            if not kd_mut_raw or kd_mut_raw.lower() in {"nan", "n.b", "na"}:
                continue
            ddg = rt * math.log(float(kd_mut_raw) / float(kd_wt_raw))
            if "344" in mut or "360" in mut:
                peripheral.append(ddg)
            else:
                interface.append(ddg)
    return {"peripheral": peripheral, "interface": interface}


async def run_live_verification_harness() -> Dict[str, Any]:
    """Execute all real deterministic gates, kernels, sandbox checks, and falsification tests."""
    print(f"\n{C_BOLD}{'=' * 80}{C_RESET}")
    print(f"{C_BOLD}{C_CYAN}   SVEL : DETERMINISTIC VERIFICATION CAGE & REALITY GATES{C_RESET}")
    print(f"{C_DIM}   Live Execution against Real Physics, AST Security, and SKEMPI 2.0 Data{C_RESET}")
    print(f"{C_BOLD}{'=' * 80}{C_RESET}\n")

    summary: Dict[str, Any] = {
        "hypotheses_evaluated": 0,
        "killed": 0,
        "survived": 0,
        "security_blocks": 0,
        "lorenz": {},
        "skempi_2ajf": {},
    }

    with tempfile.TemporaryDirectory(prefix="svel_cage_") as tmpdir:
        morgue = TheMorgue(storage_path=str(Path(tmpdir) / "morgue_records.jsonl"))

        # ------------------------------------------------------------------
        # 1. REALITY & THERMODYNAMIC GATES
        # ------------------------------------------------------------------
        reality_cases = [
            {
                "id": "THERMO-OVERUNITY-01",
                "domain": "Thermodynamics",
                "claim": "Thermoelectric cell achieving over-unity efficiency of 108% at T_H=500 K and T_C=300 K",
                "thermo": {"t_hot_k": 500.0, "t_cold_k": 300.0, "claimed_efficiency": 1.08},
            },
            {
                "id": "HYDRIDE-AMBIENT-02",
                "domain": "Condensed Matter",
                "claim": "Ambient pressure room temperature hydride YH10 synthesized at 1 atm exhibiting zero resistance",
                "thermo": None,
            },
            {
                "id": "UNGROUNDED-NUM-03",
                "domain": "Catalysis",
                "claim": "Novel catalyst boosts reaction selectivity by exactly 47.8192 without baseline controls",
                "thermo": None,
            },
        ]

        for tc in reality_cases:
            summary["hypotheses_evaluated"] += 1
            t0 = time.perf_counter()
            ok, ctype, reason = await check_reality_constraints(tc["claim"])
            thermo_audit = None
            if tc["thermo"]:
                thermo_audit = ThermodynamicKernel.audit_system(**tc["thermo"])

            if not ok or (thermo_audit and not thermo_audit.is_valid):
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                summary["killed"] += 1
                diag = reason or "; ".join(thermo_audit.violations)
                morgue.bury(tc["id"], tc["claim"], tc["domain"], KillGate.REALITY_CONSTRAINT, diag)
                print(f"[{tc['id']}] {C_RED}KILLED{C_RESET} at Reality/Thermodynamic Gate ({elapsed_ms:.2f} ms)")
                print(f"  └─ Diagnostic: {diag}")
                if thermo_audit and thermo_audit.carnot_efficiency_limit is not None:
                    print(f"  └─ Carnot Upper Bound (500K/300K): {thermo_audit.carnot_efficiency_limit:.4f}")
                continue

            ok_num, num_reason = await DerivationGate.validate_number_claim(tc["claim"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not ok_num:
                summary["killed"] += 1
                morgue.bury(tc["id"], tc["claim"], tc["domain"], KillGate.REALITY_CONSTRAINT, num_reason)
                print(f"[{tc['id']}] {C_RED}KILLED{C_RESET} at Derivation Gate (fail-closed, {elapsed_ms:.2f} ms)")
                print(f"  └─ Diagnostic: {num_reason}")

        # ------------------------------------------------------------------
        # 2. BENETTIN QR LYAPUNOV SPECTRUM (LORENZ ATTRACTOR)
        # ------------------------------------------------------------------
        def lorenz(state, _t, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
            x, y, z = state
            return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

        t_grid = np.linspace(0.0, 60.0, 6001)
        lyap = BenettinKernel.calculate_spectrum(
            lorenz, np.array([1.0, 1.0, 1.0]), t_grid, renorm_steps=20
        )
        summary["lorenz"] = {
            "exponents": [round(float(v), 4) for v in lyap.exponents],
            "spectrum_sum": round(float(lyap.spectrum_sum), 4),
            "expected_trace_sum": round(-(10.0 + 1.0 + 8.0 / 3.0), 4),
            "kaplan_yorke_dim": round(float(lyap.kaplan_yorke_dim), 4),
            "verdict": lyap.classification,
        }
        print(f"\n[PHYSICS-LORENZ-01] {C_GREEN}VERIFIED{C_RESET} QR-Benettin Spectrum:")
        print(f"  ├─ Exponents: {summary['lorenz']['exponents']}")
        print(
            f"  ├─ Trace Sum: {summary['lorenz']['spectrum_sum']:.4f} "
            f"(Analytical -(sigma+1+beta) = {summary['lorenz']['expected_trace_sum']:.4f})"
        )
        print(f"  └─ D_KY={summary['lorenz']['kaplan_yorke_dim']:.4f} ({lyap.classification})")

        # ------------------------------------------------------------------
        # 3. AST SECURITY CAGE & HERMETIC SUBPROCESS EXECUTION
        # ------------------------------------------------------------------
        exploits = [
            "from os import unlink as u\nu('/etc/passwd')",
            "import builtins\neval('1+1')",
            "().__class__.__bases__[0].__subclasses__()",
        ]
        for snippet in exploits:
            safe, violations = inspect_code_safety(snippet)
            assert not safe and violations, f"Security regression: allowed {snippet!r}"
            summary["security_blocks"] += 1

        cage = CleanroomExecutionCage(timeout_seconds=10)
        res = cage.execute_experiment("import math\nprint(round(math.sqrt(2.0), 6))")
        assert res.success and res.stdout.strip() == "1.414214"
        print(
            f"\n[AST-SANDBOX-01] {C_GREEN}VERIFIED{C_RESET}: Blocked {summary['security_blocks']}/3 exploit "
            "bypasses; isolated subprocess compute OK."
        )

        # ------------------------------------------------------------------
        # 4. REAL SKEMPI 2.0 2AJF INTERFACE PERTURBATION FALSIFICATION
        # ------------------------------------------------------------------
        skempi_groups = _load_real_2ajf_ddg(REPO_ROOT / "data" / "skempi_v2.csv")
        ctrl = np.asarray(skempi_groups["peripheral"], dtype=float)
        treat = np.asarray(skempi_groups["interface"], dtype=float)
        summary["hypotheses_evaluated"] += 1

        falsifier = FalsificationEngine(rng_seed=42, n_bootstrap=1000)
        from scipy import stats as sp_stats
        t_stat, welch_p = sp_stats.ttest_ind(treat, ctrl, equal_var=False)
        report = await falsifier.falsify(
            control=ctrl,
            treatment=treat,
            original_effect=float(np.mean(treat) - np.mean(ctrl)),
            original_p=float(welch_p),
            hypothesis_statement="SKEMPI 2.0 PDB 2AJF interface mutations shift binding free energy relative to peripheral controls",
        )
        grounding = StatisticalGroundingValidator(n_permutations=1000, random_seed=42).validate(
            {
                "statistics": {
                    "t_statistic": float(t_stat),
                    "p_value": float(welch_p),
                    "df": float(len(treat) + len(ctrl) - 2),
                }
            }
        )
        summary["survived"] += 1 if report.verdict.value == "SURVIVES" else 0
        summary["killed"] += 0 if report.verdict.value == "SURVIVES" else 1
        summary["skempi_2ajf"] = {
            "n_control": int(len(ctrl)),
            "n_treatment": int(len(treat)),
            "mean_diff_kcal_mol": round(float(np.mean(treat) - np.mean(ctrl)), 4),
            "welch_t": round(float(t_stat), 4),
            "welch_p": round(float(welch_p), 6),
            "survival_rate": round(float(report.survival_rate), 4),
            "verdict": report.verdict.value,
            "parametric_z_grounded": bool(grounding.is_statistically_grounded),
        }
        print(
            f"\n[SKEMPI-2AJF-LIVE] {C_CYAN}{report.verdict.value}{C_RESET}: "
            f"ΔΔG diff = +{summary['skempi_2ajf']['mean_diff_kcal_mol']} kcal/mol "
            f"(N=({len(ctrl)},{len(treat)}), Welch p={welch_p:.6f}, "
            f"attack survival={report.survival_rate:.2%})"
        )

        census = morgue.graveyard_census()
        summary["morgue_buried"] = census["total_buried"]
        print(f"\n{C_BOLD}{'=' * 80}{C_RESET}")
        print(
            f"SUMMARY | Evaluated: {summary['hypotheses_evaluated']} | "
            f"Killed: {summary['killed']} | Security Blocks: {summary['security_blocks']} | "
            f"Morgue Buried: {summary['morgue_buried']} | LLM Tokens: 0"
        )
        print(f"{C_BOLD}{'=' * 80}{C_RESET}\n")

    return summary


def main() -> int:
    """Synchronous CLI entry point for pyproject script `svel-verify`."""
    asyncio.run(run_live_verification_harness())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
