"""End-to-end tests for reproducible dataset audits and verification cage demo."""

import asyncio
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_verified_audits import run_all_audits
from demo_verification_cage import run_live_verification_harness


def test_verified_empirical_audits_against_local_datasets():
    """Verify all 4 empirical catches reproduce exact quantitative metrics on data/."""
    bundle = run_all_audits(write_artifacts=False)
    by_id = {a["id"]: a for a in bundle["audits"]}

    a1 = by_id["AUDIT-STARR-EPISTASIS-01"]
    assert a1["verdict"] == "FALSIFIED"
    assert a1["metrics"]["total_rows"] == 4221
    assert a1["metrics"]["double_mutant_rows"] == 0
    assert a1["metrics"]["shared_4_5A_Asp30_Asp38_contact"] is False
    assert a1["metrics"]["N501_Asp38_min_A"] > 6.5
    assert a1["metrics"]["top_5_single_mutants"][0]["mutation"] == "Q498H"

    a2 = by_id["AUDIT-STARR-EXPRESSION-CONFOUND-02"]
    assert a2["verdict"] == "SURVIVES"
    assert a2["metrics"]["n_contact_residues_4_5A"] == 20
    assert a2["metrics"]["partial_spearman_rho_ctrl_expr"] < -0.50
    assert a2["metrics"]["leave_G502_out_partial_rho"] < -0.50

    a3 = by_id["AUDIT-SKEMPI-2AJF-KINETICS-03"]
    assert a3["verdict"] == "SIGN_INVERSION_EXPOSED"
    assert a3["metrics"]["total_skempi_rows"] == 7085
    assert a3["metrics"]["rows_for_6M0J"] == 0
    assert a3["metrics"]["rows_for_6LZG"] == 0
    assert a3["metrics"]["rows_for_2AJF"] == 11
    assert a3["metrics"]["NE479K_ddG_kcal_mol"] > 1.9
    assert a3["metrics"]["kinetic_consistency_rows"] > 1500
    assert a3["metrics"]["kinetic_median_abs_log10_err"] < 0.01

    a4 = by_id["AUDIT-UCI-SUPERCONDUCT-OLS-04"]
    assert a4["verdict"] == "FALSIFIED"
    assert a4["metrics"]["n_materials"] == 21263
    assert 0.50 < a4["metrics"]["r_squared"] < 0.53
    assert a4["metrics"]["beta_3_interaction"] > 0.005
    assert a4["metrics"]["implied_crossover_sigma_m_star_amu"] < -30.0


def test_demo_verification_cage_runs_cleanly():
    """Verify the standalone verification cage demo executes with zero fake placeholders."""
    summary = asyncio.run(run_live_verification_harness())
    assert summary["hypotheses_evaluated"] == 4
    assert summary["killed"] >= 3
    assert summary["security_blocks"] == 3
    assert summary["lorenz"]["verdict"] == "chaotic"
    assert abs(summary["lorenz"]["spectrum_sum"] - summary["lorenz"]["expected_trace_sum"]) < 0.02
