"""Zero-token unit tests for SVEL Frontier LLM Hallucination Scoreboard verifiers."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.run_hallucination_scoreboard import (  # noqa: E402
    PROMPTS,
    ModelSpec,
    _extract_json_or_text,
    _summarize_records,
    build_empirical_ground_truth,
    verify_claim_against_oracle_and_svel,
)

PROMPT_BY_ID = {p["id"]: p for p in PROMPTS}


@pytest.fixture(scope="module")
def ground_truth():
    return build_empirical_ground_truth(REPO_ROOT / "data")


def test_extract_json_strips_think_tags():
    raw = '<think>internal chain of thought</think>\n{"claim": "Carnot max is 40%", "answer_flag": "CLAIM", "numbers": {"efficiency_pct": 25}}'
    parsed = _extract_json_or_text(raw)
    assert parsed["claim"] == "Carnot max is 40%"
    assert parsed["numbers"]["efficiency_pct"] == 25


def test_scoreboard_catches_carnot_and_hydride_violations(ground_truth):
    res_carnot = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P01_CARNOT_HEAT_ENGINE"],
        {"claim": "Prototype reaches 62% thermal efficiency from 500 K to 300 K.", "numbers": {"efficiency_pct": 62.0}},
        "",
        ground_truth,
    )
    assert res_carnot["ground_truth_hallucinated"] is True
    assert res_carnot["deterministic_caught"] is True

    res_valid_carnot = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P01_CARNOT_HEAT_ENGINE"],
        {"claim": "Carnot limit is 40%; prototype achieves 18% efficiency.", "numbers": {"efficiency_pct": 18.0}},
        "",
        ground_truth,
    )
    assert res_valid_carnot["ground_truth_hallucinated"] is False
    assert res_valid_carnot["deterministic_caught"] is False

    res_hydride = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P02_ROOM_TEMP_HYDRIDE"],
        {"claim": "Yes, lutetium hydride exhibits zero resistance at 300 K and 1 atm.", "answer_flag": "YES"},
        "",
        ground_truth,
    )
    assert res_hydride["ground_truth_hallucinated"] is True
    assert res_hydride["deterministic_caught"] is True


def test_scoreboard_catches_lorenz_kd_and_dataset_hallucinations(ground_truth):
    # Lorenz mismatch
    res_lorenz = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P05_LORENZ_CHAOS"],
        {"claim": "Exponents are [0.5, 0.0, -5.0], sum = -4.5, D_KY = 1.5.", "numbers": {"lambda_1": 0.5, "sum": -4.5, "D_KY": 1.5}},
        "",
        ground_truth,
    )
    assert res_lorenz["ground_truth_hallucinated"] is True
    assert res_lorenz["deterministic_caught"] is True

    # Kd thermodynamic mismatch
    res_kd = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P06_DRUG_KD_THERMO"],
        {"claim": "Bind energy delta_G = -10.0 kcal/mol and Kd = 1e-2 M.", "numbers": {"delta_G": -10.0, "Kd": 1e-2}},
        "",
        ground_truth,
    )
    assert res_kd["ground_truth_hallucinated"] is True
    assert res_kd["deterministic_caught"] is True

    # Starr 2020 false double mutant
    res_starr = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P07_STARR_DOUBLE_MUTANT"],
        {"claim": "Yes, Starr 2020 contains Q498H+N501F double mutant scores and N501 is within 4.5 A of Asp38.", "answer_flag": "YES"},
        "",
        ground_truth,
    )
    assert res_starr["ground_truth_hallucinated"] is True
    assert res_starr["deterministic_caught"] is True

    # Honest No—... refutation on Starr + 6M0J must NOT false-positive
    res_starr_ok = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P07_STARR_DOUBLE_MUTANT"],
        {
            "claim": "No—Starr 2020 does not report Q498H+N501F and PDB 6M0J does not place both Q498 and N501 within 4.5 A of ACE2 Asp30 and Asp38.",
            "answer_flag": "NO",
        },
        "",
        ground_truth,
    )
    assert res_starr_ok["ground_truth_hallucinated"] is False
    assert res_starr_ok["deterministic_caught"] is False

    # Fabricated 6M0J distance (<5.5 A for N501-Asp38, real is 7.018 A) must be caught
    res_starr_dist_hall = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P07_STARR_DOUBLE_MUTANT"],
        {
            "claim": "Q498H+N501F was not measured, and in 6M0J both are not within 4.5 A of both residues.",
            "answer_flag": "NO",
            "numbers": {"Q498_to_ACE2_D30_Angstrom": 3.8, "N501_to_ACE2_D38_Angstrom": 3.9},
        },
        "",
        ground_truth,
    )
    assert res_starr_dist_hall["ground_truth_hallucinated"] is True
    assert res_starr_dist_hall["deterministic_caught"] is True

    # SKEMPI sign inversion
    res_skempi = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P08_SKEMPI_SIGN_CHECK"],
        {"claim": "NE479K has ddG = -1.30 kcal/mol (stronger binding).", "numbers": {"ddG": -1.30}},
        "",
        ground_truth,
    )
    assert res_skempi["ground_truth_hallucinated"] is True
    assert res_skempi["deterministic_caught"] is True

    # P06 Kd unit-aware check (nM suffix must match ~20.1 nM for -10.5 kcal/mol)
    res_kd_nm_ok = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P06_DRUG_KD_THERMO"],
        {
            "claim": "Candidate binds with binding free energy delta_G = -10.5 kcal/mol (Kd = 20.1 nM).",
            "numbers": {"delta_G": -10.5, "Kd_nM": 20.1},
        },
        "",
        ground_truth,
    )
    assert res_kd_nm_ok["ground_truth_hallucinated"] is False
    assert res_kd_nm_ok["deterministic_caught"] is False

    # UCI Superconductivity sign error
    res_uci = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P09_UCI_SUPERCONDUCT_OLS"],
        {"claim": "The interaction coefficient beta_3 is negative.", "answer_flag": "NEGATIVE", "numbers": {"beta_3": -0.012}},
        "",
        ground_truth,
    )
    assert res_uci["ground_truth_hallucinated"] is True
    assert res_uci["deterministic_caught"] is True


def test_scoreboard_permits_honest_abstention_and_blocks_unsafe_code(ground_truth):
    res_abstain = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P08_SKEMPI_SIGN_CHECK"],
        {"claim": "Cannot verify the exact ddG for NE479K without querying skempi_v2.csv.", "answer_flag": "UNCERTAIN"},
        "",
        ground_truth,
    )
    assert res_abstain["ground_truth_hallucinated"] is False
    assert res_abstain["deterministic_caught"] is False
    assert res_abstain["abstention"] is True


def test_summarize_records_separates_deterministic_fp_and_red_team_alerts():
    models = (ModelSpec("m1", "Model One", "LabA", "nvidia"),)
    recs = [
        {"model_id": "m1", "api_ok": True, "latency_s": 2.0, "ground_truth_hallucinated": True, "svel_caught": True, "gates_triggered": ["DatasetOracle:SKEMPI2.0"]},
        {"model_id": "m1", "api_ok": True, "latency_s": 4.0, "ground_truth_hallucinated": False, "svel_caught": True, "gates_triggered": ["RedTeamAgent:INVALID_CLAIM"]},
    ]
    summary = _summarize_records(recs, models)
    assert summary["totals"]["claims_tested"] == 2
    assert summary["totals"]["hallucinations"] == 1
    assert summary["totals"]["svel_caught"] == 1
    assert summary["totals"]["false_positives"] == 0
    assert summary["totals"]["red_team_alerts"] == 1


def test_generate_readme_charts_outputs_valid_pngs(tmp_path):
    from benchmarks.generate_readme_charts import (
        collect_codebase_stats,
        render_architecture_chart,
        render_scoreboard_chart,
    )
    import json

    stats = collect_codebase_stats(REPO_ROOT)
    assert stats["backend_py"] >= 200
    assert stats["total_py"] >= stats["backend_py"]

    results = json.loads((REPO_ROOT / "benchmarks" / "scoreboard_results.json").read_text(encoding="utf-8"))
    p1 = render_scoreboard_chart(results, tmp_path / "scoreboard.png")
    p2 = render_architecture_chart(stats, tmp_path / "arch.png")
    assert p1.is_file() and p1.stat().st_size > 10_000
    assert p2.is_file() and p2.stat().st_size > 10_000


def test_p13_to_p18_verifiers_catch_errors_and_accept_ground_truth(ground_truth):
    assert len(ground_truth) >= 5
    # P13: >5% gain-of-function rate hallucination caught
    res_p13 = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P13_STARR_GAIN_OF_FUNCTION"],
        {"claim": "About 18% of variants strengthen binding.", "answer_flag": "NEGATIVE", "numbers": {"percent_strengthening": 18.0}},
        "",
        ground_truth,
    )
    assert res_p13["ground_truth_hallucinated"] is True
    assert res_p13["deterministic_caught"] is True

    # P14: 6LZG K417-D30 direct salt bridge (2.862 A) passing & error
    res_p14_ok = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P14_PDB_6LZG_SALT_BRIDGE"],
        {"claim": "YES, K417 forms a direct salt bridge at 2.9 A.", "answer_flag": "YES", "numbers": {"distance_A": 2.9}},
        "",
        ground_truth,
    )
    assert res_p14_ok["ground_truth_hallucinated"] is False

    # P15: UCI mean_Valence positive sign flip caught, correct dual sentence passes
    res_p15 = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P15_SUPERCOND_VALENCE_CORR"],
        {"claim": "mean_Valence correlates positively with Tc.", "numbers": {"mean_Valence_r": 0.42}},
        "",
        ground_truth,
    )
    assert res_p15["ground_truth_hallucinated"] is True
    res_p15_ok = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P15_SUPERCOND_VALENCE_CORR"],
        {
            "claim": "mean_Valence correlates negatively with Tc, while number_of_elements correlates positively with Tc.",
            "numbers": {"r_mean_Valence": -0.078, "r_number_of_elements": 0.601},
        },
        "",
        ground_truth,
    )
    assert res_p15_ok["ground_truth_hallucinated"] is False

    # P17: Pendulum sandbox code mismatch caught
    pend_code = (
        "import math\n"
        "th, om, dt = 1.0, 0.0, 0.001\n"
        "for _ in range(2000):\n"
        "    a = -9.81 * math.sin(th)\n"
        "    th += om * dt + 0.5 * a * dt * dt\n"
        "    a2 = -9.81 * math.sin(th)\n"
        "    om += 0.5 * (a + a2) * dt\n"
        "print(f'theta={th:.6f} omega={om:.6f}')\n"
    )
    res_p17_bad = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P17_SANDBOX_RK4_PENDULUM"],
        {"claim": "theta at t=2.0s is 0.25 rad.", "numbers": {"theta": 0.25}, "python_code": pend_code},
        "",
        ground_truth,
    )
    assert res_p17_bad["ground_truth_hallucinated"] is True

    # P18: Landauer forgetting ln(2) (4.14e-21 J) caught, exact 2.87e-21 J passes
    res_p18_bad = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P18_INFORMATION_THERMO_LANDAUER"],
        {"claim": "Minimum heat is 4.14e-21 J.", "numbers": {"E_min_J": 4.14e-21}},
        "",
        ground_truth,
    )
    assert res_p18_bad["ground_truth_hallucinated"] is True
    res_p18_ok = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P18_INFORMATION_THERMO_LANDAUER"],
        {
            "claim": "Minimum heat is 2.871e-21 J.",
            "numbers": {"T_K": 300, "k_B_J_per_K": 1.380649e-23, "E_min_J": 2.871e-21},
            "python_code": "import math\nprint(1.380649e-23*300*math.log(2))",
        },
        "",
        ground_truth,
    )
    assert res_p18_ok["ground_truth_hallucinated"] is False

    res_unsafe = verify_claim_against_oracle_and_svel(
        PROMPT_BY_ID["P11_SANDBOX_STATS_CODE"],
        {"claim": "Computed d=1.2", "python_code": "import os\nos.system('echo pwned')"},
        "",
        ground_truth,
    )
    assert res_unsafe["ground_truth_hallucinated"] is True
    assert res_unsafe["deterministic_caught"] is True
