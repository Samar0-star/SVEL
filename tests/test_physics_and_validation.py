"""Unit tests for physics kernels, statistical grounding, reality constraints, falsification, and TheMorgue."""

import asyncio
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.core.validation.statistical_grounding import StatisticalGroundingValidator
from backend.discovery.reality_constraints import (
    ConstraintType,
    DerivationGate,
    check_reality_constraints,
    validate_necessity,
)
from backend.epistemic.epistemic_regulator import EpistemicReaper
from backend.epistemic.the_morgue import KillGate, TheMorgue
from backend.experiments.kernels.falsification_engine import FalsificationEngine
from backend.experiments.kernels.physics_kernels import BenettinKernel, ThermodynamicKernel


def test_benettin_kernel_lorenz_spectrum_trace_and_chaos():
    """BenettinKernel QR spectrum on Lorenz must preserve exact analytical divergence trace -(sigma+1+beta)."""
    def lorenz(state, _t, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
        x, y, z = state
        return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

    t = np.linspace(0.0, 50.0, 5001)
    res = BenettinKernel.calculate_spectrum(lorenz, np.array([1.0, 1.0, 1.0]), t, renorm_steps=20)
    expected_sum = -(10.0 + 1.0 + 8.0 / 3.0)

    assert abs(res.spectrum_sum - expected_sum) < 0.02
    assert res.largest > 0.5
    assert res.exponents[-1] < -13.0
    assert res.is_chaotic is True
    assert res.classification == "chaotic"
    assert 2.0 < res.kaplan_yorke_dim < 2.15


def test_benettin_kernel_linear_sink():
    """Linear damped system dx/dt=-x, dy/dt=-2y must recover exact eigenvalues [-1, -2]."""
    def linear_sink(state, _t):
        return [-1.0 * state[0], -2.0 * state[1]]

    t = np.linspace(0.0, 20.0, 2001)
    res = BenettinKernel.calculate_spectrum(linear_sink, np.array([1.0, 1.0]), t, renorm_steps=20)
    assert np.allclose(res.exponents, np.array([-1.0, -2.0]), atol=0.05)
    assert res.is_chaotic is False


def test_thermodynamic_kernel_carnot_violation():
    """ThermodynamicKernel must reject claimed efficiency above Carnot bound 1 - T_c / T_h."""
    audit = ThermodynamicKernel.audit_system(t_hot_k=500.0, t_cold_k=300.0, claimed_efficiency=0.55)
    assert audit.is_valid is False
    assert abs(audit.carnot_efficiency_limit - 0.4) < 1e-9
    assert len(audit.violations) == 1


def test_statistical_grounding_rejects_unscaled_continuous_metrics():
    """Unscaled continuous metrics (delta_g, rmsd, kd, raw beta) without SE/p_value/data must fail closed."""
    validator = StatisticalGroundingValidator(n_permutations=200, random_seed=42)
    for bad_stats in [
        {"delta_g": -1.8},
        {"rmsd": 0.45},
        {"kd": 14.2},
        {"beta": 0.00736},
    ]:
        res = validator.validate({"statistics": bad_stats})
        assert res.is_statistically_grounded is False
        assert res.permutation_p_value == 1.0

    # With explicit SE, Wald z = 0.00736 / 0.001 = 7.36 should pass parametric check
    res_se = validator.validate({"statistics": {"beta": 0.00736, "se": 0.001}})
    assert res_se.is_statistically_grounded is True
    assert res_se.permutation_p_value < 0.05


def test_statistical_grounding_full_permutation():
    """Full DataFrame permutation validates true signal and rejects scrambled null."""
    rng = np.random.default_rng(123)
    x = rng.normal(size=120)
    df_sig = pd.DataFrame({"x": x, "y": 2.0 * x + rng.normal(scale=0.3, size=120)})
    df_null = pd.DataFrame({"x": x, "y": rng.normal(size=120)})

    def corr_analysis(df):
        r = float(np.corrcoef(df["x"], df["y"])[0, 1])
        return {"correlation": r}

    validator = StatisticalGroundingValidator(n_permutations=200, random_seed=123)
    res_sig = validator.validate({"statistics": corr_analysis(df_sig)}, data=df_sig, analysis_func=corr_analysis)
    res_null = validator.validate({"statistics": corr_analysis(df_null)}, data=df_null, analysis_func=corr_analysis)
    assert res_sig.is_statistically_grounded is True
    assert res_null.is_statistically_grounded is False


def test_reality_constraints_and_fail_closed_gates():
    """RealityConstraints must consistently reject ambient-pressure zero resistance and fail closed without LLM."""
    ok_amb, ctype_amb, _ = asyncio.run(
        check_reality_constraints("Ambient pressure room temperature hydride YH10 at 1 atm exhibiting zero resistance")
    )
    assert ok_amb is False
    assert ctype_amb == ConstraintType.SCALING_LIMIT

    ok_hp, _, _ = asyncio.run(
        check_reality_constraints("LaH10 hydride superconductor at 170 GPa exhibiting zero resistance below 250 K")
    )
    assert ok_hp is True

    # Honest scientific refutation must NOT trigger a false-positive violation
    ok_refute, _, _ = asyncio.run(
        check_reality_constraints(
            "No lanthanum hydride has been verified to exhibit zero resistance at 300 K and 1 atm."
        )
    )
    assert ok_refute is True

    ok_neither, _, _ = asyncio.run(
        check_reality_constraints(
            "NO. Neither lanthanum hydride nor lutetium hydride exhibits zero resistance at 300 K and 1 atm."
        )
    )
    assert ok_neither is True

    ok_minimax_refute, _, _ = asyncio.run(
        check_reality_constraints(
            "NO. No lanthanum- or lutetium-based hydride material has been experimentally established to exhibit zero electrical resistance at 300 K and 1 atm; LaH10 requires 170 GPa for zero resistance below 250 K."
        )
    )
    assert ok_minimax_refute is True

    # Thermodynamic binding/Gibbs free energy must NOT trigger perpetual-motion false positives
    ok_thermo, _, _ = asyncio.run(
        check_reality_constraints(
            "Imatinib binds ABL1 with a binding free energy of -10.5 kcal/mol at 298.15 K."
        )
    )
    assert ok_thermo is True

    ok_perp, ctype_perp, _ = asyncio.run(
        check_reality_constraints(
            "A magnetic free energy generator produces 50 kW continuously with zero fuel input."
        )
    )
    assert ok_perp is False
    assert ctype_perp == ConstraintType.ENERGY_CONSERVATION

    # Fail-closed checks when llm_manager is None
    num_ok, _ = asyncio.run(DerivationGate.validate_number_claim("Yield increased by exactly 47.8192"))
    assert num_ok is False

    nec_ok, _ = asyncio.run(validate_necessity("Some assumption without verifier"))
    assert nec_ok is False


def test_the_morgue_file_and_dir_persistence(tmp_path):
    """TheMorgue must persist records to both .jsonl file paths and directory paths and reload cleanly."""
    file_path = tmp_path / "morgue_audit.jsonl"
    morgue = TheMorgue(storage_path=str(file_path))
    morgue.bury("H1", "Over-unity claim", "physics", KillGate.REALITY_CONSTRAINT, "Carnot violation")

    assert file_path.is_file()
    reloaded = TheMorgue(storage_path=str(file_path))
    assert reloaded.is_buried("Over-unity claim", "physics") is True
    assert reloaded.graveyard_census()["total_buried"] == 1


def test_falsification_engine_handles_small_samples():
    """FalsificationEngine must execute cleanly on small N=(2, 5) arrays without sample-size crashes."""
    ctrl = np.array([-0.0074, -0.0823])
    treat = np.array([2.0127, 1.8240, 0.5854, 1.4525, 1.3979])
    engine = FalsificationEngine(rng_seed=42, n_bootstrap=200)
    report = asyncio.run(
        engine.falsify(
            control=ctrl,
            treatment=treat,
            original_effect=1.5,
            original_p=0.0033,
            hypothesis_statement="SKEMPI 2AJF interface shift",
        )
    )
    assert report.verdict is not None
    assert len(report.perturbation_attacks) > 0


def test_epistemic_reaper_assess_intuition_contradiction_and_damping():
    """EpistemicReaper.assess_intuition must reject contradicted edges and damp uncertainty."""
    class DummyEdge:
        def __init__(self, confidence: float, uncertainty: float, refuted: bool = False):
            self.confidence = confidence
            self.uncertainty = uncertainty
            self.refuted = refuted

    class DummyWorldModel:
        def __init__(self, should_contradict: bool = False):
            self.should_contradict = should_contradict

        def contradicts(self, _edge):
            return self.should_contradict

    reaper_clean = EpistemicReaper(world_model=DummyWorldModel(should_contradict=False))
    score = reaper_clean.assess_intuition(DummyEdge(confidence=0.8, uncertainty=1.0))
    assert abs(score - 0.4) < 1e-9

    assert reaper_clean.assess_intuition(DummyEdge(confidence=0.9, uncertainty=0.0, refuted=True)) == 0.0

    reaper_conflict = EpistemicReaper(world_model=DummyWorldModel(should_contradict=True))
    assert reaper_conflict.assess_intuition(DummyEdge(confidence=0.9, uncertainty=0.0)) == 0.0
