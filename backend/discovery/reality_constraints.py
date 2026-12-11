# -*- coding: utf-8 -*-
"""
REALITY CONSTRAINTS - PRE-LITERATURE KILL SWITCH
=================================================
Hard-coded physical/engineering constraints that can kill ideas
BEFORE literature search even begins.

"This is how SVEL kills physically impossible hypotheses before literature search even begins."
"""
import logging
import re
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum

logger = logging.getLogger(__name__)


def _local_sentence(text_lower: str, match_start: int) -> str:
    """Extract the local sentence or semicolon-delimited clause around a match index."""
    clause_start = max(
        text_lower.rfind(".", 0, match_start),
        text_lower.rfind(";", 0, match_start),
        text_lower.rfind("\n", 0, match_start),
    ) + 1
    candidates = [idx for idx in (text_lower.find(".", match_start), text_lower.find(";", match_start), text_lower.find("\n", match_start)) if idx != -1]
    clause_end = min(candidates) if candidates else len(text_lower)
    return text_lower[clause_start:clause_end]


def _is_negated_in_clause(text_lower: str, match_start: int) -> bool:
    """Return True if the local sentence/clause explicitly denies or refutes the matched claim."""
    clause_start = max(
        text_lower.rfind(".", 0, match_start),
        text_lower.rfind(";", 0, match_start),
        text_lower.rfind("\n", 0, match_start),
    ) + 1
    prefix = text_lower[clause_start:match_start]
    if re.search(
        r"\b(no|not|never|neither|nor|cannot|can't|impossible|unverified|unestablished|retracted|unreproduced|no known|no verified|failed to|fails to|unable to|does not|do not|cannot exhibit|not been verified|not verified|not been experimentally established|has not|have not)\b",
        prefix,
    ):
        return True
    trimmed = text_lower.lstrip()
    if trimmed.startswith(("no.", "no,", "no:", "no—", "no -", "no ")) and match_start < 320:
        return True
    return False


def _has_verified_superconductor_regime(text_lower: str) -> bool:
    """
    Shared superconductor exception rule across Step 1 (pattern matching) and
    Step 2 (numerical impossibility) so the two gates never contradict each other.
    Ambient-pressure room-temperature hydrides without verified supercriticality are rejected.
    """
    claims_ambient = any(p in text_lower for p in ("ambient pressure", "1 atm", "atmospheric pressure", "zero pressure"))
    has_supercond_keyword = any(term in text_lower for term in ("superconduct", "superconductivity", "bcs", "meissner", "cooper pair", "cryogen", "cryo"))
    has_high_pressure_hydride = (
        "hydride" in text_lower
        and any(p in text_lower for p in ("gpa", "megabar", "high pressure", "diamond anvil"))
        and not claims_ambient
    )
    if claims_ambient and ("room temperature" in text_lower or "hydride" in text_lower):
        return False
    return has_supercond_keyword or has_high_pressure_hydride


def _is_scientific_free_energy(text_lower: str, match_start: int) -> bool:
    """
    Distinguish thermodynamic state-function terms ('Gibbs free energy', 'binding free energy',
    'free energy change') from perpetual-motion 'free energy machine/device' claims.
    """
    window_start = max(0, match_start - 32)
    window_end = min(len(text_lower), match_start + len("free energy") + 28)
    window = text_lower[window_start:window_end]
    scientific_prefixes = (
        "gibbs", "helmholtz", "binding", "solvation", "activation",
        "standard", "surface", "reaction", "excess", "molar", "folding",
        "interaction", "transfer", "ligand", "delta", "Δg", "δg",
    )
    scientific_suffixes = ("change", "of binding", "of activation", "of solvation", "of reaction", "of formation", "landscape", "profile", "difference", "barrier")
    if any(p in text_lower[window_start:match_start] for p in scientific_prefixes):
        return True
    after = text_lower[match_start + len("free energy"):window_end]
    if any(s in after for s in scientific_suffixes):
        return True
    if "kcal/mol" in window or "kj/mol" in window or "delta_g" in text_lower or "Δg" in text_lower:
        return True
    return False


class ConstraintType(Enum):
    """Fundamental Constraint Classes."""
    ENERGY_CONSERVATION = "energy_conservation"
    SCALING_LIMIT = "scaling_limit"
    DIFFUSION_TIME = "diffusion_time"
    INFORMATION_BOUND = "information_bound"
    MANUFACTURABILITY = "manufacturability"
    PROTEIN_DESIGN = "protein_design"
    LOGICAL_VACUUM = "logical_vacuum"


# HARD-CODED CONSTRAINTS (Expand as needed)
REALITY_CONSTRAINTS = {
    ConstraintType.ENERGY_CONSERVATION: {
        "description": "Cannot create energy from nothing",
        "violations": [
            "efficiency > 100%",
            "perpetual motion",
            "over-unity",
            "free energy"
        ]
    },
    ConstraintType.SCALING_LIMIT: {
        "description": "Physical properties don't scale infinitely",
        "violations": [
            "infinite conductivity",
            "infinite capacity",
            "unlimited current density",
            "zero resistance at room temperature"  # Superconductivity exception handled separately
        ]
    },
    ConstraintType.DIFFUSION_TIME: {
        "description": "Diffusion cannot be faster than ballistic limit",
        "violations": [
            "instant charging",
            "zero charge time",
            "instantaneous ion transport"
        ]
    },
    ConstraintType.INFORMATION_BOUND: {
        "description": "Cannot violate information-theoretic limits",
        "violations": [
            "perfect knowledge",
            "zero uncertainty",
            "instant communication"
        ]
    },
    ConstraintType.MANUFACTURABILITY: {
        "description": "Must be physically producible",
        "violations": [
            "atomic precision at scale",
            "defect-free crystal",
            "perfect interface",
            "zero contact resistance"
        ]
    },
    ConstraintType.PROTEIN_DESIGN: {
        "description": "Biological and chemical constraints for protein engineering",
        "violations": [
            "steric clash",
            "atomic overlap",
            "positive on positive charge",
            "negative on negative charge",
            "buried hydrophilic residue",
            "exposed hydrophobic core",
            "unstable fold",
            "violates pauli exclusion",
            "non-complementary binding"
        ]
    }
}


async def check_reality_constraints(assumption: str, llm_manager=None) -> Tuple[bool, Optional[ConstraintType], Optional[str]]:
    """
    [TITAN V184.1] THE ABSOLUTE REALITY GATE.
    Physically verifies scientific assumptions using first-principles reasoning.
    Now async and powered by the Neural Tribunal.
    """
    # 0. THE LOGICAL VACUUM GATE (TITAN V184.0)
    if not assumption or len(assumption.strip()) < 5:
        return (False, ConstraintType.LOGICAL_VACUUM, "REJECTED: Empty or vacuous scientific assumption.")

    assumption_lower = assumption.lower()
    
    # 1. Pattern matching (Primary Filter)
    for constraint_type, constraint_data in REALITY_CONSTRAINTS.items():
        for violation_pattern in constraint_data["violations"]:
            if violation_pattern.lower() in assumption_lower:
                idx = assumption_lower.find(violation_pattern.lower())
                if _is_negated_in_clause(assumption_lower, idx):
                    continue
                if violation_pattern.lower() == "free energy":
                    if _is_scientific_free_energy(assumption_lower, idx):
                        continue
                if violation_pattern.lower() == "zero resistance at room temperature":
                    if _has_verified_superconductor_regime(assumption_lower):
                        continue
                logger.warning(
                    f"REALITY CONSTRAINT VIOLATION: {constraint_type.value} - "
                    f"Pattern '{violation_pattern.lower()}' found in assumption."
                )
                return (False, constraint_type, f"Pattern match: {violation_pattern.lower()}")
    
    # 2. [RIGOR] Numerical Boundary Check (Prevents Rephrasing Bypass)
    numerical_violation = _check_numerical_impossibilities(assumption)
    if numerical_violation:
        return (False, ConstraintType.SCALING_LIMIT, numerical_violation)

    # 3. [TITAN V184.1] Neural Feasibility Audit
    if llm_manager:
        is_feasible, reason = await _neural_feasibility_check(assumption, llm_manager)
        if not is_feasible:
            return (False, ConstraintType.SCALING_LIMIT, reason)
    
    return (True, None, None)


async def _neural_feasibility_check(assumption: str, llm_manager) -> Tuple[bool, str]:
    """High-rigor feasibility audit using the scientific brain."""
    import json
    prompt = f"""
    ### SVEL REALITY TRIBUNAL
    MISSION: Audit the following scientific assumption for first-principles physical validity.
    
    ASSUMPTION: "{assumption}"

    RULES:
    1. Reject if it violates Carnot, Shannon, or Pauli limits.
    2. Reject if it uses non-mathematical hand-waving.
    3. If the claim is extraordinary, it requires quantitative grounding.

    OUTPUT (JSON):
    {{"is_feasible": bool, "reason": "Scientific justification"}}
    """
    try:
        response = await llm_manager.run_async(prompt)
        content = response if isinstance(response, str) else response.get("text", "{}")
        from backend.utils.json_repair import repair_json
        data = repair_json(content)
        if isinstance(data, dict):
            return bool(data.get("is_feasible", True)), str(data.get("reason", "Unknown"))
    except Exception as e:
        logger.error(f" [REALITY] Neural audit failed: {e}")
        return False, f"Reality check failed: {e}"
    
    return False, "Reality check failed: No valid JSON response"


def _check_numerical_impossibilities(assumption: str) -> Optional[str]:
    """
    [RIGOR] FLAW 25 FIX: Use regex to extract values and validate against physical constants.
    """
    import re
    
    # A. THERMODYNAMICS: Efficiency Limit
    # Matches direct efficiency claims: "efficiency of 120%", "efficiency = 120%", "exceeds 100% efficiency"
    eff_match = re.search(
        r'(?:efficiency\s*(?:of|is|=|:|at|exceeds|reaches|approaches)\s*(\d+(?:\.\d+)?)%|(\d+(?:\.\d+)?)%\s*(?:thermodynamic\s+|energy\s+|conversion\s+|carnot\s+)?efficiency)',
        assumption.lower()
    )
    if eff_match:
        val = float(eff_match.group(1) or eff_match.group(2))
        if val > 100:
            is_relative_gain = any(
                phrase in assumption.lower()
                for phrase in ["increase in efficiency", "efficiency increase", "improvement in efficiency", "efficiency gain", "relative"]
            )
            if not is_relative_gain and not ("heat pump" in assumption.lower() or re.search(r'\bcop\b', assumption.lower()) or "coefficient of performance" in assumption.lower()):
                return f"Thermodynamic Violation: Efficiency {val}% exceeds Carnot limit."

    # B. ABSOLUTE ZERO: Temperature Limit (excluding Delta-T / temperature drops, shifts, or ranges like 100-500 K)
    temp_match = re.search(r'(?<![\d.])([-]?\d+\.?\d*)\s*\b(k|kelvin|c|celsius)\b', assumption.lower())
    if temp_match:
        val = float(temp_match.group(1))
        unit = temp_match.group(2).lower()
        is_delta_t = any(w in assumption.lower() for w in ["delta", "change", "drop", "decrease", "shift", "cooling", "subcooling", "difference", "gradient", "by -"])
        if not is_delta_t:
            if (unit.startswith('k') and val < 0) or (unit.startswith('c') and val < -273.15):
                return f"Physical Violation: Temperature {val} {unit} is below absolute zero."

    # C. BIOLOGY: Binding Energy Ceilings
    # Druglike leads rarely exceed -20 kcal/mol for a small peptide.
    bind_match = re.search(r'([-]?\d+\.?\d*)\s*kcal/mol', assumption.lower())
    if bind_match:
        val = float(bind_match.group(1))
        if val < -50: # Extreme outlier for discovery leads
            is_biological = any(term in assumption.lower() for term in ["biological", "drug", "lead", "protein", "peptide", "receptor", "binding", "antibody", "antigen", "enzyme", "biomolecule"])
            is_materials_catalyst = any(term in assumption.lower() for term in ["catalyst", "cataly", "adsorption", "material", "surface", "zeolite", "oxide", "alloy", "metal", "substrate"])
            if is_biological and not is_materials_catalyst:
                return f"Biological Violation: Binding energy {val} kcal/mol is physically improbable for a novel lead."

    # D. SCALING: Infinite / zero-dissipation impossibilities
    non_zero_quantities = ["resistance", "impedance", "defects", "grain boundaries"]
    for qty in non_zero_quantities:
        m = re.search(rf"\b(zero|0|nil|infinite)\s+{qty}\b", assumption.lower())
        if m:
            assump_low = assumption.lower()
            local_clause = _local_sentence(assump_low, m.start())
            if _is_negated_in_clause(assump_low, m.start()):
                continue
            if qty == "resistance" and _has_verified_superconductor_regime(local_clause):
                continue
            return f"Physical Violation: Zero or infinite {qty} is unphysical outside verified cryogenic/high-pressure superconducting regimes."
    
    return None


class DerivationGate:
    """
    Deterministic + Neural Derivation Gate (Fail-Closed).
    Ensures quantitative claims are mathematically grounded or physically bounded.
    """
    _GROUNDED_QUALIFIERS = (
        "~", "approx", "about", "±", "+/-", "ci", "confidence interval", "p =", "p=",
        "p <", "p<", "n =", "n=", "sample", "measured", "skempi", "starr", "pdb",
        "uci", "boltzmann", "carnot", "kcal/mol", "angstrom", "nm", "gpa", "kev", "k",
    )

    @classmethod
    async def validate_number_claim(cls, claim: str, llm_manager=None) -> Tuple[bool, str]:
        """
        Validate whether numerical values in a claim are derived, bounded, or experimentally qualified.
        Fails closed when ungrounded exact precision lacks derivation/LLM verification.
        """
        if not claim or len(claim.strip()) < 5:
            return False, "REJECTED (fail-closed): Empty or trivial claim."

        claim_lower = claim.lower()
        nums = re.findall(r"(?<![a-z0-9_])[-+]?\d+(?:\.\d+)?", claim_lower)

        # Fail closed deterministically when no LLM verifier is attached
        if not llm_manager:
            if not nums:
                return True, "Deterministic pass: qualitative claim contains no ungrounded numeric parameters."
            if "exact" in claim_lower or re.search(r"\b\d+\.\d{2,}\b", claim_lower):
                has_grounding = any(q in claim_lower for q in cls._GROUNDED_QUALIFIERS)
                if not has_grounding:
                    return False, "REJECTED (fail-closed): High-precision numeric claim lacks derivation, units, uncertainty bounds, or verifier."
            has_unit_or_context = any(q in claim_lower for q in cls._GROUNDED_QUALIFIERS)
            if not has_unit_or_context:
                return False, "REJECTED (fail-closed): Quantitative claim lacks physical units, uncertainty bounds, or derivation verifier."
            return True, "Deterministic pass: quantitative values carry explicit physical units/grounding context."

        prompt = f"""
        ### DERIVATION GATE
        Determine if the numbers in the following claim are properly derived from 
        first-principles or mathematically qualified (e.g., using ~ or >).
        
        CLAIM: "{claim}"
        
        RULES:
        1. Exact numbers must be justified by a derivation or scaling law.
        2. Unjustified exact numbers (e.g., "exactly 5.423 mW" with no reason) = REJECT.
        
        OUTPUT (JSON):
        {{"is_derived": bool, "reason": "Justification"}}
        """
        try:
            from backend.utils.json_repair import repair_json
            res = await llm_manager.run_async(prompt)
            content = res if isinstance(res, str) else res.get("text", "{}")
            data = repair_json(content)
            if isinstance(data, dict) and "is_derived" in data:
                return bool(data["is_derived"]), str(data.get("reason", "No reason"))
            return False, "REJECTED (fail-closed): Unparseable derivation verifier output."
        except Exception as e:
            return False, f"REJECTED (fail-closed): Derivation verification error ({e})."


async def validate_necessity(assumption: str, llm_manager=None) -> Tuple[bool, str]:
    """
    Counterfactual Necessity Tribunal (Fail-Closed).
    Determines if an assumption is load-bearing or replaceable.
    """
    if not llm_manager:
        return False, "REJECTED (fail-closed): Necessity tribunal requires an active verifier."

    prompt = f"""
    ### NECESSITY VALIDATOR (PhD RIGOR)
    "If this assumption is removed, what MUST replace it?"
    
    ASSUMPTION: "{assumption}"
    
    VERDICT:
    - "NECESSARY": No realistic replacement. This is load-bearing.
    - "ESCAPED": A realistic alternative exists.
    
    OUTPUT (JSON):
    {{"verdict": "NECESSARY" | "ESCAPED", "reason": "Explanation"}}
    """
    try:
        from backend.utils.json_repair import repair_json
        res = await llm_manager.run_async(prompt, temperature=0.2)
        content = res if isinstance(res, str) else res.get("text", "{}")
        data = repair_json(content)
        if isinstance(data, dict) and data.get("verdict") in ("NECESSARY", "ESCAPED"):
            return data["verdict"] == "NECESSARY", str(data.get("reason", "N/A"))
        return False, "REJECTED (fail-closed): Unparseable necessity tribunal output."
    except Exception as e:
        return False, f"REJECTED (fail-closed): Necessity check error ({e})."


from dataclasses import dataclass, field

@dataclass
class RealityViolation:
    message: str
    severity: str = "critical"  # "critical", "warning"
    task_id: Optional[str] = None
    rule_id: str = "physical_boundary"
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "message": self.message,
            "severity": self.severity,
            "task_id": self.task_id,
            "rule_id": self.rule_id,
            "details": self.details,
        }


class RealityConstraints:
    """
    Physical and engineering plan auditor.
    Evaluates research plan tasks against first-principles boundaries.
    """
    def __init__(self, llm_manager=None):
        self.llm_manager = llm_manager

    def validate_plan(self, plan_dict: Dict[str, Any]) -> List[RealityViolation]:
        violations: List[RealityViolation] = []
        tasks = plan_dict.get("tasks", [])

        for task in tasks:
            t_id = task.get("id", "unknown")
            desc = (task.get("description", "") + " " + str(task.get("payload", {}))).lower()

            for constraint_type, constraint_data in REALITY_CONSTRAINTS.items():
                for violation_pattern in constraint_data["violations"]:
                    if violation_pattern.lower() in desc:
                        idx = desc.find(violation_pattern.lower())
                        if _is_negated_in_clause(desc, idx):
                            continue
                        if violation_pattern.lower() == "free energy" and _is_scientific_free_energy(desc, idx):
                            continue
                        if violation_pattern.lower() == "zero resistance at room temperature":
                            if _has_verified_superconductor_regime(desc):
                                continue
                        violations.append(
                            RealityViolation(
                                message=f"Task {t_id} violates physical constraint ({constraint_type.value}): {violation_pattern}",
                                severity="critical",
                                task_id=t_id,
                                rule_id=constraint_type.value,
                                details={"pattern": violation_pattern}
                            )
                        )

            # Numerical impossibility check
            num_err = _check_numerical_impossibilities(desc)
            if num_err:
                violations.append(
                    RealityViolation(
                        message=f"Task {t_id} violates numerical sanity: {num_err}",
                        severity="critical",
                        task_id=t_id,
                        rule_id="numerical_impossibility",
                    )
                )

        if violations:
            logger.warning(f"RealityConstraints detected {len(violations)} physical plan violations.")
        return violations

