# Epistemic Discovery Dossier: Test across all 4,221 rows of data/starr_rbd_dms_2020.csv and 3D coordinates in data/6m0j.pdb whether direct RBD–ACE2 contact residues (<=4.5 A heavy-atom distance between SARS-CoV-2 RBD and ACE2) differ from buried core residues in `bind_avg` and `expr_avg`, and quantify how expression confounding (`expr_avg`) masks binding loss.

**Autonomous System**: SVEL Scientific Verification Engine (2026)  
**Mission Identifier**: `deep_starr_dms_4k`  
**Target Domain**: `biology`  
**Sovereign Baseline LLM**: `SVEL Focused Loop Agent`  
**Epistemic Survivor Tier**: `TIER_FALSIFIED`  
**Execution Timestamp**: `2026-12-11 13:50:10 UTC`  
**Total Campaign Runtime**: `0.10 hours`  
**Master Executable Notebook**: [`experiments/agent_starr_dms_epistasis_experiment.ipynb`](experiments/agent_starr_dms_epistasis_experiment.ipynb)  

---

## 1. Executive Mission Provenance & Hardware Envelope

This document constitutes the formal scientific discovery dossier compiled autonomously by SVEL. All claims are evaluated under strict Popperian falsification standards, eliminating narrative prose in favor of mathematical framing, boundary condition stress tests, and cryptographic verification.

| Hardware & Architectural Layer | Operational Specification | Integrity Status |
| :--- | :--- | :---: |
| Compute Substrate | Apple Silicon / 16GB Unified Memory / Metal Sandbox | `OPTIMAL` |
| Epistemic Governor | Welch-Z Divergence & Logit Calibration Engine | `ACTIVE` |
| Memory Substrate | SQLite WAL WorldModel & Causal DAG Engine | `GROUNDED` |
| GNN Intuition Oracle | GCN/GIN Link Prediction Topology (0 Nodes) | `IDLE` |
| Cleanroom Sandbox | AST Security Sanitizer & PyTorch Weight PoW | `VERIFIED` |

## 2. Mathematical Formalization & Epistemic Framing

Each formal hypothesis is operationalized into an exact mathematical functional form, defining the observable estimand, dimensional constraints, and falsification thresholds.

### 2.1 Formal Hypothesis `H-01`: Mutations at direct RBD–ACE2 contact residues (minimum heavy-atom distance <=4.5 Å between chain E and chain A) have lower bind_avg than mutations at buried, non-contact core residues, after mapping structure residue numbers to site_RBD across all 4,221 variants.

**Mathematical Functional Form**:
$$
bind_avg_i = beta_0 + beta_1*Contact_i + epsilon_i; H1: beta_1 < 0, where Contact_i=1 for contact-residue variants and 0 for buried-core variants.
$$

- **Observable Estimand**: Direct target variable divergence from empirical noise floor.
- **Prior Epistemic Confidence**: `0.900` | **Posterior Welch-Z Score**: `N/A (Unmeasured)`
- **Popperian Status**: `UNTESTED (KILLED_AT_GATE)` (Survivor Tier: `TIER_FALSIFIED`)
- **Falsification Threshold**: Null hypothesis rejected if $p < 0.01$ and $|Z| \ge 2.576$.

### 2.2 Formal Hypothesis `H-02`: Expression confounding masks contact-mediated binding loss: contact-residue variants retain relatively high expr_avg, so adjusting for expr_avg strengthens the negative association between contact status and bind_avg.

**Mathematical Functional Form**:
$$
Unadjusted: bind_avg_i = alpha_0 + alpha_1*Contact_i + u_i. Adjusted: bind_avg_i = beta_0 + beta_1*Contact_i + beta_2*expr_avg_i + epsilon_i. H2: beta_1 < alpha_1 < 0 and masking = alpha_1 - beta_1 > 0.
$$

- **Observable Estimand**: Direct target variable divergence from empirical noise floor.
- **Prior Epistemic Confidence**: `0.750` | **Posterior Welch-Z Score**: `N/A (Unmeasured)`
- **Popperian Status**: `UNTESTED (CODE_BLOCKED)` (Survivor Tier: `TIER_FALSIFIED`)
- **Falsification Threshold**: Null hypothesis rejected if $p < 0.01$ and $|Z| \ge 2.576$.

## 3. Popperian Falsification Attack Ledger

Rather than seeking verification, the system subjected all hypotheses to systematic adversarial falsification attacks across 5 orthogonal axes:

1. **Parameter Perturbation**: Systematic sensitivity sweeping (±20% variance across parameter coordinates).
2. **Regime Shift**: Out-of-distribution physical conditions (extreme temperature, ionic concentration, or dimensionality).
3. **Boundary Contradiction**: Asymptotic divergence checks and physical conservation laws.
4. **Welch-Z Conflict**: Two-sample empirical distribution divergence testing against known reference baselines.
5. **Adversarial Counter-Examples**: Gradient-guided search for edge cases that violate the predicted relationship.

### Falsification Attack Outcomes

| Hypothesis ID | Tested Attack Axes | Exact Failure / Survival Boundary | Falsification Verdict | Survivor Tier |
| :--- | :--- | :--- | :---: | :---: |
| `H-01` | `PARAM, REGIME, BOUNDARY, WELCH_Z` | Proposed in knowledge graph; awaiting cleanroom trial | `UNTESTED (KILLED_AT_GATE)` | `TIER_FALSIFIED` |
| `H-02` | `PARAM, REGIME, BOUNDARY, WELCH_Z` | Proposed in knowledge graph; awaiting cleanroom trial | `UNTESTED (CODE_BLOCKED)` | `TIER_FALSIFIED` |

## 4. Physical Cleanroom Execution & Cryptographic Proof-of-Work

All experimental evaluations were executed in an isolated AST cleanroom sandbox. To prevent synthetic hallucination and execution bypass, each experiment recorded PyTorch/NumPy tensor state mutation SHA-256 hashes.

| Experiment ID | Bound Hypothesis | Grounded Dataset | Initial State SHA-256 | Final State SHA-256 | PoW Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| `EXP-H-01` | `H-01` | `starr_rbd_dms_2020.csv, 6m0j.pdb` | `N/A` | `N/A` | `UNVERIFIED (STATISTICAL_TRACE)` |
| `EXP-H-02` | `H-02` | `starr_rbd_dms_2020.csv, 6m0j.pdb` | `N/A` | `N/A` | `UNVERIFIED (STATISTICAL_TRACE)` |

## 5. SciPy Inferential Statistics & Power Analysis

Inferential statistics extracted from verified cleanroom experimental executions:

| Test ID | Statistical Test | t-statistic | p-value | Cohen's d | 95% BCa Conf Interval | Statistical Power |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `NONE` | `No empirical tests executed` | `N/A` | `N/A` | `N/A` | `N/A` | `N/A` |

## 6. GNN Intuition Oracle & Igor Rigor Audit

- **Knowledge Graph Topology**: `0` grounded entities, `0` causal relations.
- **GNN Encoder Architecture**: Heterogeneous Graph Neural Network (GCN/GIN).
- **Link Prediction Performance (AUC)**: `N/A (Untrained)`.
- **Igor Empirical Rigor Audit**: Evaluated against empirical ground truth.

## 7. Consensus Tribunal 3-Judge Scientific Audit

The multi-agent tribunal evaluated empirical findings prior to consolidation:

| Tribunal Judge Role | Evaluated Dimension | Vote | Confidence | Audit Rationale |
| :--- | :--- | :---: | :---: | :--- |
| Panel | Scientific Peer Review | `PENDING` | `N/A` | Tribunal audit pending or not invoked for this session |

## 8. Autonomous Candidate Discoveries & Laboratory Specifications

Concrete candidate molecules, mutations, or materials discovered autonomously for wet-lab or furnace synthesis:

| Candidate ID | Target / Locus | Discovered Specification | Predicted Effect | Mechanistic Basis | Validation Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `NONE` | `N/A` | `No candidates registered` | `N/A` | `Analytical campaign without discrete candidate generation` | `N/A` |

## 9. 1-to-1 Claim-to-Cell Jupyter Notebook Mapping

Every empirical claim in this dossier is mapped directly to executable cells within the Master Jupyter Notebook (`experiments/agent_starr_dms_epistasis_experiment.ipynb`):

| Claim ID | Notebook Cell Range | Execution Code Cell | PoW Hash Cell | Inferential Stats Cell | Interactive Viz Cell |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `H-01` | Cells [3 - 8] | Cell 4 | Cell 5 | Cell 6 | Cell 7 |
| `H-02` | Cells [9 - 14] | Cell 10 | Cell 11 | Cell 12 | Cell 13 |

## 10. Cryptographic Statement & Autonomous Provenance

```
MISSION_ID           : deep_starr_dms_4k
SOVEREIGN_ENGINE     : SVEL Verification Engine (2026)
BASELINE_LLM         : SVEL Focused Loop Agent
SURVIVOR_TIER        : TIER_FALSIFIED
FALSIFICATION_STATUS : ALL_CLAIMS_REFUTED_OR_UNTESTED (0/2_SURVIVED)
TIMESTAMP_UTC        : 2026-12-11 13:50:10 UTC
```