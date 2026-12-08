# SVEL: Scientific Verification Engine Layer

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Verification Cage](https://img.shields.io/badge/Verification%20Cage-Zero--Token%20Python-cyan.svg)](demo_verification_cage.py)
[![Architecture](https://img.shields.io/badge/Architecture-Popperian%20Verification-emerald.svg)](docs/ARCHITECTURE.md)
[![Verified Audits](https://img.shields.io/badge/Empirical%20Audits-4%20Reproducible%20Datasets-orange.svg)](benchmarks/run_verified_audits.py)

**Deterministic Physical Reality Gates, Statistical Permutation Cages, and Hermetic Code Verification for AI Scientific Discovery.**

[Install & BYOK](#-install--byok-setup) • [Interactive CLI](#-cli-quickstart) • [Zero-Token Cage](#-zero-token-verification) • [Verified Empirical Catches](#-verified-empirical-catches) • [Architecture](docs/ARCHITECTURE.md) • [Executed Notebooks](experiments/) • [Audit Dossiers](reports/dossiers/)

</div>

---

## Core Design Principle

Generative language models routinely invent unphysical hypotheses, invert energy signs, cite non-existent subsets in public datasets, or evade sanity checks through confirmation bias. **SVEL** enforces external, deterministic verification across its modular Python verification and orchestration backend ([`backend/`](backend/)):

1. **Pre-Experiment Physical Gates** ([`backend/discovery/reality_constraints.py`](backend/discovery/reality_constraints.py)): Rejects over-unity thermodynamics, unphysical ambient-pressure zero-resistance claims, sub-zero Kelvin errors, and fails closed on ungrounded exact numeric claims (`DerivationGate`).
2. **Physics & Dynamical Systems Kernels** ([`backend/experiments/kernels/physics_kernels.py`](backend/experiments/kernels/physics_kernels.py)): Carnot, Stefan-Boltzmann, and Gibbs bounds (`ThermodynamicKernel`), symplectic Størmer-Verlet / Yoshida integrators, and QR-Benettin Lyapunov spectrum analysis (`BenettinKernel`).
3. **Adversarial Popperian Falsification & The Morgue** ([`backend/experiments/kernels/falsification_engine.py`](backend/experiments/kernels/falsification_engine.py), [`backend/epistemic/the_morgue.py`](backend/epistemic/the_morgue.py)): Perturbation attacks (outliers, noise, label swaps, dropout), confounding checks, specification curves, and persistent JSONL tombstone storage preventing circular re-proposals.
4. **Statistical Grounding Validator** ([`backend/core/validation/statistical_grounding.py`](backend/core/validation/statistical_grounding.py)): Non-parametric Monte Carlo permutation testing that rejects raw unscaled continuous metrics (`delta_g`, `rmsd`, `kd`, unstandardized `beta`) fail-closed unless paired with data+resampling, standard error, or exact `p_value`.
5. **AST Security & Hermetic Subprocess Cage** ([`backend/sandbox/ast_inspector.py`](backend/sandbox/ast_inspector.py), [`backend/sandbox/execution_cage.py`](backend/sandbox/execution_cage.py)): Static AST enforcement blocking aliased `os` escapes, destructive filesystem calls, forbidden builtins/reflection, and isolated subprocess execution with environment secrets stripped.
6. **Multi-Cycle Research & Discovery Orchestrators** ([`backend/orchestration/deep_research_orchestrator.py`](backend/orchestration/deep_research_orchestrator.py), [`backend/discovery/discovery_orchestrator.py`](backend/discovery/discovery_orchestrator.py)): Coordinates multi-cycle research loops, claim-to-cell Jupyter notebook export ([`backend/tools/jupyter_exporter.py`](backend/tools/jupyter_exporter.py)), and Epistemic Discovery Dossier compilation ([`backend/core/epistemic_dossier.py`](backend/core/epistemic_dossier.py)).

---

## Install & BYOK Setup

Install SVEL in editable mode (exposes the `svel` and `svel-verify` CLI entry points):

```bash
git clone https://github.com/Samar0-star/SVEL.git
cd SVEL
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

*(Optional heavy ML/PDF/bio extras: `pip install -e ".[ml]"` or `pip install -e ".[all]"`.)*

### Bring Your Own Key (BYOK) & Smart Tiered Routing

SVEL requires **only ONE API key** from any supported provider. Complex scientific tasks (`hypothesis_generation`, `decomposition`, `deep_synthesis`, `code_generation`, `consensus`) automatically route to your provider's frontier **Complex** tier, while lightweight tasks (`routing`, `summarization`, `fact_checking`, `qa`, `search_query`) route to the **Normal/Fast** tier:

| Provider | Env Variable | Default Complex Tier | Default Normal/Fast Tier |
| :--- | :--- | :--- | :--- |
| **Anthropic** | `ANTHROPIC_API_KEY` | `claude-fable-5-2` / `claude-opus-5-5` | `claude-sonnet-5-5` / `claude-haiku-5-5` |
| **Google (Gemini)** | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `gemini-4-neon` / `gemini-4-carbon` | `gemini-4-hydrogen` |
| **OpenAI** | `OPENAI_API_KEY` | `gpt-6.2-astra` | `gpt-6.2-sol` |
| **OpenRouter** | `OPENROUTER_API_KEY` | `openai/gpt-6.2-astra` (`anthropic/claude-opus-5.5`) | `google/gemini-4-hydrogen` (`openai/gpt-6.2-sol`) |

When you run `svel` for the first time with no configured key (or run `svel --setup`), the interactive onboarding wizard:
1. Prompts you to pick a provider (`1`–`4`) and paste a **masked** API key (never logged or committed).
2. Displays the provider's pre-configured **Complex** vs **Normal** models and lets you press `Enter` for tiered auto-routing or enter custom model IDs.
3. Saves configuration cleanly to `~/.svel/.env` (`chmod 600`), `./.env` (gitignored), or keeps it session-only in memory.

You can also configure via `.env` manually using [`.env.example`](.env.example), or override tiers via `SVEL_PRIMARY_PROVIDER`, `SVEL_COMPLEX_MODEL`, and `SVEL_FAST_MODEL`.

---

## CLI Quickstart

### 1. Interactive Session (`svel> `)

```bash
svel
```

Built-in slash commands inside `svel> `:

| Command | Description |
| :--- | :--- |
| `/help` | Show available commands and usage |
| `/keys` | Switch or update your BYOK provider and API key |
| `/model [complex] [normal]` | Inspect or update Complex & Normal/Fast model routing |
| `/status` | Show active provider, masked key, model tiers, health, and latest outputs |
| `/doctor` | Run zero-token system, dependency, backend, and provider diagnostics |
| `/verify <file_or_claim>` | Run zero-token reality, derivation, or AST security checks |
| `/exit` | Exit interactive mode |

### 2. One-Shot Research Campaign + Live Notebook & Report Flow

```bash
svel "Investigate thermodynamic determinants of spike-receptor mutations" \
  --domain biology \
  --hours 2.0 \
  --cycles 4
```

Every campaign connects directly to `DeepResearchOrchestrator` (`hypothesis generation -> experiment design -> verification gates -> executed .ipynb notebook -> epistemic dossier`), streams phase progress to your terminal, and prints the generated output paths:
- **Master Jupyter Notebook (`.ipynb`)**: `reports/notebooks/<mission>_master.ipynb` (1-to-1 claim-to-cell mapping with executable code, PoW SHA-256 hashes, SciPy stats, and Plotly figures)
- **Epistemic Discovery Dossier (`.md` & `.json`)**: `reports/discovery_dossier_<mission>.md` and `.json`

---

## Zero-Token Verification

Every verification gate, empirical audit, notebook check, and unit test runs locally with **zero API keys**:

```bash
# 1. System & provider diagnostics
svel doctor

# 2. Verify a scientific claim or Python/notebook file deterministically (0 LLM tokens)
svel verify "Thermoelectric cell achieving over-unity efficiency of 108% at T_H=500 K and T_C=300 K"
svel verify backend/sandbox/execution_cage.py

# 3. Smoke-test end-to-end orchestrator artifact generation (notebook + dossier) without API keys
svel "Test hypothesis verification pipeline" --dry-run

# 4. Run full deterministic verification cage (Reality gates, Lorenz Lyapunov, AST sandbox, SKEMPI 2AJF)
svel-verify
# or: python3 demo_verification_cage.py

# 5. Reproduce all 4 empirical dataset audits from raw files in data/
python3 benchmarks/run_verified_audits.py

# 6. Run full Pytest suite
python3 -m pytest -v
```

### Observed Output (`python3 demo_verification_cage.py`)

```text
[THERMO-OVERUNITY-01] KILLED at Reality/Thermodynamic Gate (0.06 ms)
  └─ Diagnostic: Pattern match: over-unity
  └─ Carnot Upper Bound (500K/300K): 0.4000
[HYDRIDE-AMBIENT-02] KILLED at Reality/Thermodynamic Gate (0.48 ms)
  └─ Diagnostic: Physical Violation: Zero or infinite resistance is unphysical outside verified cryogenic/high-pressure superconducting regimes.
[UNGROUNDED-NUM-03] KILLED at Derivation Gate (fail-closed, 0.23 ms)
  └─ Diagnostic: REJECTED (fail-closed): High-precision numeric claim lacks derivation, units, uncertainty bounds, or verifier.

[PHYSICS-LORENZ-01] VERIFIED QR-Benettin Spectrum:
  ├─ Exponents: [0.7116, -0.0071, -14.3712]
  ├─ Trace Sum: -13.6667 (Analytical -(sigma+1+beta) = -13.6667)
  └─ D_KY=2.0490 (chaotic)

[AST-SANDBOX-01] VERIFIED: Blocked 3/3 exploit bypasses; isolated subprocess compute OK.
[SKEMPI-2AJF-LIVE] FRAGILE: ΔΔG diff = +1.4993 kcal/mol (N=(2,5), Welch p=0.003298, attack survival=62.50%)
```

---

## Verified Empirical Catches

All four findings below are reproduced directly by [`benchmarks/run_verified_audits.py`](benchmarks/run_verified_audits.py) and exported to [`benchmarks/verified_audit_results.json`](benchmarks/verified_audit_results.json) & [`reports/dossiers/verified_empirical_audits.md`](reports/dossiers/verified_empirical_audits.md):

| Audit ID | Dataset (`data/`) | Verified Empirical Result | Outcome |
| :--- | :--- | :--- | :---: |
| **`AUDIT-STARR-EPISTASIS-01`** | [`starr_rbd_dms_2020.csv`](data/starr_rbd_dms_2020.csv) (`4,221` rows) + [`6m0j.pdb`](data/6m0j.pdb) | Refuted an LLM claim of `Q498H+N501F` positive double-mutant epistasis sharing a `<4.5 Å` `Asp30`/`Asp38` pocket: Starr 2020 contains **0 double mutants** (`201` WT, `201` `*`, `3,819` missense; `3,797` non-null), and `6M0J` measurements show `N501–Asp38 = 7.018 Å` and `Asp30 > 16.3 Å` from both. | **`FALSIFIED`** |
| **`AUDIT-STARR-EXPRESSION-CONFOUND-02`** | [`starr_rbd_dms_2020.csv`](data/starr_rbd_dms_2020.csv) (`N=3,797`) + [`6m0j.pdb`](data/6m0j.pdb) | Extracted all **20** heavy-atom `<=4.5 Å` RBD–ACE2 contacts in `6M0J`; showed folding-expression confounding (`mean expr -0.271 vs -1.165`, `bind–expr r = +0.6431`) masks direct binding intolerance until controlled, jumping partial Spearman from unadjusted `r = -0.0768` to `rho = -0.5464` (`p = 1.441e-294`; `rho = -0.5241` without `G502`). | **`SURVIVES`** |
| **`AUDIT-SKEMPI-2AJF-KINETICS-03`** | [`skempi_v2.csv`](data/skempi_v2.csv) (`7,085` rows) + [`2ajf.pdb`](data/2ajf.pdb) | Verified SKEMPI 2.0 has `0` entries for `6M0J`/`6LZG` and `11` rows for `2AJF_A_E` (`7` quantitative + `4` `n.b.`); measured real `NE479K` at `+2.0127 kcal/mol` (`30×` binding loss), exposing sign-inverted `-1.30 kcal/mol` claims. Cross-checked `Kd_mut` vs `koff_mut/kon_mut` across `1,844` kinetic rows (median `\|log10 err\| = 0.00349`). | **`SIGN_INVERSION_EXPOSED`** |
| **`AUDIT-UCI-SUPERCONDUCT-OLS-04`** | [`superconduct.zip`](data/superconduct.zip) (`21,263` rows) | Exact OLS `log(Tc) ~ log(omega_D) + sigma_M*log(omega_D) + controls` (`R² = 0.5141`) refuted predicted disorder attenuation (`beta_3 < 0`, `sigma_M* ~ +2 amu`), measuring strictly positive `beta_3 = +0.007360` (`95% CI [0.0033, 0.0115]`, `p = 4.402e-4`, unphysical `sigma_M* = -73.42 amu`). | **`FALSIFIED`** |

---

## Executed Notebooks (`experiments/`)

All notebooks under [`experiments/`](experiments/) are executed end-to-end with stored cell outputs:

* [`Investigate_thermodynamic_and_electrostatic_determ_master.ipynb`](experiments/Investigate_thermodynamic_and_electrostatic_determ_master.ipynb): Dual `2AJF`/`6LZG` heavy-atom geometry, Debye-Hückel screening, SKEMPI 2.0 `TE487S` replicate reconciliation, and Welch `t` (`p = 3.298e-3`), Mann-Whitney `U` (`p = 0.0952` `2/21` floor), and permutation testing (`p = 0.0370`).
* [`Starr_2020_DMS_Epistasis_and_Confound_Audit.ipynb`](experiments/Starr_2020_DMS_Epistasis_and_Confound_Audit.ipynb): `Starr 2020` (`N=4,221`) + `6M0J` single-mutant composition proof, 3D distance check, and `expr_avg` partial Spearman analysis.
* [`UCI_Superconductivity_OLS_Scaling_Refutation.ipynb`](experiments/UCI_Superconductivity_OLS_Scaling_Refutation.ipynb): Debye-proxy OLS falsification across `21,263` materials.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── pyproject.toml
├── requirements.txt
├── .env.example                       # Zero-secret BYOK & tiered model template
├── demo_verification_cage.py          # Standalone zero-token cage & kernel runner (`svel-verify`)
├── svel/                              # Interactive developer/scientist CLI package (`svel`)
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                         # Interactive REPL, slash commands, one-shot & zero-token CLI
│   └── onboarding.py                  # Masked BYOK wizard, Smart Tiered Model routing, .env persistence
├── benchmarks/
│   ├── run_verified_audits.py         # Reproducible 4-dataset audit pipeline
│   └── verified_audit_results.json    # Canonical audit output metrics
├── tests/
│   ├── test_imports_and_security.py   # Full backend/ import + AST/sandbox security tests
│   ├── test_physics_and_validation.py # Benettin, Thermo, Grounding, Reality, Morgue tests
│   └── test_verified_audits_and_cage.py
├── backend/                           # Full SVEL verification & discovery architecture
│   ├── cli.py, config.py, config_beast.py, central_router_beast.py
│   ├── llm_manager.py, startup_checks.py, Dockerfile
│   ├── agents/                        # Research, Experiment, Fact-Checker, Red-Team, QA, ProtocolValidator, Writer agents
│   ├── core/                          # world_model, discovery_rigor, meta_reasoning, task_decomposer, safety/, validation/, schemas/, hypothesis/, state/, persistence/
│   ├── discovery/                     # discovery_orchestrator, reality_constraints, assumption_graph, failure_patterns
│   ├── epistemic/                     # epistemic_regulator, the_morgue, dossier_composer
│   ├── execution/                     # execution_statistics, sandbox, kernel, base
│   ├── experiments/                   # designer, implementer, kernels/ (physics_kernels, falsification_engine), templates/
│   ├── graphs/                        # gnn_oracle, causal_bfs, world_model
│   ├── logging/ & observability/      # atomic_logger, metrics
│   ├── memory/                        # knowledge_graph, provenance_db, vectorstore, synthesizer
│   ├── models/                        # execution & task schemas
│   ├── orchestration/                 # deep_research_orchestrator, discovery orchestration loops
│   ├── sandbox/                       # ast_inspector, execution_cage
│   ├── skills/                        # Scientific domain skills & verification playbooks
│   ├── tools/                         # arxiv, biorxiv, pubmed, pdb_fetcher, code_executor, scholar_nexus, viz_ai_coder, jupyter_exporter
│   ├── ui/                            # terminal_dashboard
│   └── utils/                         # json_repair & helpers
├── data/                              # 2ajf.pdb, 6lzg.pdb, 6m0j.pdb, skempi_v2.csv, starr_rbd_dms_2020.csv, fusion_mhd_stability.csv, superconduct.zip
├── docs/                              # ARCHITECTURE.md, DISCOVERY_CAMPAIGNS.md, FALSIFICATION_ENGINE.md, GNN_WORLD_MODEL.md
├── experiments/                       # 3 fully executed Jupyter notebooks + index
└── reports/dossiers/                  # Verified empirical audit dossiers (.md and .json)
```

---

## Author

**Samar**  
Independent AI Systems Builder • India  
GitHub: [@Samar0-star](https://github.com/Samar0-star) • Email: `aimlsamarr@gmail.com`
