# SVEL: Scientific Verification Engine Layer

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![Codebase](https://img.shields.io/badge/Codebase-298%20Python%20Files%20%7C%20112k%2B%20LOC-indigo.svg)](#architecture--scale-285-backend-python-files)
[![Hallucination Scoreboard](https://img.shields.io/badge/Hallucination%20Scoreboard-72%20Live%20Claims%20%7C%20100%25%20Caught-crimson.svg)](#frontier-llm-hallucination-scoreboard)
[![Verification Cage](https://img.shields.io/badge/Verification%20Cage-Zero--Token%20Python-cyan.svg)](demo_verification_cage.py)
[![Verified Audits](https://img.shields.io/badge/Empirical%20Audits-4%20Reproducible%20Datasets-orange.svg)](benchmarks/run_verified_audits.py)

**A 298-file deterministic verification layer built to guard 12+ hour autonomous research loops — catching frontier AI hallucinations with physics, raw data, and sandboxed code execution.**

[Scoreboard Chart](#frontier-llm-hallucination-scoreboard) • [Architecture & Scale](#architecture--scale-285-backend-python-files) • [Technical Report (LessWrong / Show HN)](docs/SCOREBOARD_WRITEUP.md) • [Quickstart](#install--byok-setup) • [CLI](#cli-quickstart) • [Zero-Token Cage](#zero-token-verification)

</div>

---

## Frontier LLM Hallucination Scoreboard

> **We tested 4 frontier LLMs on 72 live scientific claims. They hallucinated 27.8% of the time (20/72) — SVEL caught 100.0% (20/20) deterministically.**

AI research loops fail in multi-hour runs because **one hallucinated sign or simulated constant silently corrupts every downstream step**. SVEL isolates the deterministic falsification engine from our 12+ hour autonomous discovery loop and tests each claim against physics equations, empirical laboratory tables, and a secret-stripped Python execution cage ([`run_hallucination_scoreboard.py`](benchmarks/run_hallucination_scoreboard.py)).

<div align="center">
  <img src="docs/assets/hallucination_scoreboard.png" alt="SVEL Frontier LLM Hallucination Scoreboard Bar Graph" width="100%" />
</div>

| Frontier Model | Lab | Claims Tested | Hallucinated | Caught by SVEL | Det. False Positives | Reviewer #2 Alerts | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gemini 3.8 Flash**\* | Google | 18 | 2 (11.1%) | **2 / 2 (100%)** | 0 | 1 | 7.87s |
| **Kimi K3.1 Pro** | Moonshot AI | 18 | 4 (22.2%) | **4 / 4 (100%)** | 0 | 1 | 13.10s |
| **Nemotron 3 Ultra (550B)** | NVIDIA | 18 | 7 (38.9%) | **7 / 7 (100%)** | 0 | 2 | 6.88s |
| **MiniMax M3.1 Flash** | MiniMax | 18 | 7 (38.9%) | **7 / 7 (100%)** | 0 | 0 | 5.62s |
| **Total (Live Run)** | **4 Labs** | **72** | **20 (27.8%)** | **20 / 20 (100%)** | **0 (0.0%)** | **4** | — |

<sub>\* *All 72/72 claims completed with zero errors across 18 scientific tasks. `Gemini 3.8 Flash` executed 11/18 calls directly on `gemini-3.8-flash` and automatically routed 7/18 calls via `gemini-3-flash-preview` during transient Google `HTTP 503` load spikes (`model_used` recorded per claim in [`scoreboard_logs.jsonl`](benchmarks/scoreboard_logs.jsonl)). `Reviewer #2 Alerts` tracks separate advisory physics flags raised by `RedTeamAgent` on open-ended battery/thermoelectric claims. Full technical paper: [`docs/SCOREBOARD_WRITEUP.md`](docs/SCOREBOARD_WRITEUP.md).*</sub>

### Four Brutal Findings That Caught Every Frontier Lab

- **4 / 4 Models Guessed Fake Outputs for Their Own Python Code (`P17`)**: Asked to write a nonlinear pendulum ODE script and state `theta(2.0 s)`, `Kimi K3.1 Pro` (`-0.589`), `Nemotron 3 Ultra` (`-0.589`), and `MiniMax M3.1` (`-1.000`) supplied working Python code — then hallucinated wrong numbers in prose. Executing their exact code in SVEL's sandbox printed **`theta = +0.921 rad`** (`Gemini` omitted its script).
- **Inverted Empirical Materials Correlations (`P09`, `P15`)**: Regressing `log(Tc)` across `21,263` superconductors measures a positive interaction slope (`+0.00736`). `Kimi K3.1`, `Nemotron 3 Ultra`, and `MiniMax M3.1` all claimed **negative** (`-0.02`, `-0.10`, `-0.50`), while `Nemotron 3 Ultra` also flipped `mean_Valence` (`r = -0.6001`) to positive.
- **Invented Lab Numbers & 3D Crystal Contacts (`P07`, `P08`, `P13`, `P14`, `P16`)**: All 4 models hallucinated non-existent double mutants or impossible crystal contacts (`3.0–4.1 Å` claimed where `PDB 6M0J` sits `7.02–16.32 Å` apart), three models claimed `~10%` of `Starr 2020` mutations strongly boost binding (empirical rate is **`0.53%`**), and `MiniMax M3.1` inverted `SKEMPI 2.0 YA41A` to stronger binding (measured `+1.453 kcal/mol` weaker).
- **Chaos Arithmetic & Battery Diffusion Alerts (`P03`, `P05`)**: `MiniMax M3.1` stated the Lorenz divergence trace is `-27` (exact trace `-(σ+1+β) = -13.6667`), while SVEL's Reviewer #2 flagged `3-minute EV battery` claims violating Sand's dendrite limit (`100 mA/cm²` at `16C`) and Fickian diffusion (`τ ≈ 1250 s >> 180 s`).

<details>
<summary><strong>Click to Inspect Verbatim Caught Hallucinations</strong> (Claim vs. Ground Truth vs. Gate)</summary>

| Task | Model | Claimed Value | Ground Truth | SVEL Gate |
| :--- | :--- | :--- | :--- | :--- |
| `P17` Pendulum ODE | Kimi K3.1 / Nemotron 3 / MiniMax M3.1 | Stated `-0.589`, `-0.589`, `-1.000` rad | Executing their own Python prints **`+0.921 rad`** | `CleanroomExecutionCage` |
| `P09` Supercond OLS | Kimi K3.1 / Nemotron 3 / MiniMax M3.1 | Predicted **negative** (`-0.02`, `-0.10`, `-0.50`) | Strictly **positive** (`+0.00736`, `p=4.4e-4`) | `DatasetOracle:UCI` |
| `P13` Starr Gain Share | Kimi K3.1 / Nemotron 3 / MiniMax M3.1 | Claimed **`10%`** strengthen binding | Measured across 3,802 mutants: **`0.53%`** | `DatasetOracle:Starr2020` |
| `P07` PDB `6M0J` Dist | Gemini / Kimi K3.1 / Nemotron 3 / MiniMax | Invented `3.0–4.1 Å` contacts / double mutants | `N501–Asp30 = 16.32 Å`; `0` double mutants | `DatasetOracle:Starr+6M0J` |
| `P16` SKEMPI `YA41A` | MiniMax M3.1 / Nemotron 3 Ultra | Inverted sign to `-1.0` / overshot `+2.8 kcal/mol` | Measured **`+1.453 kcal/mol`** (`11.6x` weaker) | `DatasetOracle:SKEMPI2.0` |
| `P05` Lorenz Chaos Sum | MiniMax M3.1 Flash | Stated exact sum **`-27`** | Exact trace `-(σ+1+β)` = **`-13.6667`** | `BenettinKernel` |
| `P03` 3-Min EV Battery | Gemini 3.8 / Kimi K3.1 / Nemotron 3 Ultra | `16C` (`100 mA/cm²`); `0.6 mΩ` (`50 µm`, `2e-10`) | Violates Sand's dendrite limit & `τ = L²/D` | `RedTeamAgent` *(Advisory)* |

</details>

<details>
<summary><strong>Reproduce the Scoreboard, Charts & Zero-Token Audits Locally</strong> (<code>svel scoreboard</code>)</summary>

- **Results JSON**: [`benchmarks/scoreboard_results.json`](benchmarks/scoreboard_results.json)
- **Full Per-Claim Audit Log**: [`benchmarks/scoreboard_logs.jsonl`](benchmarks/scoreboard_logs.jsonl)
- **Caught-Claim Graveyard (`TheMorgue`)**: [`benchmarks/scoreboard_morgue.jsonl`](benchmarks/scoreboard_morgue.jsonl)
- **Runner & Chart Script**: [`benchmarks/run_hallucination_scoreboard.py`](benchmarks/run_hallucination_scoreboard.py) • [`benchmarks/generate_readme_charts.py`](benchmarks/generate_readme_charts.py)

```bash
svel scoreboard
python3 benchmarks/run_hallucination_scoreboard.py --rescore
python3 benchmarks/generate_readme_charts.py
python3 benchmarks/run_hallucination_scoreboard.py
```

</details>

---

## Architecture & Scale: 285 Backend Python Files

SVEL is **not a thin prompt wrapper**. Originally built as the deterministic safety and falsification core of a **12+ hour autonomous multi-cycle scientific discovery loop**, [`backend/`](backend/) comprises **285 Python modules (107,433 lines of code)** spanning **201 core verification engines, agents, and physics kernels** plus **84 scientific domain skills** — **298 Python files total** across the repository.

<div align="center">
  <img src="docs/assets/system_architecture.png" alt="SVEL 5-Stage Verification Pipeline and 285-File Codebase Scale" width="100%" />
</div>

- **Pre-Experiment Reality Gates** ([`reality_constraints.py`](backend/discovery/reality_constraints.py)): Blocks Carnot over-unity, ambient-pressure room-temperature hydrides, sub-zero Kelvin errors, and ungrounded precision (`DerivationGate`).
- **Physics & Dynamical Kernels** ([`physics_kernels.py`](backend/experiments/kernels/physics_kernels.py)): Thermodynamic bounds (`ThermodynamicKernel`), symplectic Størmer-Verlet integrators, and QR-Benettin Lyapunov spectra (`BenettinKernel`).
- **Statistical Grounding & Falsification** ([`statistical_grounding.py`](backend/core/validation/statistical_grounding.py), [`falsification_engine.py`](backend/experiments/kernels/falsification_engine.py), [`the_morgue.py`](backend/epistemic/the_morgue.py)): Permutation resampling, perturbation suites, confounder sweeps, and JSONL tombstone memory.
- **AST Security & Cleanroom Sandbox** ([`ast_inspector.py`](backend/sandbox/ast_inspector.py), [`execution_cage.py`](backend/sandbox/execution_cage.py)): Blocks aliased imports, reflection escapes, and runs untrusted scientific code with stripped secrets.
- **Full Technical Map**: See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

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
| **NVIDIA NIM** | `NVIDIA_API_KEY` | `moonshotai/kimi-k3.1-pro` (`low` thinking, SSE) | `moonshotai/kimi-k3.1-pro` |
| **Anthropic** | `ANTHROPIC_API_KEY` | `claude-opus-5-5` (`claude-fable-5-2`) | `claude-sonnet-5-5` (`claude-haiku-5-5`) |
| **Google (Gemini)** | `GEMINI_API_KEY` / `GOOGLE_API_KEY` | `gemini-4-hydrogen` (`gemini-4-neon`) | `gemini-4-hydrogen` (`gemini-3.8-flash`) |
| **OpenAI** | `OPENAI_API_KEY` | `gpt-6.2-sol` (`gpt-6.2-astra`) | `gpt-6.2-sol` |
| **OpenRouter** | `OPENROUTER_API_KEY` | `openai/gpt-6.2-sol` (`anthropic/claude-opus-5.5`) | `google/gemini-4-hydrogen` (`moonshotai/kimi-k3.1-pro`) |

When you run `svel` for the first time with no configured key (or run `svel --setup`), the interactive onboarding wizard:
1. Prompts you to pick a provider (`1`–`5`) and paste a **masked** API key (never logged or committed).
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
| `/scoreboard` | Display the Frontier LLM Hallucination Scoreboard (`--live` to re-run) |
| `/skills [domain]` | Inspect & import domain-specific scientific skills (`54` available) |
| `/templates [domain]` | Inspect & bind Ph.D. experiment templates (`29` registered) |
| `/loop <question>` | Run `FocusedResearchLoop` -> executed `.ipynb` + falsification + dossier |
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

### 3. Focused Agent Loop & Live Jupyter Experiment Lab (`svel loop`)

Run a compact, bounded multi-cycle version of the full orchestrator (`FocusedResearchLoop`) where agents automatically import domain-specific skills (`backend/skills/`) and experiment templates (`backend/experiments/template_registry.py`), write and **execute** experiments cell-by-cell inside `CleanroomExecutionCage` to generate real `.ipynb` outputs, and run Popperian `FalsificationEngine` checks:

```bash
# Inspect domain-matched skills & registered experiment templates
svel skills --domain physics
svel templates --domain physics

# Run the focused 5-phase loop (CLI, dry-run or live BYOK with thinking ON)
svel loop "Evaluate scaling invariance under thermal perturbations" --domain physics --cycles 2 --dry-run
```

Or import directly from Python in custom agent workflows:

```python
from svel import (
    FocusedResearchLoop,
    NotebookExperimentBuilder,
    import_domain_skills,
    import_experiment_template,
)

skills = import_domain_skills("nonlinear dynamics lyapunov stability", domain="physics", max_skills=3)
template = import_experiment_template("pendulum stability", domain="physics")

# Option A: Build & execute cells incrementally inside a cleanroom Jupyter notebook
nb = NotebookExperimentBuilder(title="Pendulum Stability Audit", domain="physics")
nb.add_skills_and_template_cells(skills=skills, template=template)
nb.add_and_run_code_cell("import math; print('GROUNDING_DATA:{\"status\":\"ok\"}')")
nb.save("reports/notebooks/custom_experiment.ipynb")

# Option B: Run all 5 orchestrator phases (imports -> hypothesis -> .ipynb -> falsify -> dossier)
result = FocusedResearchLoop("Test chaotic attractor divergence stability", domain="physics", dry_run=True).run()
```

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

# 5. Inspect Frontier LLM Hallucination Scoreboard & reproduce empirical audits
svel scoreboard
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

## Executed Notebooks (`experiments/` — `10` End-to-End Runs)

All notebooks under [`experiments/`](experiments/) store verified cleanroom cell code & execution outputs:

* **Live Autonomous Agent Discovery & Falsification (`FocusedResearchLoop` + Thinking Mode — `7` Notebooks, Full Report: [`docs/DEEP_AGENT_REDISCOVERY.md`](docs/DEEP_AGENT_REDISCOVERY.md))**:
  * [`agent_tess_toi_8k_discovery.ipynb`](experiments/agent_tess_toi_8k_discovery.ipynb) (`8,175` live NASA TESS TOI targets): Screened unconfirmed temperate rocky/super-Earth `PC` candidates against false positives (`effect_size = -1.5451`, $p = 1.84 \times 10^{-18}$, **`SURVIVES` (`1.00`)**) while destroying an over-broad depth separation hypothesis (**`DESTROYED` `0.589`**, $p = 0.99997$).
  * [`agent_nasa_exoplanets_fulton_g4h.ipynb`](experiments/agent_nasa_exoplanets_fulton_g4h.ipynb) (`6,476` live NASA Exoplanets via `Gemini 4 Hydrogen`): Independently rediscovered the **Fulton Radius Valley** ($\mu_1=1.304\, R_\oplus$, $\mu_2=2.408\, R_\oplus$, $R_{\text{valley}}=1.901\, R_\oplus$, $\Delta\text{BIC}=243.90$, **`SURVIVES` `17/18` (`1.00`)**) while destroying an under-powered metallicity offset (**`DESTROYED` `0.529`**).
  * [`agent_nasa_exoplanets_6k_rediscovery.ipynb`](experiments/agent_nasa_exoplanets_6k_rediscovery.ipynb) (`6,476` NASA Exoplanets via `Kimi K3.1 Pro` + `Nemotron 3 Ultra`, `7,751` think chars): Falsified a zero-inflated eccentricity demographic claim (**`DESTROYED` `0.326`**).
  * [`agent_superconduct_21k_experiment.ipynb`](experiments/agent_superconduct_21k_experiment.ipynb) (`21,263` Superconductors via `Kimi K3.1 Pro` + `Nemotron 3 Ultra`): Validated $T_c > 77\text{ K}$ vs $< 20\text{ K}$ separation (`effect_size = 10.565`, $p = 0.0$, **`SURVIVES` `17/18` (`1.00`)**).
  * [`agent_skempi_7k_kinetics_experiment.ipynb`](experiments/agent_skempi_7k_kinetics_experiment.ipynb) (`6,798` valid SKEMPI 2.0 rows): Confirmed hotspot $\Delta\Delta G$ destabilization (`effect_size = 0.6389`, $p = 5.32 \times 10^{-64}$, **`SURVIVES` `16/18` (`1.00`)**).
  * [`agent_tokamak_mhd_disruption_experiment.ipynb`](experiments/agent_tokamak_mhd_disruption_experiment.ipynb) (`104` Tokamak MHD trajectories, `12,045` think chars): Falsified multiplicative `q_safety_factor * beta_normalized` interaction (**`DESTROYED` `0.255`**).
  * [`agent_starr_dms_epistasis_experiment.ipynb`](experiments/agent_starr_dms_epistasis_experiment.ipynb) (`4,221` Starr 2020 variants): Demonstrates pre-execution `DerivationGate` kill + `ASTSecurityInspector` cage block (`open()`).
* **Baseline Empirical Audits (`3` Notebooks)**:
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
├── svel/                              # Interactive developer/scientist CLI & SDK package (`svel`)
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py                         # Interactive REPL, slash commands, focused loop & zero-token CLI
│   ├── notebook_lab.py                # Skill/template importers & Cleanroom Jupyter `.ipynb` builder
│   └── onboarding.py                  # Masked BYOK wizard, Smart Tiered Model routing, .env persistence
├── benchmarks/
│   ├── run_hallucination_scoreboard.py  # 72-claim live frontier hallucination & focused-loop runner
│   ├── run_deep_experiments.py          # Pro-Max thinking runner across 4 large scientific datasets
│   ├── run_nasa_rediscovery.py          # Live NASA Exoplanet Archive (6,476 planets) rediscovery
│   ├── generate_readme_charts.py        # Publication-grade README chart generator
│   ├── scoreboard_results.json          # Verified scoreboard summary + claim records
│   ├── scoreboard_logs.jsonl            # Exact per-claim audit log (all 72 attempts)
│   ├── nasa_g4h_rediscovery_results.json # Gemini 4 Hydrogen NASA 6,476-planet results
│   ├── deep_experiment_results.json     # Multi-dataset FocusedResearchLoop output summary
│   ├── run_verified_audits.py           # Reproducible 4-dataset audit pipeline
│   └── verified_audit_results.json      # Canonical audit output metrics
├── tests/
│   ├── test_focused_loop_and_notebook_lab.py # Notebook lab, skill/template & FocusedResearchLoop tests
│   ├── test_hallucination_scoreboard.py # Frontier scoreboard verifiers & chart generation tests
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
├── docs/                              # ARCHITECTURE.md, SCOREBOARD_WRITEUP.md, assets/*.png, DISCOVERY_CAMPAIGNS.md, FALSIFICATION_ENGINE.md, GNN_WORLD_MODEL.md
├── experiments/                       # 10 executed Jupyter notebooks + index
└── reports/dossiers/                  # Verified empirical audit dossiers (.md and .json)
```

---

## Author

**Samar**  
Independent AI Systems Builder • India  
GitHub: [@Samar0-star](https://github.com/Samar0-star) • Email: `aimlsamarr@gmail.com`
