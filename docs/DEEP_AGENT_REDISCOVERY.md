# Autonomous Multi-Dataset Discovery & Popperian Falsification (`FocusedResearchLoop`)

> **Summary:** Using SVEL's `FocusedResearchLoop` (`import_domain_skills` + `import_experiment_template` + `CleanroomExecutionCage` + `FalsificationEngine` + `TheMorgue`), frontier models in thinking mode (`Gemini 4 Hydrogen`, `Moonshot Kimi K3.1 Pro`, `NVIDIA Nemotron 3 Ultra 550B`, and `Google Gemini 3 Flash Preview`) authored, executed, and stress-tested live Jupyter notebooks (`.ipynb`) across **5 scientific datasets** — including a **freshly downloaded NASA Exoplanet Archive dataset (`6,476` confirmed exoplanets)**.

---

## 1. Live Internet Dataset Rediscovery: NASA Exoplanet Archive (`6,476` Planets)

Dataset downloaded directly from NASA's public TAP API ([`data/nasa_exoplanets_live.csv`](../data/nasa_exoplanets_live.csv)):
`https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query=select+pl_name,discoverymethod,disc_year,pl_orbper,pl_orbsmax,pl_rade,pl_bmasse,pl_orbeccen,pl_eqt,pl_insol,st_teff,st_rad,st_mass,st_met,st_logg,sy_dist+from+pscomppars&format=csv`

### Campaign A — `Google Gemini 4 Hydrogen` (`gemini-4-hydrogen`, `4096-thinking`)
Executed notebook: [`experiments/agent_nasa_exoplanets_fulton_g4h.ipynb`](../experiments/agent_nasa_exoplanets_fulton_g4h.ipynb)  
Metrics & logs: [`benchmarks/nasa_g4h_rediscovery_results.json`](../benchmarks/nasa_g4h_rediscovery_results.json)

1. **`H-01` (Fulton Photoevaporation Radius Valley — `SURVIVES`, `robustness = 1.00`)**:
   - **Experiment**: Restricted to `3,465` short-period transiting exoplanets (`pl_orbper < 100 d`, `pl_rade <= 4.0 R_earth`) and fitted 1-component vs 2-component Gaussian Mixture Models plus unimodality dip statistics inside `CleanroomExecutionCage`.
   - **Measured Result**: Rediscovered two well-separated planet radius populations at **$\mu_1 = 1.304\, R_\oplus$** (rocky Super-Earths) and **$\mu_2 = 2.408\, R_\oplus$** (gaseous Sub-Neptunes) separated by the **Fulton radius valley at $R_{\text{valley}} = 1.901\, R_\oplus$** ($\Delta\text{BIC} = 243.90$, dip $p < 10^{-4}$).
   - **Popperian Audit**: **`SURVIVES` — `17 / 18` adversarial attacks (`confidence = 1.00`, `robustness = 1.00`)**.
2. **`H-02` (Jovian Host-Star Metallicity Offset — `DESTROYED`, `robustness = 0.529`)**:
   - **Experiment**: Compared `st_met` (`[Fe/H]`, dex) across `5,396` planets (`pl_bmasse > 100 M_earth` vs `< 30 M_earth`) controlling for `st_mass` and `discoverymethod`.
   - **Measured Reality**: Despite a deceptively small large-$N$ $p$-value ($p = 2.65 \times 10^{-37}$), the raw effect offset was small (`effect_size = 0.0854` dex) and **`FalsificationEngine` destroyed it (`11%` attack survival, `95%` bootstrap CI includes zero)**, burying `H-02` in `TheMorgue`.

### Campaign B — `Moonshot Kimi K3.1 Pro` + `Nemotron 3 Ultra (550B)` (`7,751` Thinking Chars)
Executed notebook: [`experiments/agent_nasa_exoplanets_6k_rediscovery.ipynb`](../experiments/agent_nasa_exoplanets_6k_rediscovery.ipynb)  
- Tested orbital eccentricity demographic patterns (`pl_orbeccen`) across the live NASA catalog inside `CleanroomExecutionCage`. **`FalsificationEngine` caught & destroyed the zero-inflated eccentricity split (`robustness = 0.326`, `6%` attack survival, `4%` specification curve significance)**.

---

## 2. Large-Dataset Benchmarks (`21,263` / `7,085` / `4,221` / `104` Rows)

Consolidated JSON report: [`benchmarks/deep_experiment_results.json`](../benchmarks/deep_experiment_results.json)

| Dataset | Rows | Lead Thinking Agent | Template + Skills Bound | Executed `.ipynb` | `FalsificationEngine` / Gate Outcome |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **NASA Exoplanets (Live TAP)** | `6,476` | `Gemini 4 Hydrogen` | `astrophysics_spectral` + `statistical-analysis`, `exploratory-data-analysis`, `scientific-critical-thinking` | [`agent_nasa_exoplanets_fulton_g4h.ipynb`](../experiments/agent_nasa_exoplanets_fulton_g4h.ipynb) | `H-01` Fulton Gap ($\Delta\text{BIC}=243.90$): **`SURVIVES` (`17/18`, `1.00`)** \| `H-02` Metallicity: **`DESTROYED` (`0.529`)** |
| **NASA Exoplanets (Blind Pass)** | `6,476` | `Kimi K3.1 Pro` + `Nemotron 3 Ultra` (`7,751` think chars) | `astrophysics_spectral` + `statistical-analysis`, `exploratory-data-analysis`, `scientific-critical-thinking` | [`agent_nasa_exoplanets_6k_rediscovery.ipynb`](../experiments/agent_nasa_exoplanets_6k_rediscovery.ipynb) | `H-01` Zero-inflated eccentricity split: **`DESTROYED` (`0.326`, `6%` survival)** |
| **UCI Superconductivity** | `21,263` | `Kimi K3.1 Pro` + `Nemotron 3 Ultra` (`3,410` think chars) | `superconductivity_apex` + `statistical-analysis`, `scientific-critical-thinking`, `hypothesis-generation` | [`agent_superconduct_21k_experiment.ipynb`](../experiments/agent_superconduct_21k_experiment.ipynb) | `H-01` ($T_c > 77\text{ K}$ vs $< 20\text{ K}$ scaling, `effect_size = 10.565`, $p = 0.0$): **`SURVIVES` (`17/18`, `1.00`)** |
| **SKEMPI 2.0 Protein Binding** | `7,085` (`6,798` valid) | `Gemini` (`Thinking`) | `biophysical_mutational_binding` + `statistical-analysis`, `exploratory-data-analysis`, `hypothesis-generation` | [`agent_skempi_7k_kinetics_experiment.ipynb`](../experiments/agent_skempi_7k_kinetics_experiment.ipynb) | `H-01` Hotspot $\Delta\Delta G$ destabilization (`effect_size = 0.6389`, $p = 5.32 \times 10^{-64}$): **`SURVIVES` (`16/18`, `1.00`)** |
| **Tokamak Fusion MHD** | `104` | `Kimi K3.1 Pro` + `Nemotron 3 Ultra` (`12,045` think chars) | `plasma_fusion_simulation` + `tokamak-pedestal-physics`, `mhd-modeling`, `statistical-analysis` | [`agent_tokamak_mhd_disruption_experiment.ipynb`](../experiments/agent_tokamak_mhd_disruption_experiment.ipynb) | `H-01` Insufficient bin count; `H-02` `q * beta` interaction (`p = 0.743`): **`DESTROYED` (`0.255`, `6%` survival)** |
| **Starr 2020 RBD DMS + PDB `6M0J`** | `4,221` | `Kimi K3.1 Pro` (`2,989` think chars) | `regression_analysis` + `statistical-analysis`, `scientific-critical-thinking`, `hypothesis-generation` | [`agent_starr_dms_epistasis_experiment.ipynb`](../experiments/agent_starr_dms_epistasis_experiment.ipynb) | `H-01` killed pre-run at `DerivationGate`; `H-02` **blocked at `ASTSecurityInspector`** for bare `open()` |

---

## 3. Reproduce Everything Locally

```bash
python3 benchmarks/run_nasa_rediscovery.py --gemini4
python3 benchmarks/run_deep_experiments.py
python3 -m pytest -v
```
