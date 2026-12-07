# Reproducible Empirical Discovery & Falsification Audits

SVEL separates hypothesis proposal from deterministic empirical verification. All benchmark audits in [`benchmarks/run_verified_audits.py`](../benchmarks/run_verified_audits.py) run purely locally against the datasets bundled in [`data/`](../data/).

---

## Verification Workflow

```text
1. Dataset & Coordinate Ingestion
   └── Load empirical CSV / ZIP / RCSB PDB coordinate files from data/

2. Reality & Physical Invariant Screening
   └── Check thermodynamic bounds, numerical derivation grounding, and structural distances

3. Statistical Resampling & Confounder Control
   └── Evaluate unadjusted vs covariate-adjusted Spearman / OLS / Welch t / permutation tests

4. Adversarial Falsification & Morgue Archival
   └── Record refuted or sign-inverted claims in TheMorgue with supporting evidence
```

---

## Verified Empirical Audits

Running `python3 benchmarks/run_verified_audits.py` reproduces all four audits from raw data and exports canonical results to [`benchmarks/verified_audit_results.json`](../benchmarks/verified_audit_results.json) and [`reports/dossiers/verified_empirical_audits.md`](../reports/dossiers/verified_empirical_audits.md):

| Audit ID | Dataset | Key Measured Finding | Verdict |
| :--- | :--- | :--- | :---: |
| `AUDIT-STARR-EPISTASIS-01` | `starr_rbd_dms_2020.csv` + `6m0j.pdb` | Dataset has `4,221` rows (`201` WT, `201` stop, `3,819` missense; `3,797` non-null) and **`0` double mutants**; in `6M0J`, `N501–Asp38 = 7.018 Å` and `Asp30` is `>16.3 Å` from both `Q498` and `N501`, refuting `<4.5 Å` shared-pocket epistasis claims. Top measured single mutants: `Q498H (+0.30/+0.16)`, `N501F (+0.29/-0.10)`. | `FALSIFIED` |
| `AUDIT-STARR-EXPRESSION-CONFOUND-02` | `starr_rbd_dms_2020.csv` + `6m0j.pdb` | Across all **20** heavy-atom `<=4.5 Å` RBD–ACE2 contacts in `6M0J`, controlling `expr_avg` strengthens mutational loss correlation from unadjusted `r = -0.0768` to partial Spearman `rho = -0.5464` (`p = 1.441e-294`; survives `G502` removal at `rho = -0.5241`). | `SURVIVES` |
| `AUDIT-SKEMPI-2AJF-KINETICS-03` | `skempi_v2.csv` + `2ajf.pdb` | SKEMPI 2.0 (`7,085` rows) has `0` entries for `6M0J`/`6LZG` and `11` rows for `2AJF_A_E` (`7` quant + `4` `n.b.`). Measured `NE479K` is `+2.0127 kcal/mol` (`30×` binding loss, exposing prior sign-inverted `-1.30 kcal/mol` claims). Across `1,844` kinetic rows, `Kd` vs `koff/kon` matches with median `\|log10 err\| = 0.00349`. | `SIGN_INVERSION_EXPOSED` |
| `AUDIT-UCI-SUPERCONDUCT-OLS-04` | `superconduct.zip` (`21,263` materials) | OLS `log(Tc) ~ log(omega_D) + sigma_M*log(omega_D) + controls` (`R² = 0.5141`) finds strictly positive interaction `beta_3 = +0.007360` (`95% CI [0.0033, 0.0115]`, `sigma_M* = -73.42 amu`), refuting predicted negative attenuation (`beta_3 < 0`, `sigma_M* ~ +2 amu`). | `FALSIFIED` |
