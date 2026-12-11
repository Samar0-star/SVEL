# Verified Epistemic Audit Dossier: SVEL Reproducible Empirical Audits (4 Datasets)

- **Session ID**: `verified_empirical_audits`
- **Generated (UTC)**: `2026-12-10 19:37:44 UTC`
- **Canonical SHA-256**: `5b74de03cf9e54b2e2e388d4b188f8f853178f529827afee65286530a2978db9`

## Empirical Outcomes

### `AUDIT-STARR-EPISTASIS-01` — `FALSIFIED`
Refuted double-mutant Q498H+N501F epistasis claim and shared <4.5 A Asp30/Asp38 pocket premise: Starr 2020 contains 0 double mutants (201 WT, 201 stop, 3,819 missense; 3,797 non-null), and in 6M0J N501-Asp38 is 7.018 A while Asp30 is >16.3 A from both.

- `total_rows`: `4221`
- `wildtype_rows`: `201`
- `stop_codon_rows`: `201`
- `missense_rows`: `3819`
- `non_null_missense_rows`: `3797`
- `double_mutant_rows`: `0`
- `shared_4_5A_Asp30_Asp38_contact`: `False`
- `Q498_Lys353_min_A`: `4.095`
- `Q498_Asp38_min_A`: `4.374`
- `Q498_Asp30_min_A`: `16.453`
- `N501_Lys353_min_A`: `3.612`
- `N501_Asp38_min_A`: `7.018`
- `N501_Asp30_min_A`: `16.323`
- `Q498_N501_CB_A`: `5.322`
- `top_5_single_mutants`: `[{'mutation': 'Q498H', 'site_SARS2': 498, 'bind_avg': 0.3, 'expr_avg': 0.16}, {'mutation': 'N501F', 'site_SARS2': 501, 'bind_avg': 0.29, 'expr_avg': -0.1}, {'mutation': 'Y453F', 'site_SARS2': 453, 'bind_avg': 0.25, 'expr_avg': -0.08}, {'mutation': 'N501Y', 'site_SARS2': 501, 'bind_avg': 0.24, 'expr_avg': -0.14}, {'mutation': 'T385R', 'site_SARS2': 385, 'bind_avg': 0.19, 'expr_avg': -0.02}]`

### `AUDIT-STARR-EXPRESSION-CONFOUND-02` — `SURVIVES`
All 20 heavy-atom <=4.5 A RBD contacts in 6M0J show stronger expression tolerance (-0.271 vs -1.165) while binding correlates with expression (r=+0.6431); controlling expression amplifies true contact-position mutational loss from r=-0.0768 to partial Spearman rho=-0.5464 (survives G502 removal: rho=-0.5241).

- `n_non_null_missense`: `3797`
- `n_contact_residues_4_5A`: `20`
- `contact_residues_6m0j`: `[417, 446, 449, 453, 455, 456, 473, 475, 476, 484, 486, 487, 489, 493, 496, 498, 500, 501, 502, 505]`
- `mean_expr_contact`: `-0.271`
- `mean_expr_noncontact`: `-1.1653`
- `expr_diff_p`: `2.942e-120`
- `bind_expr_pearson_r`: `0.6431`
- `unadjusted_contact_bind_r`: `-0.0768`
- `unadjusted_contact_bind_p`: `2.155e-06`
- `partial_spearman_rho_ctrl_expr`: `-0.5464`
- `partial_spearman_p`: `1.441e-294`
- `leave_G502_out_partial_rho`: `-0.5241`
- `leave_G502_out_partial_p`: `1.032e-265`
- `statistical_grounding_passed`: `True`

### `AUDIT-SKEMPI-2AJF-KINETICS-03` — `SIGN_INVERSION_EXPOSED`
SKEMPI 2.0 (7,085 rows) has 0 entries for 6M0J/6LZG and 11 entries for 2AJF_A_E (7 quantitative + 4 'n.b.'); real NE479K ddG is +2.013 kcal/mol (30x loss, refuting prior sign-inverted -1.30 claim). Across N=1844 valid kinetic rows, Kd vs koff/kon agrees to median |log10 err| = 0.00349.

- `total_skempi_rows`: `7085`
- `rows_for_6M0J`: `0`
- `rows_for_6LZG`: `0`
- `rows_for_2AJF`: `11`
- `quant_2AJF`: `7`
- `nb_knockouts_2AJF`: `4`
- `NE479K_ddG_kcal_mol`: `2.0127`
- `TE487S_ddG_kcal_mol`: `1.824`
- `peripheral_ctrl_mean_ddG`: `-0.0448`
- `interface_quant_mean_ddG`: `1.4545`
- `welch_t`: `6.0343`
- `welch_p`: `0.0032983`
- `mann_whitney_two_sided_p`: `0.0952`
- `kinetic_consistency_rows`: `1844`
- `kinetic_median_abs_log10_err`: `0.00349`

### `AUDIT-UCI-SUPERCONDUCT-OLS-04` — `FALSIFIED`
OLS log(Tc) ~ log(omega_D) + sigma_M*log(omega_D) + controls on N=21263 UCI superconductors (R^2=0.5141) refutes the predicted negative disorder-attenuation scaling (beta_3 < 0, sigma_M* ~ +2 amu): measured interaction is strictly positive beta_3 = +0.007360 (95% CI [0.0033, 0.0115]), yielding unphysical crossover sigma_M* = -73.42 amu.

- `n_materials`: `21263`
- `r_squared`: `0.5141`
- `beta_0_intercept`: `3.5965`
- `beta_2_log_omega`: `0.5404`
- `beta_3_interaction`: `0.00736`
- `beta_3_se`: `0.002094`
- `beta_3_t`: `3.5153`
- `beta_3_p`: `0.0004402`
- `beta_3_95ci`: `[0.003256, 0.011463]`
- `implied_crossover_sigma_m_star_amu`: `-73.42`
