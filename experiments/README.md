# SVEL Executed Empirical Notebooks

All notebooks in this directory are fully executed against local empirical datasets in [`../data/`](../data/) using `nbconvert --execute`, with zero placeholders and verified outputs stored directly in each `.ipynb`. *(Legacy unexecuted/duplicate drafts from earlier iterations were intentionally purged so only verified, executed notebooks remain.)*

| Notebook | Datasets Used | Empirical Focus & Outcome |
| :--- | :--- | :--- |
| [Investigate_thermodynamic_and_electrostatic_determ_master.ipynb](Investigate_thermodynamic_and_electrostatic_determ_master.ipynb) | `skempi_v2.csv`, `2ajf.pdb`, `6lzg.pdb` | Computes native heavy-atom distances and Debye-Hückel screening for `2AJF` and `6LZG` homologs, exposes `NE479K` (`+2.013 kcal/mol` loss), contrasts peripheral vs interface perturbations (`N=(2,5)`, Welch `p = 3.298e-3`, Mann-Whitney `p = 0.0952` `2/21` floor, permutation `p = 0.0370`), and reconciles `TE487S` replicates. |
| [Starr_2020_DMS_Epistasis_and_Confound_Audit.ipynb](Starr_2020_DMS_Epistasis_and_Confound_Audit.ipynb) | `starr_rbd_dms_2020.csv`, `6m0j.pdb` | Verifies `0` double mutants in Starr 2020 (`4,221` rows), refutes `<4.5 Å` `Asp30`/`Asp38` pocket claims (`N501–Asp38 = 7.018 Å`), lists top measured single mutants (`Q498H`, `N501F`, ...), and proves `expr_avg` confounding controls across all 20 `6M0J` contact residues (`partial Spearman rho = -0.5464`). |
| [UCI_Superconductivity_OLS_Scaling_Refutation.ipynb](UCI_Superconductivity_OLS_Scaling_Refutation.ipynb) | `superconduct.zip` | Fits Debye-proxy OLS regression (`N=21,263`, `R²=0.5141`) refuting negative disorder attenuation (`beta_3 = +0.007360`, `95% CI [0.0033, 0.0115]`, `sigma_M* = -73.42 amu`). |

## Re-executing All Notebooks

```bash
python3 -m nbconvert --to notebook --execute --inplace experiments/*.ipynb
```
