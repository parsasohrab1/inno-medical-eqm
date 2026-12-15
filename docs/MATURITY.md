# Maturity evidence — MedEQM (`inno-medical-eqm`)

**Claim: maturity level 5** — validated software prototype on **real public** run-to-failure / equipment-failure datasets with a one-command reproducible pipeline, held-out and external evaluation, baselines, figures, and `results/results.json`.

## What maturity level 5 means here

| Item | Evidence |
|---|---|
| Public data | NASA C-MAPSS (Zenodo/NASA PCoE) + UCI AI4I 2020 |
| Reproduce | `bash scripts/run_maturity5.sh` |
| Held-out | FD001 unit-wise train/cal/test split |
| External | FD003 transfer (FD001-trained model) + AI4I tabular failure |
| Baselines | Constant-rate Brier; max sensor z-score threshold |
| Uncertainty / alerts | Split conformal false-alarm–controlled risk threshold |
| Outputs | `results/results.json`, `results/figures/fig1…fig5.png` |

## Honest limits (do not over-claim)

- **Domain transfer:** C-MAPSS is **turbofan simulation**, AI4I is **manufacturing** machines. Neither is hospital MRI/ventilator/CMMS telemetry.
- Results support **MedEQM software methods** (risk scores, conformal alerts, RUL regression, maintenance planning hooks) — **not** clinical validation, **not** plant/hospital deployment, **not** closed-loop control.
- Sibling papers already use NASA IMS bearings / water-pump streams; this study uses **C-MAPSS + AI4I** to avoid dataset collision.

## Lab path (synthetic)

`python -m inno_medical_eqm validate` still runs the synthetic logistic lab criteria (maturity level 4 lab path). Maturity level 5 is the public-data path above.
