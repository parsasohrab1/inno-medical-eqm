# MedEQM (`inno-medical-eqm`)

**Medical Equipment Predictive Maintenance** — conformal near-failure alerts and RUL-style scoring for equipment telemetry fleets.

**Maturity level 5** (software methods): validated on **public run-to-failure benchmarks** (NASA C-MAPSS) with external transfer (FD003) and a secondary equipment-failure check (UCI AI4I 2020).  
**Not** clinical validation. **Not** hospital deployment. **Not** closed-loop control.  
C-MAPSS/AI4I are **domain-transfer proxies** (turbofan simulation / manufacturing), not medical-device sensors — see [docs/MATURITY.md](docs/MATURITY.md).

## Maturity level 5 evidence

| Item | Detail |
|---|---|
| Primary data | NASA C-MAPSS turbofan run-to-failure (`FD001` held-out units; official truncated test) |
| External | `FD003` transfer of FD001-trained model; UCI AI4I 2020 machine-failure labels |
| Licence / source | C-MAPSS via Zenodo 15346912 (CC BY 4.0; NASA PCoE); AI4I UCI CC BY 4.0 — URLs & checksums in `data/public/DATA_PROVENANCE.json` |
| One command | `bash scripts/run_maturity5.sh` |
| Results | `results/results.json` + `results/figures/` from the real run |
| Limits | No plant/clinical deployment claims; honest domain transfer |

### Reproduce

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_maturity5.sh
# or step-wise:
python3 scripts/download_public_data.py
PYTHONPATH=src python3 -m inno_medical_eqm maturity5
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Method (short)

1. Windowed sensor features (mean/std/slope) on C-MAPSS trajectories.
2. Logistic near-failure risk with horizon `H=30` cycles (`RUL ≤ H`).
3. Ridge RUL regression baseline.
4. **Conformal** threshold on calibration negatives targeting empirical false-alarm rate ≈ `α=0.1`.
5. Unit-held-out FD001; transfer to FD003; secondary AI4I tabular split.

## Product intent (hospital ops)

Target users: clinical engineering / hospital biomed teams. Product features (health index, 30-day risk, technician-hour plan) remain available on the synthetic demo path and as planning hooks around the public-data risk scores. Field CMMS/sensor integration is **out of scope** for this maturity level 5 study.

## Synthetic lab demo (optional)

```bash
export PYTHONPATH=src
python -m inno_medical_eqm generate --out data/sample
python -m inno_medical_eqm validate
python -m inno_medical_eqm demo
```

## Licence / citation for data

- Saxena & Goebel (2008), NASA Prognostics Data Repository — C-MAPSS.
- Matzka (2020), AI4I 2020 Predictive Maintenance Dataset — UCI.

Author contact for papers: Mohammad Parsa Sohrabi (`oil.ms.sohrabi@gmail.com`).
