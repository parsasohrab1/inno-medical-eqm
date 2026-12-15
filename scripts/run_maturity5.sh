#!/usr/bin/env bash
# One-command maturity level 5: download public data → evaluate → write results/figures.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/download_public_data.py
python3 -m pip install -q -r requirements.txt
export PYTHONPATH=src
python3 -m inno_medical_eqm maturity5 "$@"
python3 -m unittest discover -s tests -v
echo "OK — see results/results.json and results/figures/"
