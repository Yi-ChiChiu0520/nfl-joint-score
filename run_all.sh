#!/usr/bin/env bash
# Reproduce every number and figure in the midterm and final reports (~15 min on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_download.py
python scripts/02_features.py
python -m pytest -q tests
# midterm report
python scripts/03_sweep.py
python scripts/04_evaluate.py
python scripts/05_error_analysis.py
# final report
python scripts/07_final_sweep.py
python scripts/08_final_evaluate.py
python scripts/09_final_error_analysis.py
python scripts/10_figures.py
