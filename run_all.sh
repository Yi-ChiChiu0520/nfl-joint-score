#!/usr/bin/env bash
# Reproduce every number in the midterm report. Total ~10-15 min on a laptop CPU.
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_download.py
python scripts/02_features.py
python -m pytest -q tests
python scripts/03_sweep.py
python scripts/04_evaluate.py
python scripts/05_error_analysis.py
