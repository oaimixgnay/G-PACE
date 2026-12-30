#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash workflows/analyze_predictions.sh
"${PYTHON:-python}" scripts/verify_budget.py
"${PYTHON:-python}" scripts/verify_stage_controls.py "$@"
