#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:?Choose ng, g2f_windows or g2f_variants}"
shift
export GPACE_PROCESSED="$(cd -- "${GPACE_PROCESSED:?Set GPACE_PROCESSED to the extracted data directory}" && pwd)"
case "$mode" in
  ng) script=ng.py ;;
  g2f_windows|g2f_variants)
    script=check.py
    export GPACE_G2F_EVAL="${GPACE_G2F_EVAL:-$root/outputs/g2f_2024_tcn_film_gpace_only_day100/evaluation}"
    [[ -f "$GPACE_G2F_EVAL/g2f_run_manifest.json" ]] || { echo 'Run workflows/g2f.sh first or set GPACE_G2F_EVAL.' >&2; exit 1; }
    export GPACE_G2F_EVAL="$(cd -- "$GPACE_G2F_EVAL" && pwd)"
    export CUDA_VISIBLE_DEVICES="" ;;
  *) echo 'Expected ng, g2f_windows or g2f_variants' >&2; exit 2 ;;
esac
cd "$root/experiments/stage_controls/$mode"
mkdir -p results
exec 9>results/lock
flock -n 9 || { echo 'Already running' >&2; exit 1; }
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 NUMEXPR_NUM_THREADS=6
export DEVICE="${DEVICE:-cpu}"
exec "${PYTHON:-python}" "scripts/$script" "$@"
