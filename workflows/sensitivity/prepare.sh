#!/bin/bash -l
set -euo pipefail
code="$(cd -- "$(dirname -- "$0")" && pwd)"
module load python/3.11.7
source /albedo/work/projects/p_landcoverUNET/unet/.venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
python -B "$code/snapshots.py" prepare "$@"
printf 'Prepared only. Run the real-input CPU preflight next. No jobs submitted.\n'
