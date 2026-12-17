#!/bin/bash -l
set -euo pipefail
code="$(cd -- "$(dirname -- "$0")" && pwd)"
module load python/3.11.7
source /albedo/work/projects/p_landcoverUNET/unet/.venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
python -B "$code/sequential.py" prepare "$@"
printf 'Prepared only. Next run the CPU preflight in the new suite. No jobs submitted.\n'
