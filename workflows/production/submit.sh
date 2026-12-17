#!/bin/bash -l
set -euo pipefail
control="$(cd -- "$(dirname -- "$0")" && pwd)"
suite="$(dirname -- "$control")"
module load python/3.11.7
source /albedo/work/projects/p_landcoverUNET/unet/.venv/bin/activate
export PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
python -B "$control/submit.py" --suite "$suite" "$@"
