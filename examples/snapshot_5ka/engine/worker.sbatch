#!/bin/bash -l
#SBATCH --account=ptu_biodiver.ptu_biodiver
#SBATCH --partition=gpu
#SBATCH --qos=12h
#SBATCH --time=12:00:00
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -euo pipefail
suite="${1:?Pass suite directory}"
index="${SLURM_ARRAY_TASK_ID:?This worker requires a Slurm array task}"
module load python/3.11.7
source /albedo/work/projects/p_landcoverUNET/unet/.venv/bin/activate
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export GDAL_CACHEMAX=256 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTHONIOENCODING=utf-8
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -B "$suite/control/snapshots.py" worker --suite "$suite" --index "$index"
