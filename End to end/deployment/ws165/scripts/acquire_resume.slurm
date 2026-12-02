#!/bin/bash
#SBATCH --job-name=UC-acquire
#SBATCH --partition=shared
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=36G
#SBATCH --time=5-00:00:00

set -euo pipefail
umask 077

source /data/work/core_baotg/mlcv1/thu/UNICOUNT_SLURM_WS165/scripts/env_ws165.sh

export E84_CUDA_CAP_MIB=6144

echo "=== UNICOUNT FULL ACQUISITION RESUME ==="

hostname
date
nvidia-smi

cd "$ROOT"

"$VIRTUAL_ENV/bin/python3" -u \
    "$JOBROOT/scripts/resume_acquisition_ws165.py"
