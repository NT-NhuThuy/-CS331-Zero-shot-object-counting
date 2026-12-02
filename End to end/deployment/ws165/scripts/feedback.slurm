#!/bin/bash
#SBATCH --job-name=UC-feedback
#SBATCH --partition=shared
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=36G
#SBATCH --time=2-00:00:00

set -euo pipefail

source /data/work/core_baotg/mlcv1/thu/UNICOUNT_SLURM_WS165/scripts/env_ws165.sh

echo "=== UNICOUNT WS165 FEEDBACK ==="
hostname
date
nvidia-smi

cd "$ROOT"

"$VIRTUAL_ENV/bin/python3" -u \
    "$JOBROOT/scripts/run_feedback_ws165.py"
