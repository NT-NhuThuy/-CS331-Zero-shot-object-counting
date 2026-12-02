#!/bin/bash
#SBATCH --job-name=UC-FULL-LIVE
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
export E8_GPU_WEIGHT_MIB=3072
export E8_CPU_WEIGHT_MEMORY=10GiB

PYTHON="$VIRTUAL_ENV/bin/python3"
export PYTHONPATH="$JOBROOT/scripts:$PYTHONPATH"


RUNNER="$JOBROOT/scripts/ws165_runtime_fix.py"

test -s "$RUNNER"

cd "$ROOT"

echo "===================================="
echo "UNICOUNT V2 FULL LIVE FSC1301"
echo "===================================="

hostname
date
nvidia-smi


echo "=== COMPUTE NODE ENVIRONMENT ==="

"$PYTHON" -u - <<'CHECK'
import sys
import os
import inspect

print("Python:", sys.version)
print("Executable:", sys.executable)
print("PYTHONPATH:", os.environ.get("PYTHONPATH"))

import PIL
import torch
import torchvision
import transformers
import numpy
import cv2
import joblib

from zoc.backends.countgd_grounding.backend import CountGDBackend

import MultiScaleDeformableAttention

print("Pillow:", PIL.__version__)
print("Torch:", torch.__version__)
print("CUDA:", torch.cuda.is_available())
print("ZOC:", inspect.getfile(CountGDBackend))
print("CUDA EXTENSION: IMPORT PASS")

assert torch.cuda.is_available()

print("COMPUTE NODE DEPENDENCIES PASS")
CHECK

echo "=== STAGE 1: NEGATIVE FEEDBACK ==="

"$PYTHON" -u "$RUNNER" feedback

echo "=== STAGE 2: V75 GATE ==="

"$PYTHON" -u "$RUNNER" gate

echo "=== STAGE 3: JOINT + CLIP ==="

CUDA_VISIBLE_DEVICES="" \
    "$PYTHON" -u "$RUNNER" thu

echo "=== STAGE 4: NATIVE + FINAL DECISION ==="

"$PYTHON" -u "$RUNNER" native

echo "=== STAGE 5: EVALUATION ==="

CUDA_VISIBLE_DEVICES="" \
    "$PYTHON" -u "$RUNNER" evaluate

echo "=== VERIFY FINAL ARTIFACTS ==="

test -s "$JOBROOT/outputs/full_live_predictions_1301.jsonl"

test -s "$JOBROOT/outputs/full_live_metrics.json"

echo "===================================="
echo "FULL UNICOUNT V2 PIPELINE COMPLETE"
echo "===================================="

date

cat "$JOBROOT/outputs/full_live_metrics.json"
