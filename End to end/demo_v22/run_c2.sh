#!/bin/bash
set -eo pipefail
umask 077

test "$(hostname)" = "pc-152-Precision-T7610"
test "$(whoami)" = "baotg"

export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export NEW="$BASE/UNICOUNT_GPU152_V22"
export SRC="$NEW/sources/source"
export JOBROOT="$BASE/UNICOUNT_SLURM_WS165"

export HF_HOME="$JOBROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1

# GPU152 complete environment
source "$NEW/runtime_bridge/env_gpu152.sh"

export PYTHONPATH="$SRC/c2_p0:$SRC/c2_runtime/src:$SRC/c2_runtime:$SRC/c2_runtime/legacy/thuy/src:$JOBROOT/scripts:$PYTHONPATH"

export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0="$BASE/CountGDPlusPlus_UNICOUNT_PINNED"
export GIT_OPTIONAL_LOCKS=0

export RUN=$(mktemp -d "$NEW/runs/c2.XXXXXX")
printf '%s\n' "$RUN" > "$NEW/active_c2.path"

exec > >(tee "$RUN/runtime.log") 2>&1

echo "===== GPU PREFLIGHT ====="

nvidia-smi

FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)

echo "FREE VRAM: $FREE MiB"

if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt 20480 ]; then
    echo "BLOCKED_RESOURCE"
    exit 2
fi

cd "$SRC/c2_p0"

echo "===== C2 P0 STRICT RESIDENT ====="

timeout --signal=TERM --kill-after=30s 90m \
"$BASE/.venv_h200/bin/python3" \
-B -u "$NEW/runtime_bridge/c2_accept.py"

echo "===== GPU AFTER RELEASE ====="

nvidia-smi
