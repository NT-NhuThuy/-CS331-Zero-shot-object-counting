#!/bin/bash
set -eo pipefail
umask 077

test "$(hostname)" = "pc-152-Precision-T7610"
test "$(whoami)" = "baotg"

export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export NEW="$BASE/UNICOUNT_GPU152_V22"
export SRC="$NEW/sources/source"

unset PYTHONPATH
unset PYTHONHOME
unset LD_LIBRARY_PATH

export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg

export FQIE_VERIFIER_PYTHONPATH="$SRC/c3_verifier_deps"

export XDG_CACHE_HOME="$NEW/cache"
export MPLCONFIGDIR="$NEW/cache/matplotlib"

mkdir -p "$NEW/runs" "$MPLCONFIGDIR"

export RUN=$(mktemp -d "$NEW/runs/c3.XXXXXX")

printf '%s\n' "$RUN" > "$NEW/active_c3.path"

exec > >(tee "$RUN/runtime.log") 2>&1

echo "===== C3 SOURCE INTEGRITY ====="

(
    cd "$SRC/c3_thuy_v3/core"
    sha256sum -c SHA256SUMS
)

echo "===== CONFIG CHECK ====="

test -r "$NEW/configs/c3.gpu152.json"
test -r "$NEW/sources/reference/input.png"

echo "===== GPU PREFLIGHT ====="

nvidia-smi

FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)

echo "FREE VRAM: $FREE MiB"

if ! [[ "$FREE" =~ ^[0-9]+$ ]] || [ "$FREE" -lt 20480 ]; then
    echo "BLOCKED_RESOURCE"
    exit 2
fi

cd "$SRC"

echo "===== C3 FQIE V3 ====="
echo "RUN DIRECTORY: $RUN"
echo "BATCH SIZE: 8"
echo "REPEATS: 2"

timeout --signal=TERM --kill-after=30s 45m \
"$BASE/.venv_h200/bin/python3" \
-B -u -m c3_thuy_v3.smoke \
--config "$NEW/configs/c3.gpu152.json" \
--work-root "$RUN/evidence" \
--image "$NEW/sources/reference/input.png" \
--query "keyboard keys" \
--batch-size 8 \
--repeats 2

echo "===== C3 GPU152 SMOKE COMPLETED ====="

echo "===== GPU AFTER RELEASE ====="

nvidia-smi

echo "EVIDENCE DIRECTORY: $RUN"
