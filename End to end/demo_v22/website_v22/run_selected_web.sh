#!/bin/bash
# New two-phase comparison; keep the tested GPU152 host/resource gates.
set -eo pipefail
umask 077
test "$(hostname)" = "pc-152-Precision-T7610"
test "$(whoami)" = "baotg"
test "${UNICOUNT_DIRECT_GPU152:-}" = "1"
test "$#" -eq 2

export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export NEW="$BASE/UNICOUNT_GPU152_V22"
export STAGE="$NEW/port_stage"
source "$STAGE/env_v2_gpu152.sh"
phase="$1"
case "$phase" in
    baseline|unicount_v2) export CUDA_VISIBLE_DEVICES=0 ;;
    thu)
        export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
        ;;
    *) exit 1 ;;
esac
test -r "$STAGE/runtime_fixed/deployment_manifest.json"
mkdir -p "$NEW/locks"
if [[ "$phase" != thu ]]; then
    exec 9>"$NEW/locks/gpu152_demo.lock"
    flock -n 9 || { echo BLOCKED_RESOURCE; exit 2; }
    IFS=, read -r FREE UTIL <<< "$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"
    FREE="${FREE//[[:space:]]/}"
    UTIL="${UTIL//[[:space:]]/}"
    echo "FREE VRAM: $FREE MiB | GPU UTIL: $UTIL%"
    [[ "$FREE" =~ ^[0-9]+$ && "$UTIL" =~ ^[0-9]+$ ]] || exit 1
    if [[ "$FREE" -lt 20480 || "$UTIL" -gt 10 ]]; then
        echo BLOCKED_RESOURCE
        exit 2
    fi
fi
exec "$VIRTUAL_ENV/bin/python3" -B -u "$PRIVATE_BRIDGE/selected_web_pipeline.py" "$phase" "$2"
