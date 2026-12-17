#!/bin/bash
set -eo pipefail
umask 077

test "$(hostname)" = "pc-152-Precision-T7610"
test "$(whoami)" = "baotg"
test "${UNICOUNT_DIRECT_GPU152:-}" = "1"

export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export NEW="$BASE/UNICOUNT_GPU152_V22"
export SRC="$NEW/sources/source"
export WEB="$NEW/website_v22"

METHOD="$1"
shift

export CUDA_VISIBLE_DEVICES=0
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg

exec 9>"$NEW/locks/gpu152_demo.lock"
flock -n 9 || { echo BLOCKED_RESOURCE; exit 2; }

IFS=, read -r FREE UTIL <<< "$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"

FREE="${FREE//[[:space:]]/}"
UTIL="${UTIL//[[:space:]]/}"

echo "FREE VRAM: $FREE MiB"
echo "GPU UTIL: $UTIL%"

[[ "$FREE" =~ ^[0-9]+$ ]]
[[ "$UTIL" =~ ^[0-9]+$ ]]

if [ "$FREE" -lt 20480 ] || [ "$UTIL" -gt 10 ]; then
    echo "BLOCKED_RESOURCE"
    exit 2
fi

case "$METHOD" in

loc)
    source "$NEW/runtime_bridge/env_gpu152.sh"

    export PYTHONPATH="$SRC/c2_p0:$SRC/c2_runtime/src:$SRC/c2_runtime:$SRC/c2_runtime/legacy/thuy/src:$JOBROOT/scripts:$PYTHONPATH"

    export GIT_CONFIG_COUNT=1
    export GIT_CONFIG_KEY_0=safe.directory
    export GIT_CONFIG_VALUE_0="$BASE/CountGDPlusPlus_UNICOUNT_PINNED"
    export GIT_OPTIONAL_LOCKS=0

    cd "$SRC/c2_p0"
    ;;

thuy)
    unset PYTHONPATH
    unset PYTHONHOME
    unset LD_LIBRARY_PATH

    export FQIE_VERIFIER_PYTHONPATH="$SRC/c3_verifier_deps"
    export XDG_CACHE_HOME="$NEW/cache"
    export MPLCONFIGDIR="$NEW/cache/matplotlib"

    cd "$SRC"
    ;;

*)
    echo "INVALID METHOD"
    exit 2
    ;;
esac

exec "$BASE/.venv_h200/bin/python3" \
-B -u "$WEB/member_adapter.py" \
--method "$METHOD" "$@"
