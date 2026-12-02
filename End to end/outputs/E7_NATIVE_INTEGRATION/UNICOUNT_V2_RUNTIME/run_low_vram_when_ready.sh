#!/usr/bin/env bash

set -Ee -o pipefail

cd /mlcv1/WorkingSpace/Personal/core_baotg/thu/UNICOUNT_E2E_RUN

source engineering_v1/env.sh

export E7="$PWD/outputs/E7_NATIVE_INTEGRATION"
export WORK="$PWD/outputs/E3B_THUY_NATIVE_V14"
export RT="$E7/UNICOUNT_V2_RUNTIME"

export CYCLE="/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/external/CycleGRPO_a0a45c561310"

export PYTHONPATH="$CYCLE:$PWD/src:$WORK/python_deps_extra:$WORK/python_deps:${PYTHONPATH:-}"

export HYDRA_FULL_ERROR=1

MIN_FREE=6144
CHECK_INTERVAL=30

test -f "$RT/live_low_vram_smoke.py"

echo "=== UNICOUNT V2 LOW VRAM WAIT QUEUE ==="
echo "Required VRAM: $MIN_FREE MiB"
echo "Check interval: $CHECK_INTERVAL seconds"

exec 9>>"$WORK/native_smoke.lock"

while true; do

    FREE=$(nvidia-smi -i 0 \
        --query-gpu=memory.free \
        --format=csv,noheader,nounits \
        | tr -d '[:space:]')

    echo "[$(date '+%F %T')] Free VRAM: $FREE MiB"

    if [[ "$FREE" =~ ^[0-9]+$ ]] && \
       [ "$FREE" -ge "$MIN_FREE" ]; then

        if flock -n 9; then

            FREE=$(nvidia-smi -i 0 \
                --query-gpu=memory.free \
                --format=csv,noheader,nounits \
                | tr -d '[:space:]')

            if [[ "$FREE" =~ ^[0-9]+$ ]] && \
               [ "$FREE" -ge "$MIN_FREE" ]; then

                echo "GPU READY: $FREE MiB"
                echo "Starting LOW VRAM SMOKE"

                break

            fi

            flock -u 9

        else

            echo "Another UNICOUNT runtime is running"

        fi

    fi

    echo "Waiting for available GPU..."

    sleep "$CHECK_INTERVAL"

done

python3 -u "$RT/live_low_vram_smoke.py"

echo "E8 LOW VRAM SMOKE FINISHED"
