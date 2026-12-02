#!/usr/bin/env bash

set -Ee -o pipefail

cd /mlcv1/WorkingSpace/Personal/core_baotg/thu/UNICOUNT_E2E_RUN

source engineering_v1/env.sh

export E7="$PWD/outputs/E7_NATIVE_INTEGRATION"
export WORK="$PWD/outputs/E3B_THUY_NATIVE_V14"
export RT="$E7/UNICOUNT_V2_RUNTIME"

export CYCLE="/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/external/CycleGRPO_a0a45c561310"

export PYTHONPATH="$CYCLE:$WORK/python_deps_extra:$WORK/python_deps:$PWD/src:${PYTHONPATH:-}"

export HYDRA_FULL_ERROR=1

MIN_FREE=19456

echo "=== UNICOUNT V2 GPU WAIT QUEUE ==="
echo "Required free VRAM: ${MIN_FREE} MiB"

exec 9>"$WORK/native_smoke.lock"

while true; do

    FREE=$(nvidia-smi -i 0 \
        --query-gpu=memory.free \
        --format=csv,noheader,nounits \
        | tr -d '[:space:]')

    echo "[$(date '+%F %T')] Free VRAM: ${FREE} MiB"

    if [[ "$FREE" =~ ^[0-9]+$ ]] && \
       [ "$FREE" -ge "$MIN_FREE" ]; then

        if flock -n 9; then

            FREE=$(nvidia-smi -i 0 \
                --query-gpu=memory.free \
                --format=csv,noheader,nounits \
                | tr -d '[:space:]')

            if [[ "$FREE" =~ ^[0-9]+$ ]] && \
               [ "$FREE" -ge "$MIN_FREE" ]; then

                echo "GPU READY"
                echo "Starting live runtime..."

                break

            fi

            flock -u 9

        else

            echo "Native runtime lock is busy"

        fi

    fi

    echo "Waiting for available GPU..."
    sleep 60

done

python3 -u "$RT/live_runtime_v2.py" --smoke

echo "E8 LIVE GPU SMOKE FINISHED"
