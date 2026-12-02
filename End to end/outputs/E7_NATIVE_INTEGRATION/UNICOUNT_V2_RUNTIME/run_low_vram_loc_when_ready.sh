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

SESSION="$RT/low_vram_sessions/low_vram_fbmw7bg7"

test -f "$SESSION/baseline_evidence.json"

exec 8>>"$SESSION/loc_queue.lock"

flock -n 8 || {
    echo "Another LOC queue is already running"
    exit 73
}

run_gpu_stage() {

    local MODE="$1"
    local MIN_FREE="$2"

    echo "=== WAITING FOR $MODE ==="
    echo "Required VRAM: $MIN_FREE MiB"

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
                    break

                fi

                flock -u 9
            fi
        fi

        sleep 30

    done

    python3 -u "$RT/live_low_vram_loc.py" \
        "$SESSION" "$MODE"

    flock -u 9
    exec 9>&-

    echo "STAGE COMPLETE: $MODE"

}

if [ ! -f "$SESSION/live_v7_acquisition.json" ]; then

    run_gpu_stage acquire 12288

else

    echo "ACQUISITION ALREADY COMPLETED"

fi

if [ ! -f "$SESSION/live_v7_feedback.json" ]; then

    DECISION=$(python3 -c '
import json,sys
with open(sys.argv[1]) as f:
    print(json.load(f)["original_evidence"]["decision"])
' "$SESSION/live_v7_acquisition.json")

    if [ "$DECISION" = "USE" ]; then

        run_gpu_stage feedback 6144

    else

        CUDA_VISIBLE_DEVICES="" python3 -u \
            "$RT/live_low_vram_loc.py" \
            "$SESSION" feedback

    fi

else

    echo "FEEDBACK ALREADY COMPLETED"

fi

echo "E8 LOW VRAM LOC PIPELINE FINISHED"
