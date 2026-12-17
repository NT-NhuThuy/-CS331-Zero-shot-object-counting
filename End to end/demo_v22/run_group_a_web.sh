#!/bin/bash
set -eo pipefail
umask 077

test "$(hostname)" = "pc-152-Precision-T7610"
test "$(whoami)" = "baotg"
test "${UNICOUNT_DIRECT_GPU152:-}" = "1"

export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export NEW="$BASE/UNICOUNT_GPU152_V22"
export STAGE="$NEW/port_stage"

source "$STAGE/env_v2_gpu152.sh"

export CUDA_VISIBLE_DEVICES=0

PY="$VIRTUAL_ENV/bin/python3"

mkdir -p "$NEW/runs" "$NEW/locks"

exec 9>"$NEW/locks/gpu152_demo.lock"

flock -n 9 || {
    echo "BLOCKED: another demo request is active"
    exit 2
}

export RUN=$(mktemp -d "$NEW/runs/group_a.XXXXXX")

printf '%s\n' "$RUN" > "$NEW/active_group_a_web.path"

exec > >(tee "$RUN/runtime.log") 2>&1

test -r "$STAGE/runtime_fixed/deployment_manifest.json"

test "$#" -eq 3

export IMAGE="$1"
export QUERY="$2"
export EXPECTED_SHA="$3"

test -f "$IMAGE"
test -n "$QUERY"

[[ "$EXPECTED_SHA" =~ ^[0-9a-f]{64}$ ]]


echo "===== INPUT INTEGRITY ====="

sha256sum -c <<EOF
$EXPECTED_SHA  $IMAGE
EOF

echo "===== GPU PREFLIGHT ====="

nvidia-smi

IFS=, read -r FREE UTIL <<< "$(nvidia-smi -i 0 --query-gpu=memory.free,utilization.gpu --format=csv,noheader,nounits)"

FREE="${FREE//[[:space:]]/}"
UTIL="${UTIL//[[:space:]]/}"

echo "FREE VRAM: $FREE MiB"
echo "GPU UTIL: $UTIL%"

if ! [[ "$FREE" =~ ^[0-9]+$ && "$UTIL" =~ ^[0-9]+$ ]]; then
    echo "BLOCKED_RESOURCE: invalid GPU telemetry"
    exit 2
fi

if [ "$FREE" -lt 20480 ] || [ "$UTIL" -gt 10 ]; then
    echo "BLOCKED_RESOURCE: GPU busy"
    exit 2
fi

echo "===== UNICOUNT V2 LIVE ====="

timeout --signal=TERM --kill-after=30s 90m \
"$PY" -B -u \
"$PRIVATE_BRIDGE/unicount_ws165_live.py" \
--image "$IMAGE" \
--query "$QUERY" \
2>&1 | tee "$RUN/v2.log"

mapfile -t SESSIONS < <(
    sed -n 's/^SESSION: //p' "$RUN/v2.log"
)

test "${#SESSIONS[@]}" -eq 1

export SESSION="${SESSIONS[0]}"

test -f "$SESSION/final_result.json"

echo "===== SHARED BASELINE SESSION ====="
echo "$SESSION"

echo "===== THU C1 SHARED INFERENCE ====="

CUDA_VISIBLE_DEVICES="" \
OMP_NUM_THREADS=4 \
MKL_NUM_THREADS=4 \
OPENBLAS_NUM_THREADS=4 \
timeout --signal=TERM --kill-after=30s 15m \
"$PY" -B -u \
"$PRIVATE_BRIDGE/c1_ws165_live.py" \
--cpu-session "$SESSION" \
--output "$RUN/c1_result.json"

echo "===== GROUP A VALIDATION ====="

CUDA_VISIBLE_DEVICES="" "$PY" -B -u \
"$PRIVATE_BRIDGE/group_a_web_validate.py"

echo "===== GROUP A WEB INFERENCE PASS ====="

nvidia-smi

echo "EVIDENCE DIRECTORY: $RUN"
