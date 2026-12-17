export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export NEW="$BASE/UNICOUNT_GPU152_V22"

source "$NEW/runtime_bridge/env_gpu152.sh"

export DEMO_DEPLOY="$NEW/port_stage"
export PRIVATE_BRIDGE="$DEMO_DEPLOY/runtime_bridge"

export CONFIG="$NEW/configs/c2.gpu152.json"

export PYTHONPATH="$PRIVATE_BRIDGE:$JOBROOT/scripts:$PYTHONPATH"

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export XDG_CACHE_HOME="$NEW/cache"
export MPLCONFIGDIR="$NEW/cache/matplotlib"

export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0=safe.directory
export GIT_CONFIG_VALUE_0="$CGD"
export GIT_OPTIONAL_LOCKS=0

unset UC_NATIVE_BOOST

# V2 ORIGINAL MEMORY PROFILE
export E84_CUDA_CAP_MIB=6144
export E8_GPU_WEIGHT_MIB=6144
export E8_CPU_WEIGHT_MEMORY=10GiB
