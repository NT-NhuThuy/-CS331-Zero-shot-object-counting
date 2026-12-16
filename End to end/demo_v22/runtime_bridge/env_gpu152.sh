export BASE="/mlcv1/WorkingSpace/Personal/core_baotg/thu"
export ROOT="$BASE/UNICOUNT_E2E_RUN"
export E7="$ROOT/outputs/E7_NATIVE_INTEGRATION"
export RT="$E7/UNICOUNT_V2_RUNTIME"
export WORK="$ROOT/outputs/E3B_THUY_NATIVE_V14"
export JOBROOT="$BASE/UNICOUNT_SLURM_WS165"
export BATCH="$RT/generalized_sessions/E84_FULL_FSC1301_V1"

export CGD="$BASE/CountGDPlusPlus_UNICOUNT_PINNED"
export XAMXI="$BASE/xamxi"
export FREEZE="$ROOT/engineering_v1"

export C3="$ROOT/outputs/R36_C3_20261125_011356_3347800"
export R4A="$ROOT/outputs/R4A_ACTIVE_20261125_012248_3351361"
export R4B="$ROOT/outputs/R4B_SHARED_FEATURES_20261125_012737_3353410"
export R4D="$ROOT/outputs/R4D_FEATURE_ROUTING_20261125_013658_3357433"
export R4E="$ROOT/outputs/R4E_TARGETED_RECOVERY_20261125_014910_3362292"
export R4F="$ROOT/outputs/R4F_JOINT_RECONCILIATION_20261125_015459_3364512"

export CLIP_DEPS="$ROOT/assets/python_deps/openclip_2.32.0"
export CLIP_CACHE="$ROOT/assets/openclip_weights"

export CYCLE="$BASE/../thuy/ZOC/external/CycleGRPO_a0a45c561310"

export FSC_IMAGES="$BASE/../thuy/ZOC/data/fscd147/FSC147_384_V2/images_384_VarV2"

export FSC_ARCHIVE="$ROOT/outputs/FSC1301_FINAL_20261124_223725_3273389.zip"

export LAUNCHER="$ROOT/outputs/gpu_smoke_20261124/launch_t11_tf5_pilot.py"

export QWEN_REVISION=ebb281ec70b05090aa6165b016eac8ec08e71b17

export VIRTUAL_ENV="$BASE/.venv_h200"
export CUDA_HOME="$BASE/cuda-13.0-unicount"

export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"

export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export PYTHONPATH="$RT:$E7:$CYCLE:$FREEZE:$R4F:$R4E:$R4D:$R4B:$R4A:$CLIP_DEPS:$C3/original:$C3:$ROOT/src:$CGD:$CGD/models/GroundingDINO/ops:$WORK/python_deps_bnb:$WORK/python_deps_extra:$WORK/python_deps"

export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg
export HYDRA_FULL_ERROR=1

export XDG_CACHE_HOME="$NEW/cache"
export MPLCONFIGDIR="$NEW/cache/matplotlib"

export CONFIG="$JOBROOT/cache/detector_config.ws165.json"

export PYTORCH_CUDA_ALLOC_CONF="backend:native,expandable_segments:True"

# Shared offline Hugging Face checkpoint
export HF_HOME="$JOBROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# WS165 ZOC PATH FIX
export ZOC_SRC="$BASE/unicount/legacy/thuy/src"
export PYTHONPATH="$ZOC_SRC:$PYTHONPATH"
