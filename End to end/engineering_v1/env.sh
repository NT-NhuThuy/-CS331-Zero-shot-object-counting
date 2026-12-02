export BASE=/mlcv1/WorkingSpace/Personal/core_baotg/thu
export ROOT="$BASE/UNICOUNT_E2E_RUN"
export CGD="$BASE/CountGDPlusPlus_UNICOUNT_PINNED"
export XAMXI="$BASE/xamxi"

export FREEZE="$ROOT/engineering_v1"

export C3="$ROOT/outputs/R36_C3_20261125_011356_3347800"
export R34="$ROOT/outputs/R34_T08_20261125_005457_3339481"
export R37="$ROOT/outputs/R37_C3_LIVE_20261125_011632_3348736"
export R4A="$ROOT/outputs/R4A_ACTIVE_20261125_012248_3351361"
export R4B="$ROOT/outputs/R4B_SHARED_FEATURES_20261125_012737_3353410"
export R4D="$ROOT/outputs/R4D_FEATURE_ROUTING_20261125_013658_3357433"
export R4D2="$ROOT/outputs/R4D2_LIVE_ROUTING_20261125_013824_3358044"
export R4E="$ROOT/outputs/R4E_TARGETED_RECOVERY_20261125_014910_3362292"
export R4F="$ROOT/outputs/R4F_JOINT_RECONCILIATION_20261125_015459_3364512"

source "$BASE/.venv_h200/bin/activate"

export CUDA_HOME="$BASE/cuda-13.0-unicount"
export PATH="$CUDA_HOME/bin:$PATH"

export CLIP_DEPS="$ROOT/assets/python_deps/openclip_2.32.0"
export CLIP_CACHE="$ROOT/assets/openclip_weights"

export PYTHONPATH="$FREEZE:$R4F:$R4E:$R4D:$R4B:$R4A:$CLIP_DEPS:$C3/original:$C3:$ROOT/src:$CGD:$CGD/models/GroundingDINO/ops:${PYTHONPATH:-}"

export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/torch/lib:$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1

export CONFIG="$ROOT/configs/integrations/official_pseudo3_gpu_pilot_assets_20261124.json"

export LAUNCHER="$ROOT/outputs/gpu_smoke_20261124/launch_t11_tf5_pilot.py"

export FSC_ARCHIVE="$ROOT/outputs/FSC1301_FINAL_20261124_223725_3273389.zip"

export FSC_IMAGES="$BASE/../thuy/ZOC/data/fscd147/FSC147_384_V2/images_384_VarV2"

export QWEN_REVISION=ebb281ec70b05090aa6165b016eac8ec08e71b17
