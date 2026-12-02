# CycleGRPO/V14B source recovery — provenance audit

Date: 2026-11-26. Source: user-uploaded `CYCLEGRPO_PROBE_SOURCE_RECOVERED_20261126.zip`.

## Verified

- ZIP SHA256: `296eb8e31aa716f881d0f316c3cd299fa566be8c148a6b86716bfe45654ba9b5`.
- ZIP CRC: PASS; 21 entries = 20 recovered source/config files + recovery manifest.
- Recovery SHA256 manifest: **20/20** file hashes **and sizes** PASS.
- `runtime_lock.json` SHA256: `58bf9637ec4ae733d52c42bf7fe6c36567ea0b1651e82379c47acec02e5ceab7` — matches independently recorded historical SHA256.
- `runtime_lock.json` adapter hashes: **5/5 PASS** (`capability_parser.py`, `native_bridge.py`, `run_native_smoke.py`, `freeze_smoke_outputs.py`, `capability_schema.json`).
- `smoke_budget.json` SHA256 agrees with runtime lock.
- All `.py` files parse as Python syntax and all `.json` files parse as JSON; **no import/inference execution**.

## Important provenance distinction

- `runtime_gate.py` was byte-recovered from the archive and validated by recovery manifest; its digest `1d729a180321d5a474f12336e10959649a47dd2a03cc214d3ca81101c6cc04fc` is **not listed** in `runtime_lock.json`'s `adapter_files_sha256`. Therefore its SHA is not independently frozen by that historical lock.
- `native_source_manifest.json` contains **upstream** CycleGRPO source commit `a0a45c561310201a6078f58f60928f03a71a2e67` and SHA256 for four upstream evaluation scripts; those scripts are **not included** in this handoff, so upstream source-hash parity has **not** been checked here.
- `native_source_manifest.json` records `weights_downloaded_for_this_probe=false`, `checkpoint_sha256=null`, and `runtime_roundtrip_verified=false`. The later `runtime_lock.json` records exact hashes for weights and inputs. They describe different provenance states; do **not** equate the early source manifest with proof of later native inference reproduction.
- The frozen V14B 180/180 replay and 5/5 artifact hashes were **reported by the collaborator**, not tested in this audit.

## Historical model/resources (paths are historical, not currently confirmed usable)

- Model repo: `XinNUS/CycleGRPO-4B`.
- Model revision: `7fe0d9505bcd7b26733d9b792e85219aedca4c7c`.
- Model directory: `/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/checkpoints/cyclegrpo_smoke_20261027/CycleGRPO-4B`.
- Model shard #1 SHA256: `abb123fce7f4fbf55386d91cda6833689fb90493f9cd9d6a71ec67ff4441c273`.
- Model shard #2 SHA256: `97029b4fe9416e7ed0babc6e83e1a1b361bec738ba0d77f666f5b64379691aff`.
- SAMTok auxiliary repo: `zhouyik/Qwen3-VL-4B-SAMTok` at revision `84f397b40b518d32e7131e81751b7b4cfa679778`.
- VQ mask tokenizer path: `/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/checkpoints/cyclegrpo_smoke_20261027/SAMTok_aux/mask_tokenizer_256x2.pth`; SHA256 `28536f6fb5224060eedd370c483c95336714e034375e75016438cbd2f168795c`.
- SAM2 path: `/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/checkpoints/cyclegrpo_smoke_20261027/SAMTok_aux/sam2.1_hiera_large.pt`; SHA256 `2647878d5dfa5098f2f8649825738a9345572bae2d4350a2468587ece47dd318`.
- Upstream CycleGRPO source commit: `a0a45c561310201a6078f58f60928f03a71a2e67`.

**Current filesystem status:** user-provided server inventory found only Hugging Face cache metadata at the model and SAMTok paths, not usable `.safetensors`/`.pth`/`.pt` weights. Do not tell collaborators these checkpoints exist or are loadable.

## Runtime dependencies / usage gates

- `run_native_smoke.py` imports `capability_parser.py`, `native_bridge.py`, `prepare_manifest.py`, and `runtime_gate.py`. Those are present in the minimal handoff.
- A native run also requires unbundled `smoke_tasks.jsonl`, `cases_input.jsonl`, `ownership_case_input.jsonl`, locked input images, upstream `external/CycleGRPO` source, Python model dependencies, and full weights verified against `runtime_lock.json`.
- The original `runtime_gate.py` invokes **Git subprocess commands** (`rev-parse`, `status`) when validating upstream source. The user's shared-server policy forbids Git operations there: **do not execute this gate on their Linux server as-is**. Hashes may be checked in a separate read-only script without Git.
- `run_native_smoke.py` has GPU stages (`--execute`) and a default minimum-free VRAM gate of 18 GiB. No GPU calls are authorized or performed here.
- The compact handoff does not reproduce native inference by itself; it preserves the source/config contract for further audit.

## Minimal handoff files

- `native_bridge.py` — 7087 bytes, SHA256 `ab9c1addc7cfb9230da2a106209e2a13aa4713dab51ba1312ad57b1077680e20`
- `capability_parser.py` — 13870 bytes, SHA256 `5df0b30460c5a0881571934c6f716a816043c33690c06d1ec48d45f7381b6031`
- `run_native_smoke.py` — 13581 bytes, SHA256 `b5c050e86c3fbee892f17ed501e8d252c95be86c18a90d60b688323f311ceef6`
- `runtime_gate.py` — 4814 bytes, SHA256 `1d729a180321d5a474f12336e10959649a47dd2a03cc214d3ca81101c6cc04fc`
- `prepare_manifest.py` — 5116 bytes, SHA256 `c1129229c118022f34b3ce995dbbf8357422c5b919e319c82692422e18c81b18`
- `prepare_smoke_tasks.py` — 2394 bytes, SHA256 `629a4cb7bdf8c3f3150abf3a296c78ef393a57202b8c68cf54aaa9eccaaa79e6`
- `freeze_smoke_outputs.py` — 5356 bytes, SHA256 `025af6674c7bb90861c418d06315297ae5f2d947da5bf8630e24b7f2e8e00482`
- `create_runtime_lock.py` — 2873 bytes, SHA256 `fd7e21f33c2efc2c1f5115918da27dcdc390132623fc94181f50a15eca55e164`
- `capability_schema.json` — 3113 bytes, SHA256 `6c22170249566599dcec02ab833d9552d9be859c5c094b602f3827b21c7c65cf`
- `native_source_manifest.json` — 909 bytes, SHA256 `8cf2c86bf716ff26553aa84686d3875e7506163dfa032b46e5bc082e89e25f10`
- `runtime_lock.json` — 3142 bytes, SHA256 `58bf9637ec4ae733d52c42bf7fe6c36567ea0b1651e82379c47acec02e5ceab7`
- `runtime_lock.example.json` — 1131 bytes, SHA256 `38ac4ad6b1ccbec5877d2c3a4f23335de9b2ee15732e9fa8fdd6d25edc24cf84`
- `smoke_budget.json` — 530 bytes, SHA256 `18bfbf74160af830de4819f3510df2d3a52d1f47841cd43159e5d86670f199f8`


Use the four original `.py` modules as source references, keep their bytes unchanged, and record a new run/provenance ID if replacing checkpoint locations or runtime logic.
