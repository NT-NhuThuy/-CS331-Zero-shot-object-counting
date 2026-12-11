# C2 — Update evidence 09/12/2026

> **Evidence hiện có:** Kaggle V4 đã chạy CountGD++ full-live một query và V7.5 tile inference trên GPU, nhưng **B0 canonical parity chưa đạt** (13 so với 12 trên `1458.jpg`); recovery V7.5 nguyên bản **không được chấp nhận** do panel parse FAIL. V5 sửa prompt Qwen và đạt gate **chỉ trong thử nghiệm chẩn đoán**, count 179 không phải dự đoán chính thức. Chi tiết: `docs/c2/C2_CLOSING_STATUS_20261209.md`. Đây là evidence được báo cáo trong handoff; bước tích hợp Git không chạy lại GPU hoặc kiểm tra các ZIP V4/V5 gốc ngoài repository.

## Kiểm tra tích hợp local — 09/12/2026

Source được tích hợp additive trên `origin/main` tại `69ee422a9039978f4f0ba001654ee74072059425`, branch `feature/c2-v7-v75-gradio-evidence-20261209`. `python -m compileall -q c2_demo` PASS; pytest mới chạy đạt **5/5 PASS trong 0.27s** trên Windows Python 3.12.14. Bộ tests không import Torch, Transformers hoặc Gradio; không tải model, nâng/hạ thư viện hay chạy inference GPU. Đây là bằng chứng CPU contract, không phải kiểm thử triển khai Gradio hoặc chứng nhận parity.

---

# C2 Lộc — V7 + V7.5 Gradio and real-model E2E handoff (09/12/2026)

**Owner:** C2 (Lộc). **Target repository:** `NT-NhuThuy/-CS331-Zero-shot-object-counting` (branch from `main`, then review PR). This handoff is an additive `c2_demo/` package; **do not replace** existing `src/countlab/`, notebooks, checkpoints, or GT/evaluator files.

## Honest status

- **CPU unit tests:** 5/5 PASS, rerun on the integration checkout. The replay callback shows stored historical counts with an explicit `HISTORICAL REPLAY / PARITY FAIL` banner; the Gradio deployment itself remains unvalidated.
- **Real-model evidence:** V4 recorded selected GPU executions, including the canonical B0 mismatch and rejected original recovery. The current source integration does not repeat that execution or certify the deployed Gradio runtime. Validate exact assets/runtime, Qwen revision and full UI flow before claiming an end-to-end demo is complete.
- **FSC1301** (1301 pairs): historical C2 V7+V7.5 MAE 14.30515; 102/1301 baseline-count mismatches against Thúy's canonical B0, with additional box/score differences. **Do not claim official comparable C2 accuracy.**
- **Canonical B0 frozen mode** is the preferred inference experiment: preserves exact candidate pool from Thúy's B0 `public.json` + `B0.json` and runs **actual** V7/Qwen feedback + V7.5 tiling/Qwen. For arbitrary images use `full-live` (not certified canonical parity).
- **No raw images, GT, model weights, tokens or secrets** in this handoff. Replay predictions are GT-free and explicitly marked historical.

## Layout

| Path | Description |
|---|---|
| `c2_demo/contracts.py` | V7 router, V7.5 acceptance gate, exact E2B composition, SHA checks |
| `c2_demo/frozen.py` | Match query ID, text, image SHA to Thúy's `public.json`/`B0.json` |
| `c2_demo/source_loader.py` | Loads **only** historical notebook function cells, exact original SHA required |
| `c2_demo/live.py` | Real-model single-query C2 stages; no mock or replay fallback |
| `c2_demo/live_cli.py` | CLI for live GPU; fails with `FAILED.json` if runtime/assets absent |
| `c2_demo/app.py` | Gradio replay and live UI, annotated **B0 proposals only** |
| `examples/C2_FSC1301_HISTORICAL_REPLAY_PARITY_FAIL.json` | 1301 GT-free historical predictions (not canonical comparable) |
| `tests/test_c2_demo.py` | CPU tests, no model downloads |

## Install into the group repo

The files in this PR are already placed at their repository paths. The Git integration extracted `C2_CODEX_GITHUB_PUSH_PACKAGE_20261209.zip` outside the repository and verified all 15 checksum entries before copying the 14 allowed C2 files. Its archive SHA256 is `4651d0d7246f6806f731484cf543db144fdc85ae8bcce89f623d976b2cc3f649`. No existing file was overwritten. The package contains no installer or push shell script.

Verify `c2_demo/app.py` and the existing `src/countlab/integrations/countgd_official.py` both exist. From the repository root, use an existing CPU test environment with pytest and Pillow. If either is missing, install only those test dependencies in an isolated CPU environment:

```bash
python -m pip install pytest Pillow
python -m compileall -q c2_demo
PYTHONPATH=src:. python -m pytest -q tests/test_c2_demo.py
```

`tests/test_c2_demo.py` is added alongside existing tests without changing them. On Windows, use the platform path separator (`;`) in `PYTHONPATH`. Optional demo dependencies are listed in `requirements-demo.txt`; installing them and provisioning a locked live-model environment were not part of this CPU integration. Do not use an editable `.[online]` install to silently replace Torch/Transformers in an existing CUDA environment.

### A. Replay demo (no GPU)

Provide the FSC-147 image dataset (e.g. Kaggle mounted `FSC147_384_V2/images_384_VarV2`); replay requires an **exact image** and **the matching query text and ID**. Optional: extracted canonical B0 cohort directory for overlay.

```bash
export C2_REPLAY_JSON="$PWD/examples/C2_FSC1301_HISTORICAL_REPLAY_PARITY_FAIL.json"
# Optional, if canonical export was extracted:
export C2_B0_DIRECTORY="/data/CS331_SHARED_B0_V1_20261208T114452Z/FSC1301"
PYTHONPATH=src:. python -m c2_demo.app --port 7860
```

UI: choose **Historical replay**; enter the exact canonical `query_id` and query, upload corresponding image. Replay reports `HISTORICAL_REPLAY_NO_LIVE_MODEL`, **never** "live". If `C2_B0_DIRECTORY` is configured, orange rectangles represent **canonical B0 candidates**, not final predicted C2 instances. `MAE 14.3051` is historical exploratory accuracy; no GT is involved in UI inference.

### B. Real inference demo (GPU + weights needed)

Prerequisites: official repo source, CountGD++ 1.25 GB checkpoint, local BERT-base-uncased, CUDA extension, correct locked runtime and Qwen3-VL-4B weights. The canonical CountGD adapter is **strict**; if library/CUDA/source/checkpoint/extension hashes mismatch, it **intentionally blocks execution**. **Do not change CUDA flags, bypass hash checks, or edit upstream source to force PASS.**

Inspect the group baseline config `configs/integrations/official_pseudo3_example.json`; its `FILL_*` entries must be replaced with the **actual immutable hashes, exact versions and existing local paths**. The server's `End to end/deployment/ws165/detector_config.ws165.json` is an example of a **different server's runtime**; it is **not a drop-in Kaggle T4 config**. The historical Qwen revision was not frozen; get and record an exact commit before running (new runtime evidence, not past metric reproduction).

First, with a known canonical FSC query and image, run **frozen-b0**:

```bash
export C2_QWEN_REVISION='REPLACE_WITH_40_HEX_HF_MODEL_COMMIT'
PYTHONPATH=src:. python -m c2_demo.live_cli \
  --image /data/FSC147_384_V2/images_384_VarV2/5365.jpg \
  --query marbles --query-id POS__5365__marbles \
  --repo "$PWD" --mode frozen-b0 \
  --b0-directory /data/CS331_SHARED_B0_V1_20261208T114452Z/FSC1301 \
  --official-config /secure/path/countgd_locked.json \
  --qwen-revision "$C2_QWEN_REVISION" \
  --out-dir outputs/c2_frozen_pilot_5365
```

For **arbitrary uploaded images** when model is ready:

```bash
PYTHONPATH=src:. python -m c2_demo.live_cli \
  --image /data/own_photo.jpg --query marbles --query-id demo_marbles_001 \
  --repo "$PWD" --mode full-live \
  --official-config /secure/path/countgd_locked.json \
  --qwen-revision "$C2_QWEN_REVISION" \
  --out-dir outputs/c2_full_live_demo_001
```

**Outputs:**

- `model_asset_gate.json`: strict deterministic CountGD parity preflight.
- `request.json`: GT-free image SHA, notebook source hashes and model revision.
- `stage1_baseline.json`: frozen B0 candidates (or real freshly computed candidates).
- `stage2_v7_qwen.json`: contact-sheet classification, confounder discovery, router evidence.
- `stage3_v7_feedback_and_route.json`: genuine CountGD negative prompt/exemplar feedback and V7 route.
- `v75_tiles.json`: real 4×4/8×8/conditional 12×12 tiled results, **only if B0≤3**.
- `stage4_v75_gate.json`: full-image Qwen presence check, 6-panel classification, and deterministic gate.
- `prediction.json`: `V7+V7.5 = accepted_recovery ? V75_count : V7_count` and counts/cost evidence.
- On failure: `FAILED.json`, **no fabricated success**.

Gradio live:

```bash
export C2_OFFICIAL_CONFIG=/secure/path/countgd_locked.json
export C2_QWEN_REVISION='REPLACE_WITH_40_HEX_HF_MODEL_COMMIT'
export C2_B0_DIRECTORY=/data/CS331_SHARED_B0_V1_20261208T114452Z/FSC1301
export C2_REPLAY_JSON="$PWD/examples/C2_FSC1301_HISTORICAL_REPLAY_PARITY_FAIL.json"
PYTHONPATH=src:. python -m c2_demo.app --port 7860
```

Select **Canonical B0 + live C2** for a known public cohort, or **Full live E2E** for a new photo. The native two-pass detector is not rerun in frozen mode, but CountGD++ is still used for negative feedback/tiling as needed. The app has a queue concurrency of 1 (T4 protection).

## Provenance and scientific limitations

1. The original notebook source guards require SHA256: V7 `2d66bf59…`, V7.5 `acd1bd49…`; the loader uses only specific function-definition cells and never executes the historical setup/label/evaluation cells. The committed notebook blobs match these pins on the integration base. Windows automatic CRLF checkout changes their working-file hashes; that checkout will be blocked for live loading. Use a deployment checkout preserving the pinned Git bytes, and **do not edit hashes or notebook source to bypass the guard**.
2. Frozen B0 image SHA/ID/query checks **do not** certify downstream model parity; they only certify the **input candidate pool**.
3. The frozen B0 artifact contains GT under `eval_only/`. **Never pass this folder to inference**. The C2 code loads only `public.json` and `B0.json`.
4. No automatic conversion of CountGD++ detector counts to final physical-instance boxes: the Gradio overlay is clearly labelled **B0**, and the returned method result is scalar. If instance-level predictions are needed, build and audit an independent instance-refinement stage.
5. CountGD official baseline two-pass selector and V7 negative branches are distinct operations; the latter use the original notebook's `test_dataset.py` `_predict` path. Negative branches and tile calls must be independently verified on the actual CUDA runtime before giving research guarantees.
6. Qwen generation is real only when pinned weights and runtime load. Errors never silently return a historical answer. `qwen_calls` counts generation requests, but `token_generated` is `null` until exact physical token instrumentation is implemented.
7. The multi-scale recovery is computationally expensive (4×4 + 8×8 + optional 12×12 real CountGD two-pass tile calls per triggered query); smoke-test one query before full FSC/MUCCA/LVIS.
8. `REPLAY` has CPU contract evidence; selected V4 `LIVE` GPU runs are recorded with the limitations above. The current Gradio UI deployment is unvalidated, and benchmark FINAL is **pending canonical parity + held-out evaluation**. Do not conflate these statuses.

## GitHub handoff

WS165 P0 adds opt-in `--strict-gpu-only`, full parameter/buffer/offload and actual
input/output auditing, plus a persistent UNICOUNT V2.2 lifecycle service. See
[`C2_GPU_PLACEMENT_WS165.md`](docs/c2/C2_GPU_PLACEMENT_WS165.md) and
[`C2_UNICOUNT_V22_API.md`](docs/c2/C2_UNICOUNT_V22_API.md).
Strict mode returns `BLOCKED_RESOURCE` for resource/placement failures and never
downgrades to CPU/replay. Legacy sequential mode remains available with strict
OFF. WS165 GPU acceptance and speedup remain **NOT_TESTED / NOT_MEASURED**; P1
in-memory tiling and P2 evidence sharing are not enabled.

C2 latency profiling and opt-in persistent model sessions are documented in
[`C2_LATENCY_OPTIMIZATION.md`](docs/c2/C2_LATENCY_OPTIMIZATION.md).
App/CLI default to the original sequential lifecycle; enable `--model-policy
split-resident` (T4 x2), `resident` or `auto` only after reviewing GPU placement,
memory and the matched-output benchmark. The Gradio session can reuse models
between clicks; predictions are never cached. `timings.json` records stage wall
time, cold/warm state, model loads, placement and CUDA peaks. GPU speedup versus
the reported 253 seconds is **NOT_MEASURED**. Existing scientific limitations
remain. B0>3 is explicitly `V7.5 NOT_TRIGGERED_BY_GATE`.

The review target is `main` with a **non-draft** PR from `feature/c2-v7-v75-gradio-evidence-20261209`. The PR body is `PR_C2_DEMO.md`; no force push or automatic merge is authorized. Publication is confirmed only by GitHub's actual branch/PR state. Earlier handoff reports describe their generation-time Git status.

The original V4/V5 evidence archives remain outside Git; only their supplied reports and SHA/size manifest are included. They were not supplied in this source package, so the integration does not claim an independent re-audit of those raw archives. The historical replay JSON is the explicitly provided GT-free diagnostic fixture, not a canonical benchmark result. Shared `src/countlab/`, canonical B0, notebooks, evaluator and protocol remain unchanged.
