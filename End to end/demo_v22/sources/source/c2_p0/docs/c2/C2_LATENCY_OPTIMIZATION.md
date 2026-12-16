# C2 latency optimization — 2026-12-10

CPU software contracts PASS; GPU latency and numerical equivalence NOT_MEASURED.
The reported 253 seconds came from a teammate's computer. Its entrypoint,
image/query, mode, hardware, Qwen revision and config are unavailable (confirmed
by the user). It is UNKNOWN as a reproducible baseline. No measured speedup or
sub-120-second result is claimed.

## Scope and source review

Base: `main` at `f3e7607f213c1aedc6ab1fe01c31852fd88f0e1f` (merged C2 PR #20).
Branch: `perf/c2-persistent-models-demo-20261210`.
Entrypoints instrumented: `c2_demo.app`, `c2_demo.live_cli`, and `run_live`.
The actual 253-second entrypoint is unconfirmed. Other deployment wrappers must
adopt this session explicitly; they do not acquire caching automatically.

The old source can load CountGD twice and Qwen twice per recovery request, and
reload on the next click. Recovery can require 224 PNG tiles / 448 detector
forwards. Model persistence addresses loading overhead; it does not eliminate
those detector calls. The PNG path is deliberately preserved.

Changes are restricted to C2 orchestration, profiling, benchmark, tests and docs.
No shared `src/countlab/`, notebook, source hash, protocol, B0, GT, evaluator,
threshold, prompt, parser, Qwen gate, precision, quantization or dependency
version is changed. No replay substitutes for live execution; no approximate
mode is added. Detector FP32 and the original Qwen FP16 loading are retained.

## Lifecycle and admission

One `ModelSession` lives for the Gradio app lifetime. A process-wide reentrant
lock serializes live requests across sessions; Gradio queue concurrency stays 1.
Only model objects are retained. Detector run records, image tensors, nested
inputs, outputs and caption references are cleared between leases/requests.
Image/query predictions are never memoized. Source and CountGD assets are
validated on **every request**, including cache hits. Config/revision/policy/cache
identity changes invalidate model objects. Reused detector runtime flags must
match the locked flags or inference fails; placement is checked on cache reuse.

Policies:

| Policy | Admission and placement | Default/promotability |
| --- | --- | --- |
| `sequential` | Original phase order, unload between phases; Qwen `device_map=auto`; detector verified cuda:0 | App/CLI default until real GPU equality is measured |
| `resident` | GPU0 >=20 GiB free before loading; both verified cuda:0; >=2 GiB remaining after loads | Explicit, unvalidated GPU optimization |
| `split-resident` | GPU0 >=4 GiB free, GPU1 >=12 GiB free; CountGD cuda:0, Qwen cuda:1; >=2 GiB remaining on each | Explicit T4 x2 candidate, not a successful measurement |
| `auto` | Prefer eligible split placement, then single resident, otherwise sequential | Explicit opt-in; heuristics are not proof of capacity/parity |

Admission/placement failures or a genuine CUDA OOM **during preloading** clear
the models and fall back to sequential before any inference. Other load errors
(hash/dependency/source failures) propagate. OOM/errors after inference starts
invalidate the cache and fail the request; there is no silent retry, altered
precision, partial prediction or replay. Traceback-held model references are
explicitly released. Call `session.close()` to release a long-running session.
The lock covers one process only; do not start multiple Gradio workers sharing
the same GPUs. Headroom heuristics cannot guarantee inference will fit.

The Qwen HF snapshot must be an immutable 40-hex commit. Lookup tries disk first;
`--offline` fails explicitly if missing. Network download (when enabled) uses
that same revision, never `main` or `force_download`. Files are then loaded
locally. An incomplete cached snapshot fails clearly; no moving-revision repair
is attempted. Use persistent cache storage. No weights were downloaded here.
The HF commit pin trusts the existing snapshot cache; it is not an independent
per-request checksum audit of every Qwen weight shard. Prepare and protect that
cache on the benchmark machine; this run has not verified those absent assets.

## Measurement contract

Each new output directory receives `timings.json` (`C2_LATENCY_V1`), prediction
and existing stage/raw evidence, or `FAILED.json` with failed timing status.
Existing output directories are refused without writes. Timings record
cold/warm request index, model loads/hits, fallback reason, actual parameter
devices/HF device map, package versions, flags, protocol hash and GPU inventory.
GPU peaks are accumulated at stage boundaries and after each detector tile
because the unchanged official engine resets its counters per `infer()`.
No per-tile synchronization is added. Peak reserved/allocated are PyTorch
allocator metrics, not total device usage. Other processes' VRAM is not attributed
to this request. GPU metrics are NOT_MEASURED if CUDA was not used.

Stage times are inclusive, and nested load/HF intervals must not be summed.
`NOT_RUN` is explicit for skipped stages. `output_serialization` covers final
prediction/provenance writes; other stage JSON writes remain in total wall time.
`total_wall_seconds` includes validation and lock waiting, excludes the timing
file write and UI upload/render. The benchmark also measures the complete
`run_live` call externally. `prediction.elapsed_seconds` is captured before final
serialization; use benchmark external wall for comparisons.

| Stage | Before seconds | After seconds | Speedup | Changed output? |
| --- | --- | --- | --- | --- |
| Asset validation / source validation / input loading | UNKNOWN | NOT_MEASURED | NOT_MEASURED | GPU NOT_MEASURED |
| HF cache/download lookup / CountGD load / Qwen load | UNKNOWN | NOT_MEASURED | NOT_MEASURED | GPU NOT_MEASURED |
| B0 two-pass | UNKNOWN | NOT_MEASURED | NOT_MEASURED | GPU NOT_MEASURED |
| V7 sheet verification / discovery / router / feedback | UNKNOWN | NOT_MEASURED | NOT_MEASURED | GPU NOT_MEASURED |
| V7.5 grid4 / grid8 / conditional grid12 | UNKNOWN | NOT_MEASURED | NOT_MEASURED | GPU NOT_MEASURED |
| Qwen V7.5 gate / serialization / total | UNKNOWN | NOT_MEASURED | NOT_MEASURED | GPU NOT_MEASURED |

`benchmark.py` compares an instrumented sequential control against the requested
policy in separate processes: 1 cold + at least 3 warm requests **per arm**.
Both arms use the same image/query/mode/config/revision. Source/image/config
hashes are locked and checked before/after each arm and each request. CountGD
seed behavior remains inside the unchanged official adapter. No GT is read.
The control is not an execution of an old deployment and cannot reconstruct 253s.

All stage outputs, boxes/scores, raw Qwen verdicts, routes, gate, tile counts,
final count, input identities and detector raw hashes must match exactly after
excluding only elapsed/VRAM fields. Missing/failed raw artifacts reject the
comparison. A mismatch produces FAIL and no speedup claim. This exact comparison
does not relax any registered tolerance and can reject cross-device numerical
differences. Warm median requires >=3 samples; p95 requires >=20 warm samples.
Cold process start is not a fresh HF disk download; arm order/disk cache state
must be considered when interpreting cold results. GPU output equivalence is
still NOT_MEASURED here, including resident preloading's earlier model loading.

## Actual local validation

- `compileall -q c2_demo`: PASS.
- Original 5 C2 tests plus 33 new CPU cases: **38 PASS** (0.67s final run).
- Benchmark plan-only: PASS, 4 requests per arm, no GPU/model/output execution.
- `git diff --check`: PASS.
- Synthetic sequential/resident orchestration outputs match for both B0>3 and
  recovery-triggered cases, including Qwen calls and tile-forward counts.
- Baseline AST locks verify unchanged `_verify_v7`, `_tile`, `_gate_v75` after
  removing profiling-only wrappers. This is a source regression check, not GPU
  evidence. Tests also cover cache invalidation, warm asset mismatch, placement,
  pre-inference OOM, flags drift, global lock, offline pin failure, failure outputs,
  create-only output, required raw evidence and benchmark mismatch rejection.

The first test invocation encountered sandbox access errors in pytest's default
Windows temp folder. Using a fresh `--basetemp` under ignored `.venv/` resolved
the test-environment issue; no production code was changed to bypass it.

Read-only hardware inventory: RTX 5060 Laptop, 8151 MiB, driver 591.74. Existing
WSL Ubuntu 24.04 PrACo environment: torch 2.9.1+cu128, torchvision 0.24.1+cu128,
transformers 4.39.1, timm 0.9.16, huggingface-hub 0.36.2. The inspected WSL Qwen
HF cache is absent and this Transformers version predates Qwen3-VL support.
The teammate's pinned C2 config/revision/input is unavailable. No upgrade,
download, CUDA inference or benchmark was attempted. The 8 GiB laptop does not
meet resident admission; sequential may also lack sufficient Qwen inference
capacity. Availability of a GPU alone is not a runnable C2 environment.

## Reproduction on a prepared GPU machine

Run in a checkout preserving pinned notebook bytes (Windows automatic CRLF
checkout remains blocked by existing source hashes). Use the already validated
CountGD/Qwen runtime; do not upgrade versions to make the preflight pass. Set
these environment variables to existing GT-free assets, exact local locked
config and the actual 40-hex Qwen revision; no secrets belong in commands/outputs.

```bash
export PYTHONPATH=src:.
: "${C2_IMAGE:?existing GT-free image}" "${C2_QUERY:?target}"
: "${C2_QUERY_ID:?query id}" "${C2_OFFICIAL_CONFIG:?existing locked config}"
: "${C2_QWEN_REVISION:?40-hex model commit}" "${C2_HF_CACHE:?persistent HF cache}"
python -m compileall -q c2_demo
python -m pytest -q tests/test_c2_demo.py tests/test_c2_speedup.py

# Plan only, does not load models or create the output directory.
python -m c2_demo.benchmark --image "$C2_IMAGE" --query "$C2_QUERY" \
  --query-id "$C2_QUERY_ID" --official-config "$C2_OFFICIAL_CONFIG" \
  --qwen-revision "$C2_QWEN_REVISION" --mode full-live \
  --policy split-resident --hf-cache-dir "$C2_HF_CACHE" \
  --out-dir outputs/c2_benchmark_001

# Actual GPU benchmark: 8 live requests, not replay. New output path required.
# Default is offline; do not add --allow-download unless download is intended.
python -m c2_demo.benchmark --image "$C2_IMAGE" --query "$C2_QUERY" \
  --query-id "$C2_QUERY_ID" --official-config "$C2_OFFICIAL_CONFIG" \
  --qwen-revision "$C2_QWEN_REVISION" --mode full-live \
  --policy split-resident --hf-cache-dir "$C2_HF_CACHE" \
  --warm-runs 3 --timeout-seconds 3600 --out-dir outputs/c2_benchmark_001 \
  --execute-gpu

# Opt-in resident Gradio after inspecting placement, exact-output comparison,
# failure/fallback records and VRAM. The queue still runs one request at a time.
python -m c2_demo.app --repo "$PWD" --official-config "$C2_OFFICIAL_CONFIG" \
  --qwen-revision "$C2_QWEN_REVISION" --hf-cache-dir "$C2_HF_CACHE" \
  --model-policy split-resident --offline --port 7860
```

Use `resident` on eligible single-GPU machines, or `auto` for conservative
admission. A timeout/failure preserves partial evidence and rejects benchmark
success; there is no truncation of V7.5. Inspect `benchmark_result.json`, arm
logs, every `timings.json`, and actual `effective_policy` before attributing a
speedup to persistence. If B0>3, UI reports `V7.5 NOT_TRIGGERED_BY_GATE`; that is
a V7 live path, not a measured V7.5 recovery. Do not choose inputs after seeing
predictions to advertise speed or accuracy.

## Remaining research gates

V4 ran real GPU inference but B0 canonical parity is NOT_CERTIFIED (1458: live
13 versus canonical 12). V4 1456's 506.74s / 448 forwards and V4 1458's 83.27s
are separate historical Kaggle evidence, not today's 253s benchmark. V5 179 is
diagnostic only, not an official prediction, GT or MAE. Historical 14.3051 MAE
remains exploratory due 102/1301 baseline-count mismatches. Optimization does
not certify B0, historical parity or final accuracy. Promotion of resident
policy is HOLD pending actual matched-input GPU comparison and VRAM review.

Implementation references: [HF pinned snapshot disk cache](https://huggingface.co/docs/huggingface_hub/guides/download),
[Transformers local loading/device placement](https://huggingface.co/docs/transformers/main_classes/model).
