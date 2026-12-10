# FQIE_SHARED_REASONING_V1

**Method-level compute optimization, not a Gradio patch.**

This standalone package preserves the delivered `c3_thuy` CountGD++/SAMTok/CycleGRPO method, its existing proposal shortlist (2 rescue candidates / 4 planned pair edges), all native candidates, image resolution, prompt text, answer lengths, three pair rotations, six joint rotations and frozen checkpoints. No new candidate cap, confidence threshold, quantization, training, or image downsampling. This package does not modify any historical experiments, installed Transformers files, external CycleGRPO source, or teammate repository.

## Why this optimization

The delivered `region_encoder.py` invoked the SAMTok VQ forward separately for each rectangle; upstream `VQ_SAM2.forward` preprocessed the same image and ran `get_sam2_embeddings` every time. The optimized `region_shared.py` factors the frozen forward at the boundary between image features and region prompts, then invokes the exact original mask prompt encoder and RVQ for every distinct raster. The normalized box uses the inclusive pixel maxima of `torchvision.ops.masks_to_boxes`. An identical raster may share an exact token result; all candidate IDs remain present. No assumption that equal tokens imply same object.

The delivered `runtime.py` uses a separate Qwen3-VL generation for each question. The `shared` arm memoizes exact image processor/vision-forward inputs within a query. The `prefix` arm additionally reuses the common causal LM KV prefix through the original image block, rather than re-running decoder prefill on all visual tokens for every question. The first call is normal; later calls use a cropped `DynamicCache`, the full original token IDs and freshly computed full MRoPE positions. Each question suffix and generated answer is discarded from cache after its own generation. A prefix hit requires exact image tensor/grid, token prefix and multimodal positions; no cross-image cache, no answer reuse between experimental arms. This mode requires the server's Transformers 5.16.1 Qwen3-VL runtime and standard dynamic full-attention cache. The benchmark checks actual decoder prefill lengths, not just a theoretical reduction. Numerical GPU drift from changed matrix shapes is possible; strict generated-token, evidence-state, candidate and prediction parity is required before integration. No silent fallback.

The `optimized` arm combines prefix reuse with the previously validated D4 decision controller for pairwise FQIE (P3). It omits only queries that cannot change the existing policy decision. Full lazy evidence trace is deliberately not claimed identical: skipped answers are absent. For JIER/P4, `optimized` uses the same full joint policy as `prefix` (D4 is not applied to joint evidence). Stage-specific asset validation avoids hashing the same large weight files in both SAMTok and verifier subprocesses, while still checking all assets actually consumed by the complete pipeline. The original baseline is byte-identical to the delivered source; the experimental runner adds instrumentation around it.

| Arm | Region feature sharing | Image processor/vision reuse | LM prefix reuse | D4 |
|---|---|---|---|---|
| original | no | no | no | no |
| shared | yes | yes | no | no |
| prefix | yes | yes | yes | no |
| optimized | yes | yes | yes | pairwise only |

For prefix modes, vision features are actually produced only on the first generation; the prefix cache contains their causal decoder state. The image processor memo may or may not hit depending on processor internals; actual counters are reported.

## Server: CPU tests and GPU smoke

```bash
P=/mlcv1/WorkingSpace/Personal/core_baotg/thuy
PY="$P/DIFFUSION_STATE/.venv/bin/python"
cd "$P"
unzip -n FQIE_SHARED_REASONING_V1.zip
cd FQIE_SHARED_REASONING_V1
sha256sum -c SHA256SUMS
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s tests -v
nvidia-smi
"$PY" -B -u benchmark.py --root "$P" --dataset mucca --qid mucca_00449 --method fqie --arms original shared prefix optimized --output "$P/FQIE/research/SHARED_REASONING_V1/smoke_$(date -u +%Y%m%dT%H%M%SZ)"
```

`benchmark.py` automatically writes a local config from the established server paths and supplies the historical verifier dependency PYTHONPATH. No pip install or model downloads. Each arm runs fresh detector, SAMTok and CycleGRPO in separate processes; no shared GPU residency or cross-arm result cache. Use a single visible GPU. The four-arm smoke isolates image feature sharing, KV reuse and D4. This is a complete query, not a limit on candidate count. If the prefix arm fails, do not deploy or silently fall back. The independently testable `shared` arm can be benchmarked without prefix by `--arms original shared` in a new output directory.

## Cost-stress case (after smoke parity)

```bash
"$PY" -B -u benchmark.py --root "$P" --dataset mucca --qid auto --method fqie --arms original optimized --output "$P/FQIE/research/SHARED_REASONING_V1/stress_$(date -u +%Y%m%dT%H%M%SZ)"
```

`auto` picks the largest eager physical call count among the four **already locked** D4 fresh roster queries, not the most successful query. It checks the D4 replay seal and the historical public image manifest hash. No GT is used. LVIS option uses the corresponding historical manifest/experiment paths; that server adapter has not been verified here. Direct image input is preferred for the teammate's exact 8m10s case:

```bash
"$PY" -B -u benchmark.py --root "$P" --image /absolute/path/to/image.jpg --query 'actual category' --method fqie --arms original optimized --output "$P/FQIE/research/SHARED_REASONING_V1/teammate_$(date -u +%Y%m%dT%H%M%SZ)"
```

If the teammate uses P4 instead of P3, set `--method jier`. An existing relocated local config can be passed with `--config /absolute/path/local.json`.

## Output and acceptance

- `SHARED_STAGE`: actual encode/verify wall breakdown including model loading, asset validation, compute, process VRAM, actual vision/SAMTok backbone calls, decoder token lengths, VLM calls.
- `SHARED_PARITY`: pool, all region tokens, native/rescue admission, groups, representative boxes, count, raw generated tokens for common prompts and acquired evidence states. Option logits drift is also reported where recorded. Eager arms must also match all evidence states and calls. Empty input pools are legal and have no VLM computation.
- `SHARED_BENCHMARK_RESULT` / `SHARED_BENCHMARK_COMPLETE`: measured full pipeline cold-process wall time and per-stage compute speedups, parity, actual decoder prefill tokens saved, SHA256 receipt. A nonzero exit after a parity report means NOT accepted for integration. A runtime error is also not an accepted result.
- All raw evidence, tokens, detector pool, generated token IDs, timings and source locks are kept in the new output folder. The parent does not overwrite existing output folders. A failed/incomplete run is preserved for diagnosis; retry using a new output directory. Arm order is fixed for this initial benchmark; disk cache and warm-up may influence wall time. No latency or accuracy guarantee before live results. For defensible average speed, test additional predeclared queries and reverse order in a later benchmark, rather than quoting a single cold result as a cohort speedup.

## Local verification (CPU only)

31 unit tests pass, including the inherited 17 method tests, 500 randomized eager/lazy parity cases against the original solver, CPU PyTorch/torchvision rectangle tests using a fake SAM/VQ module, prefix reuse/cropping/mismatch tests with fake Qwen generation, memo mutation protection, stage asset coverage, and benchmark rejection on changed generated tokens/evidence. Original source files and D4 controller checked byte-for-byte against their archived ZIPs. The local environment has CPU torch 2.10.0 and no Transformers 5.16.1 or checkpoints; live GPU numerical parity and measured speedup are **not verified yet**. No simulated test is presented as model inference.

API reference checked: https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py and https://github.com/huggingface/transformers/blob/v5.16.1/src/transformers/generation/utils.py .

## V2 (2026-12-10): cache configuration and persistent runtime

V1 smoke on `mucca_00449`: original 966.18 s; shared 767.88 s, full prediction/token parity. Prefix aborted before generation due to `CACHE_DISABLED_IN_ORIGINAL_CONFIG`. V2 no longer assumes `GenerationConfig.use_cache is True`; it explicitly enables cache only in the prefix arm and records the original setting. No checkpoint/config file edits, no changes to policy, prompts, budgets, image sizes, or rotations. Exact generated-ID and prediction parity remain mandatory. None vs False is not established by V1 log; V2 records it. Tests use mocked cache/model on CPU, not actual neural KV cache.

`resume_verify.py --source-run <V1 smoke dir> --output <new dir>`: verifies original vs saved shared outputs; uses original detector pool and SAMTok tokens, then runs fresh shared/prefix/optimized verification with a single resident CycleGRPO. It records source hashes (the interrupted V1 run has no final benchmark seal). No re-use of generated answer receipts. Fixed pool verifier experiment, not a full-pipeline benchmark. Requires locked runtime deps PYTHONPATH as in command. On any parity error, stop; do not deploy prefix. To measure exact timing without prefix, `--arms original shared` gives a fixed-pool comparison with cold initialization reported separately.

`warm_benchmark.py --root <root> --qids mucca_00449 auto --output <new dir>`: three private serial worker processes (detector, SAMTok, CycleGRPO), keep all models resident in GPU memory, validate locked assets on first model load. No image features, outputs, or VLM answers reused across requests. Cold initialization separately reported; subsequent complete requests independently perform detection, encoding, verification and reconciliation. Compare original vs optimized, alternate order, exact output parity. GPU residency overlap may OOM on shared 24 GB GPU; fail explicitly, do not kill unrelated processes or reduce candidate scope. This is a local benchmark, not multi-user server. Restart if checkpoint/config files change; trust immutable locked assets during session. The optimized arm retains original P3 budgets, and P4/jier retains joint rotations. Warm benchmark default 2 cases, 1 paired repeat; use --repeats 2 for order counterbalancing. Do not run until fixed-pool prefix parity passes. V2 warm runtime has not been tested on real GPU.

# V3 — batched decision-directed verifier (experimental)

V2 warm benchmark on MUCCA: `mucca_00449` 19.05 -> 9.21 s;
`mucca_00194` 151.01 -> 114.09 s (62 encoded candidates, 120 independent
VLM sequences in optimized arm, 106.37 s verifier). Both had exact decision
and generated-token parity. These are server log observations, not a large
cohort speed benchmark. Cold startup 645.82 s is separate.

V3 adds `fqie/batch_reasoning.py` and `batch_probe.py`. The method processes
all the original D4 semantic requests (deduplicated by exact prompt) in wave
one, and only the whole-instance requests implied by the D4 rule in wave two.
Each unique prompt still receives its own native greedy answer with the same
8-token budget. Identical-length inputs form independent batches, so no new
input padding/truncation, query rewriting, candidate cap, or change to the
existing pair rotations/solver is introduced. A batch shares the V2 image
prefix by copying and expanding the verified DynamicCache. Each row receives
its own complete multimodal position IDs. EOS padding is trimmed per row.
The pairwise judgments remain serial with V2 prefix reuse. V3 batched mode
currently supports FQIE/P3+D4 only, not JIER/P4. Batch size (default 8) is a
GPU scheduling chunk size, NOT a limit on the number of questions or objects.
If CUDA OOM, use a smaller batch size and a new output directory. No silent
fallback or dropped items. No claimed GPU parity or speedup for V3 yet.

The runner locks input hashes, uses V2 original output as a reference, loads
the verifier once, records an explicit cold warmup, and alternates fresh
serial optimized and batched runs. It checks original parity for both and
requires exact equality of the two D4 prompt/answer multisets, all admission
and pair decisions, groups and representatives. It reports sequences and
native generate invocations separately. Native HF batch decoding can differ
numerically in low precision; failure blocks deployment, even if final count
happens to agree. CPU tests use mocked generation plus real tensors; they do
not establish real Qwen GPU behavior.

Run on server after extracting and checking SHA256SUMS:

```bash
P=/mlcv1/WorkingSpace/Personal/core_baotg/thuy
B="$P/UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS"
PY="$P/DIFFUSION_STATE/.venv/bin/python"
cd "$P/FQIE_SHARED_REASONING_V3"
export PYTHONPATH="$B/FQIEPP_RUNTIME_DEPS:$PWD"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
SRC="$P/FQIE/research/SHARED_REASONING_V2/warm_20261210T042558Z"
OUT="$P/FQIE/research/SHARED_REASONING_V3/probe_$(date -u +%Y%m%dT%H%M%SZ)"
"$PY" -B -u batch_probe.py --source-run "$SRC" --output "$OUT" \
  --qid mucca_00194 --batch-size 8 --repeats 2
```

After fresh verifier parity, full independent resident benchmark:
`warm_benchmark.py --root "$P" --dataset mucca --qids mucca_00449 auto --method fqie --optimized-arm batched --batch-size 8 --repeats 2 --output NEW_PATH`.
The original and batched arm rerun detector and encode every request. Report
cold startup separately. More queries, including acquired pairwise decisions
with valid logits, and the teammate's actual demo image are still necessary
before deployment. V2 remains the validated fallback on the two tested cases.
