## Summary

Add C2 P0 GPU/offload audit, opt-in strict GPU-only fail-closed execution,
participating-device profiling and a persistent start/predict/status/close API
for UNICOUNT V2.2. Keep one ModelSession per service; add idle release, queue
locking, timeout invalidation and create-only owned evidence. Extend the existing
live benchmark to use the service with 1 cold + at least 3 warm requests per arm.

## Validation

- Compile PASS; **82 CPU/HTTP tests PASS**, including all 38 existing tests.
- One test-client httpx deprecation warning; optional HTTP dependencies isolated
  under ignored test directory. No Torch/Transformers/CUDA upgrade or model download.
- CPU empty-stage microbenchmark measured; GPU synchronization time NOT_MEASURED.
- Benchmark plan-only PASS; git diff/checks PASS.
- Strict tests cover 24/36 offload, buffers/hooks, wrong GPU/input/output,
  missing actual I/O proof, OOM/no fallback, cleanup and API lifecycle/failures.

## GPU status and research limitations

**WS165 GPU NOT_TESTED; speedup NOT_MEASURED.** No connection/approved GPU slot,
exact private input/config/revision or raw reference artifacts supplied. The ZIP
has only instructions. New GPU resource failure must be reported BLOCKED_RESOURCE,
never CPU offload/replay. No new 36/36 placement or <120s result is claimed.

Lead feedback reports keyboard keys final=177, five exact scientific artifacts,
and 24/36 Qwen layers on CPU. 296.29s versus 799.78s had different GPU contention
and is NOT_COMPARABLE. Those are attributed summaries, not this run's measurements.
Canonical B0 parity stays NOT_CANONICAL_B0_PARITY_CERTIFIED; V5=179 diagnostic only.

## Scope and integration

Reference 01f8488 is an ancestor; main did not yet include it, so this main-target
PR also carries that prerequisite profiling/session commit. No full merge of P02
or another member's work. Research source, shared adapter, existing WS165/BERT
bridge, thresholds/prompts/precision/two-pass policy, B0/GT and frozen artifacts
are untouched. The bridge must be bootstrapped unchanged by the deployment owner.

P1 tiling stays unchanged/HOLD pending P0 GPU acceptance and exact tile evidence.
P2 shared-evidence keys are rejected until a verified contract exists. No merge
or force-push. Review docs/c2/C2_GPU_PLACEMENT_WS165.md,
C2_UNICOUNT_V22_API.md and C2_WS165_BENCHMARK_20261211.md for API schema,
strictness, resource/profiling caveats and exact approved-slot benchmark commands.
