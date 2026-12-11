# C2 P0 — WS165 GPU placement (2026-12-11)

**Software contract: PASS (82 CPU/HTTP tests). WS165 GPU: NOT_TESTED.**
No WS165 connection, approved GPU slot, exact image/config/Qwen revision, or raw
matched-run artifacts were supplied. No GPU inference, model download or model
runtime upgrade was performed. A resource failure is reported as
`BLOCKED_RESOURCE` only after an actual probe/load fails; missing access is not
a fabricated measurement of insufficient VRAM.

## Evidence received

`C2_WS165_CODEX_HANDOFF_20261211.zip` SHA256:
`14b9a7cf15b5d2281cc30850ead03c88bba6d57efc9d3a3e89cfb9aea3ba6ef1`.
It contains two Markdown documents and **no raw GPU logs, model assets, image,
config, or BERT bridge**. Task document SHA256:
`2758f30a02f50d253f4df82780cfc248044a0b0fbcc424904123c27d3dfbdb44`.

The lead reports keyboard keys: B0=3, V7=1, V7.5/final=177, recovery accepted,
448 detector forwards and five exact-matching scientific JSON artifacts.
Reported Qwen placement: 12/36 language layers GPU, 24/36 CPU. These are
**attributed feedback**, not independently reproduced outputs of this commit.
296.29s and 799.78s had different GPU contention; no ratio or regression claim is
valid. 253s also lacks a reproducible deployment identity. V5's 179 remains
diagnostic only. Canonical B0 parity is `NOT_CANONICAL_B0_PARITY_CERTIFIED`.

## Implementation and strictness

`gpu_audit.py` observes PyTorch total/free/used VRAM, allocator memory, visible
device mapping, model/device name/UUID, Torch/CUDA versions and timestamps.
Optional nvidia-smi records only UUID/PID/compute memory and driver versions,
never process arguments, environment or tokens. Missing tooling or UUID mapping
is UNKNOWN, never exclusive. `NO_COMPETING_COMPUTE_PROCESS_OBSERVED` is a sample,
not a guarantee of exclusive GPU access or identical utilization/clocks.

Placement checks enumerate **named parameters and buffers**, device map, module
counts, language layers and nested Accelerate offload hooks. No first-parameter
shortcut. Qwen generation wrappers record token/image tensor devices, embedding
placement and output tensor devices without moving tensors or editing arguments.
CountGD forward hooks observe actual NestedTensor inputs/outputs. All wrappers
are removed on unload. They retain no tensor values and do not cache predictions.
Root-config attention implementation is recorded; no attention selection is
changed. Unknown attention details remain unknown.

`--strict-gpu-only` is opt-in. Sequential Qwen then loads explicitly on cuda:0,
instead of allowing `device_map=auto` offload. Split-resident Qwen is cuda:1;
CountGD is cuda:0. CPU/disk/meta, wrong GPU/buffer/input/output, missing actual
I/O proof, unavailable resource information or CUDA OOM blocks execution. There
is no CPU fallback, automatic policy downgrade, retry, replay, precision change
or quantization in strict mode. Partial evidence plus FAILED.json is preserved;
count is null in a failed API response. Resource cleanup attempts all models,
invalidates the session and records release memory. Cleanup failures stay errors.

With strict OFF, legacy sequential Qwen auto placement is preserved and actual
offload/unknown placement produces a warning. Non-strict resident preload can
still fall back **before inference**, as in the reference commit. Do not confuse
that compatibility behavior with the new strict path.

`model_gpu_only_verified` proves model placement only. A prediction's
`gpu_only_verified` additionally requires both verified input and output records
for every model actually called. Startup does not generate tokens or detector
predictions and cannot certify inference. Low-overhead profiling retains these
strict checks and I/O guards even though per-stage memory/sync sampling is off.

Admission thresholds are unchanged engineering heuristics: single resident
>=20 GiB free, split >=4/12 GiB, >=2 GiB remaining after preloading. They do not
prove activation capacity. A 24 GiB 3090 Ti shared with C3 may legitimately fail
admission. Request a team-approved run slot with sufficient measured headroom;
do not stop other users' processes or relax thresholds to manufacture success.

## Artifacts and profiling

Every fresh live output has `gpu_preflight.json`, `placement_trace.json`,
`timings.json`, the original scientific artifacts, and an ownership marker for
API runs. Failures cannot append to another process's output directory.
Full profiling snapshots before/after load, B0, sheet/discovery/router, feedback,
grids, Qwen gate and release. Resident/cached placement is rechecked. No tile,
two-pass operation, seed, gate, threshold, prompt, precision, frozen source,
checkpoint, B0 or GT is changed. Each request still revalidates CountGD assets
and notebook source; the 20.25s reported asset scan was not bypassed with a cache.

Profiler revision 2 uses participating CUDA devices, not every visible GPU.
Legacy auto placement expands that set if another GPU actually holds tensors.
`profiling_overhead_seconds`, `cuda_sync_overhead_seconds` and
`vram_sampling_overhead_seconds` are measured, not fixed constants. Raw CPU body
wall is separate from synchronized stage wall; low-overhead body times can omit
asynchronous GPU work. CUDA synchronization wait can include outstanding work
and contention, and cannot be interpreted as a subtractable constant overhead.
Inclusive nested stage times must not be summed. Final artifact serialization
is in external wall time; no constant is subtracted to advertise speed.

CPU empty-stage microbenchmark (10,000 iterations, **not GPU timing**): low
instrumentation wall 0.0174725s; full with no-op CUDA callback 0.0237699s;
bare empty loop 0.0001534s. Actual CUDA synchronization overhead is null/
NOT_MEASURED. See the machine-readable CPU microbenchmark. A separate matched
live full-vs-low run is still required on WS165.

## Compatibility and source provenance

Reference `01f8488c8eb531ee3adcef82829bb59eb231a815` is an ancestor of this branch.
At preparation time main was `f3e7607f213c1aedc6ab1fe01c31852fd88f0e1f` and did
not contain that reference. Therefore the PR into main also includes the
unmerged prerequisite profiling/session commit; it is not a full merge of P02
or another member's branch. No matching earlier perf PR was found.

The official loader `_official`, native feedback/BERT binding, shared
`src/countlab`, WS165 deployment scripts/configs, legacy notebooks, source pins,
protocols, canonical B0 and frozen artifacts are unchanged. The existing WS165
BERT bridge must remain installed by the deployment's existing bootstrap before
calling this API; the ZIP did not supply that bridge, so runtime compatibility
is **NOT_TESTED**, not certified by this source-only check. No replacement bridge
or dependency upgrade is silently installed. Notebook byte SHA guards remain:
V7 `2d66bf59ca1c42bd503aac3fd944f095af3d3c0bae0508e2fd0c7c92971c49f3`,
V7.5 `acd1bd498df4e13d0d266a865df74a2925b0560954c36df33da409e656d6bc00`.
Use pinned-byte Linux checkout; do not bypass Windows CRLF hash failures.

82 tests include all 38 earlier tests, 24/36 CPU/disk cases, buffers/nested hooks,
wrong devices, missing I/O proof, strict OOM, cleanup, lifecycle, locking, idle
release, ownership races, timeout invalidation, and real HTTP routing with fake
CPU model fixtures. Test-only optional HTTP libraries were installed under
ignored `.venv/`, not into PrACo. One Starlette httpx deprecation warning is
recorded; it is not a GPU warning or a failed test.

## Decision and next gate

**GO for source/API review; HOLD for WS165 GPU acceptance and performance.**
No fresh warm latency, <120s result, 36/36 actual WS165 placement or new exact
GPU comparison is claimed. P1 remains HOLD until P0 GPU checks and matched raw
evidence are available. PNG tiling is unchanged; batching/text-feature reuse
was not implemented. P2 is not implemented and shared-evidence fields are rejected.
See `C2_WS165_BENCHMARK_20261211.md` and `C2_UNICOUNT_V22_API.md`.

References: [PyTorch module hooks and tensor inventories](https://docs.pytorch.org/docs/2.15/generated/torch.nn.Module.html),
[FastAPI lifespan cleanup](https://fastapi.tiangolo.com/advanced/lifespan/).
These API references do not change the frozen model runtime versions.
