## Summary

C2 currently reloads CountGD/Qwen between stages and requests. Add stage wall
profiling, pinned HF cache lookup, a locked app-lifetime model session and
opt-in verified resident/split-GPU placement. The default remains sequential
until GPU equivalence is measured. PNG tiles, two-pass detector, prompts,
thresholds, FP32/FP16 settings, routes and Qwen recovery gates are unchanged.

## Validation

- `python -m compileall -q c2_demo`: PASS.
- `PYTHONPATH=src:. python -m pytest -q tests/test_c2_demo.py tests/test_c2_speedup.py`:
  **38 PASS** (5 existing + 33 new CPU cases).
- Benchmark plan-only: PASS, 1 cold + 3 warm per arm, no GPU inference.
- `git diff --check`: PASS.
- Synthetic sequential/resident outputs match; helper AST regression locks pass.
  These checks are CPU software evidence, not GPU numerical parity.

## Benchmark and limitations

**GPU before/after and speedup: NOT_MEASURED.** The teammate's 253-second
image/query, runtime, mode, config and revision are unavailable. The local 8 GiB
laptop/old PrACo runtime lacks a runnable pinned Qwen3-VL environment. No model
download, dependency upgrade or precision change was performed.

The supplied live-only benchmark uses separate processes, create-only output,
input/source locks, 1 cold + >=3 warm per policy, stage medians, explicit
fallback/placement/VRAM, and exact scientific/raw-output comparison. Differences
or incomplete evidence reject speedup. Promotion of resident policy is HOLD.

V4 GPU execution does not certify canonical B0 parity (1458 live 13 vs canonical
12). V5's 179 is diagnostic only, never an official prediction/GT/MAE. Historical
MAE 14.3051 remains exploratory (102/1301 baseline-count mismatches). No replay
substitutes for live inference; no scientific success is inferred from speed.

## Review needed

Review lifecycle/locking, release on errors, immutable HF pin, admission fallback,
runtime-flag drift checks and strict comparator. Then run the documented matched
GPU benchmark on the prepared deployment before enabling a resident default.
See `docs/c2/C2_LATENCY_OPTIMIZATION.md` for exact commands, resource caveats and
stage table. Scope is C2 only; shared adapter/protocol/notebooks/B0/GT untouched.
