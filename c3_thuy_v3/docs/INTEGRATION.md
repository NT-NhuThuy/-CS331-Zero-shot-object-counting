# Integration contract — V3

`PersistentFQIE(config, work_root, verifier_pythonpath=None, batch_size=8)` is a host-side facade for the same three resident worker processes used in the V3 warm benchmark. The model code is unchanged. One session per allocated GPU, serial inference, single trusted local service. No public network endpoint is included. The API is not a production multi-tenant server or automatic job scheduler.

Lifecycle:
1. Construct: verify source manifest, resolve config paths (keep venv interpreter paths intact), require exact external dependency paths.
2. `start(warmup_image, warmup_query)`: starts workers, runs real detection, encoding, verification, requires nonempty planned regions and verifier calls, reports startup time. Do this before advertising readiness. Never call from each request.
3. `predict(image_path, query)`: fresh full pipeline. `ready` indicates lifecycle state, not a real-time health probe. A request/worker exception invalidates the session and closes workers; surface the error and restart explicitly. No hidden fallback to old P3, JIER, synthetic examples or cached answers. Request serialization prevents cross-image cache contamination. The caller should validate the image and category before calling; invalid inputs can close the session too.
4. `close()`: stop and join the child processes; safe to call again. Use a context manager for scripts or a service shutdown hook. If the host crashes externally, the supervisor should ensure worker processes are terminated. No automatic timeout for a live generation; the host must manage operational monitoring.

## Result fields

- `schema = fqie-v3-live-v1`, `method = fqie`, `arm = batched`, `origin = fresh-neural-inference`.
- `count` = number of representative `instances`; each has `id`, `box` (xyxy in original-image coordinates), confidence, role. `pool`: all canonical native and bounded rescue candidates returned by the frozen proposal stage. `native_count`: native subset size.
- `groups`, `retained_native`, `admitted_rescue`, `raw_evidence`, `generated`: raw decision and inference audit. Optimized path does not acquire logically unnecessary answers; absence of evidence is not a negative judgment.
- `generation.calls`: independent sequences actually executed; `generation.generate_invocations`: actual calls to native generate, including batches and serial pairs. `batch_sizes`, `vision`, `processor`, decoder counts, profile records.
- `query`, `image_sha256`, `work_dir`, `warmup`, `batch_size`, `stages`, `encode_profile`, `verify_profile`, `request_wall_seconds`. The latter is stage execution + result reading, not queue wait, upload, host snapshot, rendering or network time. `startup_wall_seconds` returned by `start` is additionally saved in `startup_profile.json`. `live_result.json` stores stage trace and output. Input snapshot and job config are local private files.

Empty pool / zero count are valid predictions after startup. Warmup must exercise both encoder and verifier. Draw the `box` values directly without rescaling the uploaded image; if resizing for display, transform coordinates only for display. Do not invoke the old `scripts/infer.py` on each Predict: it is the preserved legacy cold CLI, not the optimized persistent entrypoint. Do not feed the V3 result into the old replay function without adapting schema and evidence semantics. JIER/P4 and AETV are separate protocols, not selectable in this API.

## Acceptance / remaining work

The original V3 core passed a GPU matched stress test and LVIS128 cohort, but this new facade was tested only with mocked workers plus source-integrity checks. Actual host-to-GPU service wiring and teammate's app remain unverified. The exact demo image formerly reported as 8m10s was not re-benchmarked. GPU memory available to teammate may differ. No latency SLA. If integration fails, keep this source and report the actual traceback; don't alter the method budgets to make a demo faster. Running the optional live smoke should be done after the current evaluation frees the GPU.
