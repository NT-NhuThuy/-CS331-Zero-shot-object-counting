# C2 persistent inference API for Thư / UNICOUNT V2.2

P0 software contracts pass CPU/HTTP tests; WS165 GPU remains NOT_TESTED.
Start the existing WS165 BERT/bootstrap bridge first, unchanged. Do not install
a new model runtime, rewrite hashes or change scientific flags to make start pass.

## Python integration (no web dependency required)

Create exactly one owner per worker process; keep it for subsequent requests.
The following variables are existing deployment paths/config, not supplied assets:

```python
from pathlib import Path
from c2_demo.service import C2InferenceService, ServiceConfig

# Run the deployment's EXISTING BERT bridge/bootstrap before creating the owner.
service = C2InferenceService(ServiceConfig(
    source_repo=Path(C2_SOURCE_REPO),
    official_config=Path(C2_LOCKED_OFFICIAL_CONFIG),
    qwen_revision=C2_IMMUTABLE_QWEN_COMMIT,
    runs_root=Path(C2_NEW_RUNS_ROOT),
    input_root=Path(C2_REVIEWED_GT_FREE_IMAGES),
    policy="resident",          # >=20 GiB free admission; not proof of fit
    strict_gpu_only=True,       # blocks CPU/disk/offload/OOM; no downgrade
    profiling_mode="full",
    cache_dir=Path(C2_EXISTING_HF_CACHE),
    offline=True,
    idle_timeout=300, request_timeout=3600, queue_timeout=0,
))
start = service.start()         # only after the team approves the GPU slot
if start["status"] != "READY":
    raise RuntimeError(start)  # inspect BLOCKED_RESOURCE/FAILED evidence

result = service.predict({
    "run_id": "unicount_v22_unique_001",
    "image_path": C2_GT_FREE_IMAGE,
    "query": C2_EXACT_QUERY,    # bytes preserved; no strip/normalization
    "query_id": C2_QUERY_ID,
    "mode": "full-live",
})
state = service.status()
service.release()              # alias for close(); release before C3 needs GPU
```

`start` validates and preloads without predicting. Resident models stay cached;
start repeated in READY is idempotent. Sequential start validates/loads/releases
each model in original order; it cannot promise persistent model hits. Predict
never constructs a new session or returns a cached prediction. Every request
still validates asset/source locks; changing config/revision invalidates the
cache. `close` is idempotent, removes hooks, releases models/cache and records
before/after memory. Idle release waits until no request is active. After close,
idle release or failure, call start again; predict does not restart silently.

## Optional HTTP transport

`create_app(service)` can be embedded in the existing web process/framework.
When a standalone transport is needed, optional tested versions are recorded in
`c2_demo/requirements-service.txt` (FastAPI 0.167.0, uvicorn 0.56.0; httpx 0.29.0
is test-only). They were tested in a separate CPU dependency directory. **Do not
automatically upgrade the shared WS165 model environment to these versions.**
Reuse the existing web framework/Python API or review dependency compatibility
first. No Torch/Transformers/CUDA requirements are changed by this work.

An operator-owned private JSON can contain the `ServiceConfig` fields above.
Paths must be actual existing WS165 assets, the Qwen revision must be full
40-hex, input_root must be a reviewed GT-free directory. The file stays outside
Git; the API does not accept config/checkpoint/source overrides per prediction.

```bash
PYTHONPATH=src:. python -m c2_demo.service --config "$C2_SERVICE_CONFIG" --port 8072
# Binds 127.0.0.1 only, one worker, does not preload until /start.
curl -X POST http://127.0.0.1:8072/start
curl http://127.0.0.1:8072/status
curl -X POST http://127.0.0.1:8072/predict -H 'Content-Type: application/json' \
  --data-binary @"$C2_GT_FREE_REQUEST_JSON"
curl -X POST http://127.0.0.1:8072/release
```

The operator must run the existing WS165 bridge/bootstrap in the same process
when it uses import-time patches (embed `create_app` from that bootstrap rather
than substituting a plain standalone launch). No new bridge was supplied or
implemented. HTTP is intended for the local UNICOUNT caller; use the project's
existing authenticated proxy for remote access. Do not expose an unauthenticated
path-reading service publicly or start multiple GPU worker processes.

| Endpoint | Semantics |
| --- | --- |
| POST /start | Validate/preload once; READY idempotent; not a GPU inference certificate |
| POST /predict | New live run, single active request, fresh create-only artifacts |
| GET /status | State, active run, placement scope, load/hit totals, startup/release evidence |
| POST /close or /release | Release when idle, BUSY while inference is running |

Request keys: optional unique `run_id`, required `image_path`, `query`, `query_id`,
optional mode (`full-live` default or `frozen-b0`). Frozen mode requires the
configured existing B0 directory and preserves original exact input checks.
Paths are resolved within input_root, including symlink resolution. GT keys,
replay mode, fresh_baseline, fresh_tile_evidence and unknown keys are rejected.
P2 sharing is not enabled. Exact query text is passed unchanged.

A completed response contains `run_id`, `status=COMPLETED_LIVE`, `count`,
`baseline_count`, `v7_count`, `v75_count`, `recovery_accepted`, `detector_forwards`,
`qwen_calls`, `elapsed_seconds`, `effective_policy`, `strict_gpu_only`,
`gpu_only_verified`, `io_models_observed`, `io_verification`, `evidence_dir`,
per-request `model_loads`/`model_cache_hits`, V7.5 execution status and
`canonical_parity=NOT_CANONICAL_B0_PARITY_CERTIFIED`. Status load/hit counters are
service lifetime totals. Forwards sum baseline + native feedback + tile passes;
do not confuse the reported 448 tile forwards with an independently measured
all-stage total. A skipped V7.5 gate stays NOT_TRIGGERED_BY_GATE.

GPU-only prediction proof requires actual input and output tensor observations;
model placement alone is a separate proof. Startup has no generation proof.
Artifacts include gpu_preflight, placement_trace, timings, raw scientific
stage1–stage4, tiles when eligible, prediction and provenance. Error responses
have null count, no fabricated prediction, and a resource/failure status. See
`C2_V22_RESPONSE_SCHEMA_EXAMPLE.json` (schema example only, not GPU evidence).

## Queue, deadlines, idempotency and teardown

One lock protects start/predict/close; zero queue_timeout returns BUSY immediately.
Positive queue_timeout bounds queue waiting, not CUDA duration. Duplicate run_id
is CONFLICT and never returns the previous count. Validation failures do not
consume a scientific run or invoke models. A prediction directory owned by
another process is never modified on a creation race.

request_timeout is **soft**: execution is allowed to return, then an exceeded
deadline invalidates the result/session and writes FAILED.json alongside any
completed/partial artifacts. This does not kill a CUDA kernel. HTTP disconnect
does not cancel inference. Do not release or reuse the model while a request is
active. For a hard wall deadline use an external supervised worker process
(benchmark already uses subprocess timeouts); terminate/reap the worker/process
tree and verify GPU resources before allowing another owner. Driver cleanup
need not be instantaneous. Never retry as CPU/replay, or label retained timed-out
prediction.json as valid: FAILED.json makes the comparator reject it.

HTTP status: BUSY/NOT_READY/CONFLICT 409, invalid request 422, resource blocked
503, soft deadline 504, other inference failure 500. Failed sessions require
explicit restart. Shutdown waits for in-flight inference and removes resources.

The process-local locks **do not reserve the GPU against C3 or another OS
process**. Until a joint lease contract is adopted by all owners, the integration
owner must allocate serialized GPU slots and call release before handoff. No
cross-process coordination equivalence is claimed. Do not interpret a sampled
process inventory as ownership. The service never kills competing processes.
