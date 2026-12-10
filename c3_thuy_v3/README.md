# FQIE V3 — Efficient Shared-Evidence Reasoning

**C3 — independent method handoff, 2026-12-10. Release candidate for integration.**

This directory adds an isolated optimized FQIE/P3 implementation to the existing group repository. It does not replace C1, C2, the existing `c3_thuy` directory, JIER/P4, or the group's integrated UNICOUNT pipeline. The `core/` directory is the exact source of `FQIE_SHARED_REASONING_V3.zip` evaluated on GPU; its original SHA256SUMS is preserved byte-for-byte. Older status statements in `core/README.md` and the historical method documents describe their original release dates. This README and `docs/VALIDATION_V3.md` give the current release status.

## What changed

- Persistent CountGD++, SAMTok, and CycleGRPO workers; known asset checks and model loading once per session.
- Shared SAMTok image features, original per-region tokenization (rectangle prompts, not physical object identity labels).
- Reuse exact visual-prefix KV-cache within the current query; independent prompt suffixes and answers.
- D4 decision-directed acquisition skips only evidence that cannot affect the original policy decision.
- Two-wave batched unary reasoning: semantic questions, then necessary whole-instance questions. Same prompts, checkpoint, resolution and output lengths. Batch size 8 schedules all questions, never truncates candidates.
- Original pairwise rotations and complete-link reconciliation preserved. Pair reasoning remains serial. Historical P3 proposal budgets (two rescue candidates, four planned pair edges) are unchanged; no new limits or training.

## Current results

LVIS128: fresh shared encoder and verifier on locked detector pools, all seven parity flags equal on 128/128 queries, no changed predictions. MAE 0.6484375, RMSE 1.2215512679, IE50 117, IE75 153, absent FPR 1.5625%, unchanged from P3. Historical generation sequences 998 -> 608; 465 calls to generate with batching. Encode/verify wall including startup 897.02 s, not a full end-to-end measurement.

Matched fresh warm full-pipeline stress benchmark: 3 selected MUCCA queries x 2 repeats, 6/6 parity; 380.27 -> 104.39 s total (3.64x, -72.55%). Dense 62-candidate case: 151.58 -> 26.28 s median (5.77x). Separate matched fixed-pool verifier pilot: 104.77 -> 18.12 s (5.78x), 120 -> 17 generate invocations while retaining 120 sequences. Cold startup 657.55 s in the stress benchmark; do not report cold vs warm as matched speedup.

**MUCCA510 full-cohort V3 evaluation is pending as of this handoff.** P3 historical numbers are not V3 results. JIER/P4 is not supported by the batched integration API. No independent held-out generalization or SOTA claim. Numerical option logits can differ even when decisions match; observed maximum absolute difference 0.25 in the identity stress test. See [validation](docs/VALIDATION_V3.md).

## Layout

- `core/fqie/`: exact model and method source, unchanged from GPU-tested V3.
- `core/warm_benchmark.py`, `core/batch_probe.py`, `core/benchmark.py`: matched benchmarks.
- `session.py`: new standalone host API; no import of the old `fqie` namespace in the host process. Dedicated child interpreters use `core/`.
- `smoke.py`: optional live startup + repeated inference CLI using the new API.
- `evaluation/FQIE_V3_COHORT_EVAL/`: original evaluation utility preserved, requires historical server layout and external artifacts (see below).
- `tests/`: mocked lifecycle/integration tests. `core/tests/`: original 38 tests. `docs/`: validation and integration notes.

## Install / server configuration

Use the existing exact GPU environments. No model weights, external model source, datasets or private runtime artifacts are included. Detector and verifier use separate Python environments; the host API requires only Python 3.10+ standard library. The existing detector/verifier requirements files are version hints, not complete installation locks. Do not blindly reinstall packages, disable checks or substitute checkpoints. Verifier was tested with torch 2.11.0+cu128, Transformers 5.16.1, RTX 3090 Ti. See `core/configs/assets.lock.json` and [third-party notices](docs/THIRD_PARTY.md).

From the repository root on the research server:

```bash
P=/mlcv1/WorkingSpace/Personal/core_baotg/thuy
PY="$P/DIFFUSION_STATE/.venv/bin/python"
B="$P/UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS"
# Run from the Git repository root, with c3_thuy_v3/ present.
export FQIE_VERIFIER_PYTHONPATH="$B/FQIEPP_RUNTIME_DEPS"
export PYTHONDONTWRITEBYTECODE=1
"$PY" -B c3_thuy_v3/core/scripts/configure_server.py --root "$P" \
  --output c3_thuy_v3/core/configs/local.json
# Existing config is not overwritten. For relocated assets use local.example.json.
(cd c3_thuy_v3/core && sha256sum -c SHA256SUMS)
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s c3_thuy_v3/tests -v
(cd c3_thuy_v3/core && CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s tests -v)
```

Use one allocated visible GPU, do not override scheduler allocation or kill other users' processes. The three resident models need sufficient combined VRAM. The API does not select a GPU, change precision or shrink the candidate pool on OOM. Do not run integration smoke simultaneously with an active cohort evaluation on the same GPU unless resources are explicitly available.

## Integration (important)

Instantiate **once** per GPU worker/service, **before** Gradio launches or accepts requests. Warmup must be a real local image and category known to produce a nonempty planned candidate pool; startup fails explicitly otherwise. Keep the object alive across Predict clicks. Do not launch a new Python script or create a session per request. The host receives an explicit new result schema, `fqie-v3-live-v1`; it is not a drop-in replacement for the old demo replay schema. The teammate must map the returned fields to the existing UI. No Gradio or group source is overwritten in this package.

```python
from c3_thuy_v3 import PersistentFQIE

# At server startup, not inside a Gradio callback:
engine = PersistentFQIE(
    "c3_thuy_v3/core/configs/local.json",
    "c3_thuy_v3/workdirs",
    batch_size=8,
)
startup = engine.start("/path/to/warmup.jpg", "apple")  # replace with real image/query

# Inside the prediction callback (use the original uploaded file path):
def predict(image_path, query):
    result = engine.predict(image_path, query)
    return result["count"], [c["box"] for c in result["instances"]]

# During app shutdown, call engine.close().
```

`FQIE_VERIFIER_PYTHONPATH` must point to the exact verifier dependency directory (or pass `verifier_pythonpath=`). Concurrent host calls are serialized; each request gets a distinct work directory, a byte-for-byte snapshot of the uploaded image, fresh detector/SAMTok/verifier execution and a separate raw evidence record. No cross-request answers or image caches. Keep workdirs private and prune them according to local retention policy after export. See [API contract and caveats](docs/INTEGRATION.md).

Optional GPU smoke (not required to copy the source to Git):

```bash
"$PY" -B -m c3_thuy_v3.smoke --config c3_thuy_v3/core/configs/local.json \
  --work-root c3_thuy_v3/workdirs --image /actual/image.jpg --query 'apple' --repeats 2
```

This loads all models once and runs two fresh warm requests. Use a separate known-nonempty `--warmup-image` and `--warmup-query` if the test query could produce an empty pool. It is not a benchmark of generalization.

## Reproducing evaluation

For the existing server, use the original `FQIE_SHARED_REASONING_V3` and `FQIE_V3_COHORT_EVAL` directories alongside `FQIE/` and `P5_ACTION_AUDIT_V1/`. The evaluator checks exact manifest/source hashes and archived artifacts; it intentionally does not auto-discover relocated paths inside this Git package. If rebuilding the research layout, copy `core/` as `FQIE_SHARED_REASONING_V3/` and `evaluation/FQIE_V3_COHORT_EVAL/` as `FQIE_V3_COHORT_EVAL/` only if those target paths do not exist. Do not overwrite an active run. Historical inputs are not distributed here. See the original evaluator README.

## Git and release boundaries

Copy **only** `c3_thuy_v3/` to the group repository root; stage only that folder. Keep old `c3_thuy/` intact. Use a separate feature branch and review before merge. Do not commit local config, raw workdirs, images, logs, datasets, weights, environments or private checkpoint files. `.gitattributes` prevents line-ending conversion for the original sealed sources. Confirm shared/upstream code redistribution permission before pushing to a public repository. No license is invented here. The new session API has CPU/mock tests; it has not been run on the actual GPU or wired into the teammate's Gradio app yet.
