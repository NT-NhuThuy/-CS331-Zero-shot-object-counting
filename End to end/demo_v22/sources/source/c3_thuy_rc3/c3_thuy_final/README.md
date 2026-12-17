# FQIE FINAL RC1 — C3, post-V3 integration candidate

Release: 2026-12-13. Independent of shared UNICOUNT. The existing V3 release is not modified. This source package integrates the actionable post-V3 research while retaining V3 as the explicit, validated fallback. **This is a final implementation candidate, not a validated new deployment freeze or a SOTA claim.**

## What is implemented

| Policy | Neural evidence | C3 decision |
|---|---|---|
| `v3` (default) | Original V3 detector, shared SAMTok, resident/batched CycleGRPO | Original lazy greedy complete-link |
| `global` | Same evidence actually acquired by V3, no extra model calls | Forced co-membership across all minimum explicit-SAME clique partitions |
| `wc` | Existing V3 verifier plus necessary native semantic-YES whole-instance queries | Historical RC1 geometry-budget control, confidence-ordered deletion |
| `combined` | Same as `wc`; no fourth model | Global observed-edge partition followed by geometry-budget correction |

`combined` is the new integration candidate, opt in explicitly. `global` uses the lazy-observed graph, not the historical complete pair graph; the latter is a replay reference. Unqueried edges never become SAME. The native pair budget is unchanged (4 edges); all-native merges are not supported by the inherited pair plan. The new code checks native preservation when applying the global solver.

WC is **not the Molmo3 mask-based WCIR method**. It implements the exact prior geometry-budget *control* as a live candidate and uses no tuned numerical overlap threshold. It nevertheless uses a geometry heuristic to estimate deletion cardinality, not certified physical identity; do not use it as the independent identity contribution or silently enable it when geometry heuristics are excluded. It does not treat overlap as SAME or merge candidates based on geometry. Every deletion is from a native semantic YES / whole NO stratum, never a whole YES protected or rescue representative. The number to remove is derived from the count of editable boxes with exactly one enclosing protected box or exactly one positive-area overlapping protected box. Sort editable candidates by ascending native confidence then ID, delete the first k. No GT, stored benchmark budgets, qid-specific routing, extra model, training, fine-tuning, or human annotation. V3's original threshold and candidate budgets remain.

### New exact decision-directed acquisition for WC

Let Y be retained native semantic-YES candidates. Let D contain every endpoint of a positive-area overlap between two Y candidates. Whole labels for D suffice to determine the geometry deletion budget k: vertices outside D cannot overlap any potential protected candidate. If k>0, the kth known editable candidate defines a confidence/ID cutoff. Acquire whole labels only for still-unqueried Y candidates preceding that cutoff. All other whole labels cannot change the budget or the k lowest-ranked editables. If k=0, no extra isolated-candidate questions are needed. Existing V3 required whole queries are retained; duplicate prompts share exact answers. The final policy checks that every potential overlap endpoint and every necessary confidence-prefix answer was acquired. This is conditional decision parity with the eager geometry-budget rule when identical prompts return identical answers, not a guarantee of identical GPU numerical outputs or lower wall-clock latency. This applies V4's decision-directed evidence idea on top of V3 batching instead of using the slower V4 serial worker. Worst-case may need another batched generation wave.

## What is not included in live inference

- Molmo3 mask grounding: the historical mask-derived budget had the strongest replay result but the four-model RC1/RC2 deployment did not meet memory constraints. No precomputed mask/budget substitution.
- Pseudo-exemplar routing, decoder-attention interventions, cross-exemplar consistency: research findings only; no universal improved policy demonstrated. Keep original CountGD++ pseudo3 unchanged.
- V4 SAFE serial execution: fewer calls than historical eager schedule, but slower than V3 in the reported small warm benchmark. Retain V3 batching.

## Validate on the server

The installer builds a new directory from the exact frozen V3 core. The complete ZIP also includes the same package. Use the already existing detector/verifier environments and asset locks; do not install new models. From the directory containing `c3_thuy_final/`:

```bash
P=/mlcv1/WorkingSpace/Personal/core_baotg/thuy
PY="$P/DIFFUSION_STATE/.venv/bin/python"
export FQIE_VERIFIER_PYTHONPATH="$P/UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_RUNTIME_DEPS"
export PYTHONDONTWRITEBYTECODE=1
(cd c3_thuy_final && sha256sum -c RELEASE_SHA256SUMS --quiet)
(cd c3_thuy_final/core && CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s tests -v)
CUDA_VISIBLE_DEVICES='' "$PY" -B -m unittest discover -s c3_thuy_final/tests -v
CUDA_VISIBLE_DEVICES='' "$PY" -B -m c3_thuy_final.replay --root "$P" --out "$P/FQIE/research/FINAL_RC1_REPLAY"
```

Replay locks historical Q1 MUCCA510 and LVIS128 plans, reconstructs the original lazy controller from recorded answers, seals outputs before opening GT, verifies previous F1/F3/global-full reference metrics, and compares new policies against F3 with clustered CIs. It explicitly checks conditional lazy vs eager WC budget and removed-ID parity. The synthetic prompt IDs used in replay do not reproduce real token reuse or measure generation latency. The geometry policy is evaluated across all queries, not just the previous 16 exposed intervention cases; the historical WCIR result is **not** an expected parity assertion for it. Do not tune on this replay. `QUALITY_SCREEN` is a preliminary historical screen: MUCCA IE must improve and MAE not worsen, LVIS IE50/75 and MAE must not worsen. It is not a held-out generalization test. If no candidate passes, retain V3. Do not integrate the optional geometry mode if the no-geometry-heuristic research constraint is strict.

Only after the screen, run a matched live latency check with the chosen eligible candidate and V3, using a fresh output directory. Use GNU screen for the GPU benchmark. Existing historical qids are cost-screen cases, not a representative latency distribution. Sessions run sequentially, each reruns detector/encoder/verifier. No fourth resident model. No automatic fallbacks or hidden GPU/precision changes. The benchmark records actual warm host wall time, count, model calls, and matched detector pool, and gates on both median and mean not exceeding V3. This is a small latency screen, not an SLA; fresh full-cohort accuracy is still required for a new deployment claim.

```bash
screen -S fqie_final_live
# Inside screen, cd to the directory containing c3_thuy_final
P=/mlcv1/WorkingSpace/Personal/core_baotg/thuy
PY="$P/DIFFUSION_STATE/.venv/bin/python"
export FQIE_VERIFIER_PYTHONPATH="$P/UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_RUNTIME_DEPS"
"$PY" -B -u -m c3_thuy_final.benchmark_final \
 --root "$P" --config "$P/FQIE/research/FQIE_V3_COHORT_EVAL/mucca/local.json" \
 --out "$P/FQIE/research/FINAL_RC1_LIVE_$(date -u +%Y%m%dT%H%M%SZ)" \
 --policy combined
```

Change `combined` only to a policy which passes the replay screen and research constraints. `global` needs no extra model sequences; its observed-edge live performance is not established by the full-graph historical replay.

## API

```python
from c3_thuy_final import PersistentFQIE
with PersistentFQIE(config, work_root, policy='combined') as svc:
    svc.start(warmup_image, warmup_query)
    result = svc.predict(image_path, category)
```

One persistent session per GPU, no per-click startup. `policy='v3'` is default and preserves the V3 decision path. `instances`, `groups`, `count` are final. `retained_native`, `admitted_rescue`, and `raw_evidence` remain pre-C3 provenance. `c3_final` records base representatives/groups, global components, geometry budget, removed IDs and unqueried labels. `request_wall_seconds` includes worker execution and result reading; the benchmark also records host wall including snapshot and writes. Input coordinates unchanged. Old source/documents in `README_V3_ARCHIVE.md`, `docs/`, `core/README.md`, `evaluation/` are historical and not new FINAL metrics. Model weights, images, private Q1 plan/GT, and external libraries are not shipped.
