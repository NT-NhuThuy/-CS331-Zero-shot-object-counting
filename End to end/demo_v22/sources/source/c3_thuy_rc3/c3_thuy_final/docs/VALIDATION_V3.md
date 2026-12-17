# Validation snapshot — 2026-12-10 (pre-MUCCA completion)

All numbers below are transcribed or calculated from user-provided server logs, not from a new GPU run in the packaging environment. The authoritative raw predictions and reports remain on the research server. Three stress queries are not a representative benchmark; LVIS128 and MUCCA510 are exposed cohorts.

## LVIS128 fresh encoder + verifier

Scope `EXPOSED_FIXED_DETECTOR_POOL_FRESH_SHARED_ENCODER_AND_VERIFIER_QUALITY_NOT_END_TO_END_LATENCY`. GT used only in eval. 64 present + 64 absent. 128/128 flags equal: SAMTok tokens, acquired unary and pair states, admission, groups, final instances, count; no nonparity QIDs. The original detector pool is locked and reused; SAMTok and verifier run fresh. All values exactly equal for historical P3 and V3:

| Metric | P3 | V3 |
|---|---:|---:|
| MAE | 0.6484375 | 0.6484375 |
| RMSE | 1.221551267855754 | 1.221551267855754 |
| Exact count | 0.609375 | 0.609375 |
| Bias | -0.2421875 | -0.2421875 |
| Count / GT | 117 / 148 | 117 / 148 |
| IoU50 TP / FP / FN | 74 / 43 / 74 | 74 / 43 / 74 |
| IoU50 IE / F1 | 117 / 0.5584905660 | 117 / 0.5584905660 |
| IoU75 TP / FP / FN | 56 / 61 / 92 | 56 / 61 / 92 |
| IoU75 IE / F1 | 153 / 0.4226415094 | 153 / 0.4226415094 |
| Absent FPR | 0.015625 | 0.015625 |
| Absent MAE | 0.03125 | 0.03125 |
| Present false zero | 0.359375 | 0.359375 |

Historical VLM sequences: 998. Fresh V3: 608 (expected D4 calls = 608, -39.078%). Actual generation invocations: 465 (-53.407% vs historical serial invocation count). Encode+verify wall including startup 897.023967728 s. Not end-to-end latency. These values establish parity, not new quality improvement over P3. LVIS still has one false-positive absent query and substantial present false zeros.

Receipts reported by server:
- Plan SHA256 `9545b3979f3b4485442309c4fc21008baeb96f9d6d16205101a648e9187f0115`
- Predictions SHA256 `33383f7f42fd44a418e9fb93a4ec29f30360a69353d33f450ebed467f8f671e6`
- `V3_COHORT_COMPLETE 954ad959f6ba02ef3c6ac885f6b0856b1c5dfae0c3b4df95d8d499c03875586a`

## V3 full-pipeline matched warm benchmark

`warm_20261210T060246Z`, RTX 3090 Ti, torch 2.11.0+cu128, Transformers 5.16.1. Both arms resident, both rerun all stages per request. Two alternating-order repeats per selected query; GT blind. Original vs batched median seconds (per query):

| QID | Candidates | Original | V3 | Ratio |
|---|---:|---:|---:|---:|
| mucca_00449 | 2 | 16.8373 | 9.0423 | 1.8620 |
| mucca_00194 | 62 | 151.5823 | 26.2796 | 5.7681 |
| mucca_00023 | 4 | 21.7162 | 16.8736 | 1.2870 |

Totals 380.2714747433 vs 104.3909574291 s, 3.6428x (72.55% reduction). 6/6 decision parity including exact generated suffix tokens on common prompts. Identity stress compares 36 option logits per repeat, max absolute delta 0.25, same states/instances. Not bitwise logit equality. Cold startup 657.5515865004 s (separate). Stage VRAM values in logs are per process, not combined application peak. No claim that demo's original 8m10s runtime becomes a particular latency. `WARM_COMPLETE 29dcc122a5893a5a363a730a40d8c1e28504a9c898af27360ee76e529c37f4b9`.

## Matched V2 serial vs V3 batch verifier

Fixed candidate pool/tokens, mucca_00194, 2 counterbalanced repeats. 120 sequences both, 120 -> 17 generate invocations. Median verifier request 104.7700223699 -> 18.1199120246 s (5.7820x); prompt/answer multiset, decisions and instances match 2/2. `BATCH_COMPLETE 1416e3477d5fb761390018463b47387a96cbf84fc441e706e146089e6a9ae1c5`.

## Pending and limitations

- Full MUCCA510 fresh V3 cohort: pending. P3 historical MAE 8.5176471, RMSE 25.6114252, IE 6340 are not yet V3 numbers. Point-in-box protocol is custom, not official PrACo++ reproduction.
- Full JIER/P4 batched quality and FSC AETV are not tested. No claim of equivalence for those protocols.
- Local release tests use CPU or fake workers; no GPU test of the new host facade, no actual Gradio integration, no actual demo image re-benchmark.
- Caching/batching are engineering techniques, not independently novel algorithms. No held-out generalization or SOTA claim. Keep existing method provenance and negative research findings.

## Source

Original V3 `core/SHA256SUMS` SHA256 `3891bf3a894fa598bce3ecd8814b505eb19ed4c5c4037372677d4d98cf2ecf12`. Original evaluator preserved in `evaluation/`. Raw server reports and external assets are not included. See `docs/RELEASE_TESTS.txt` for actual packaging test output.
