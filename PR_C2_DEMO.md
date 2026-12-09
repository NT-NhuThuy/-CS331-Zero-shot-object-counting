# feat(C2): V7/V7.5 Gradio bridge — updated live GPU evidence (09/12/2026)

## Scope
- Additive C2 Gradio replay/CLI integration; preserve existing shared CountGD++ adapters and frozen B0.
- Explicitly label historical replay, frozen-B0 live inference and full-live compatibility inference.
- Keep original V7.5 recovery gate fail-closed. **Do not incorporate V5 reprompt as a silent replacement**.
- Based on `main` at `69ee422a9039978f4f0ba001654ee74072059425`; no existing shared source, B0 protocol, notebook or evaluator was modified. All C2 Python source, tests and historical replay bytes match the supplied package. README/PR text was updated for the actual repository layout and current CPU evidence.

## Verification
- [x] Fresh integration syntax check: `python -m compileall -q c2_demo` PASS.
- [x] Fresh integration CPU contract tests: **5/5 PASS in 0.27s**, Windows Python 3.12.14; no Torch, Transformers or Gradio imported. No dependencies installed or upgraded.
- [x] Supplied V4 report records CountGD++ checkpoint/BERT restore SHA checks and CUDA compatibility smoke on Kaggle T4.
- [x] Supplied V4 report records full-live `1458.jpg` completed (13; canonical B0=12); Qwen calls recorded.
- [x] Supplied V4 report records V7.5 tile path executed on `1456.jpg` (448 detector forwards; 158/183/175 tiled detections).
- [x] Supplied V5 report records Qwen-only diagnostic reprompt completed (2 Qwen calls; 5/6 YES; 179 diagnostic composed count).
- [ ] B0 full-live count/box/score parity (spot-check mismatch).
- [ ] V7.5 original-protocol recovery accepted (original panel parse FAIL).
- [ ] End-to-end Gradio deployment validated in target runtime.
- [ ] Canonical cohort FSC1301 metrics with shared evaluator.

## Scientific limitations
V5 changes the verification prompt and targets a single keyboard-key query. It is **diagnostic only**, not a valid replacement for original V7.5. Do not report 179 as ground truth, final prediction, or MAE improvement. Historical MAE 14.3051 is exploratory and non-comparable due to 102/1301 B0 mismatches. The Kaggle Python 3.13/Torch 2.11/CUDA 13.0 extension build is compatibility-only, not V14 parity certification.

## Evidence
See `docs/c2/C2_CLOSING_STATUS_20261209.md` and `docs/c2/C2_EVIDENCE_MANIFEST_20261209.json`. The original V4/V5 ZIPs are external handoff artifacts and are **not included in this source package or Git commit**; their reported GPU results were not rerun or independently re-audited during integration. No GT, dataset images, weights, tokens, `.env` or Kaggle result ZIPs are committed. The only replay data included is the explicitly supplied 1301-row GT-free historical diagnostic fixture, whose 102 B0 count mismatches were checked again.

Tests executed from the new clone with `PYTHONPATH=src:.` (platform separator on Windows):

```bash
python -m compileall -q c2_demo
python -m pytest -q tests/test_c2_demo.py
```

The pinned notebook Git blobs match the package's expected SHA256 values. A Windows CRLF-converted checkout changes working notebook hashes and will intentionally fail the live source guard; the notebook files and guards were not changed. Live deployment requires a checkout preserving those bytes and a reviewed runtime/asset lock. This PR is ready for code review, not a production-ready or parity-certified deployment. Request reviewer approval before merge; do not merge automatically.
