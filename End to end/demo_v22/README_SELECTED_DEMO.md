# Paired demo (GPU152)

## Runtime
The UI defaults to CountGD++ baseline + UNICOUNT V2 stable. Users can choose Thu C1, Loc C2 P0, Thuy FQIE V3, or legacy compare-all. Baseline is computed fresh once and published immediately for paired modes. Unselected methods are SKIPPED and never launched. Unspecified HTTP selection parameters retain legacy compare-all compatibility.

- Thu uses the shared baseline session and the existing standalone C1 CPU implementation.
- UNICOUNT resumes the fresh baseline session, executing the same original acquire, feedback, gate, Thu and native stages, with the existing gate-dependent early exit.
- Loc and Thuy still execute their own full locked inference protocol independently of the displayed baseline. No cross-protocol detector caching is inferred.
- Compare-all uses the original Group A + Loc + Thuy implementation. Its baseline may still be published after Group A.
- Selected jobs are separate from legacy resume scripts. Recover previous request shows stored results, but it does not resume an interrupted selected job. Submit a new request after a terminal failure.

## Experimental UNICOUNT P23
For UNICOUNT pairs only, the UI may explicitly request P23 native residency. The original P23 Engine caches SAMTok and CycleGRPO per native request/session, preserves worker checks, the original recovery path, GPU/RAM gates and the 6 GiB model / 10 GiB resident budget. It does not cache across web requests. It performs real fresh inference on the uploaded image, not replay.
It is not enabled by default and does not silently fall back. If the original solver skips native processing, the effective profile is not_used. No latency improvement is promised until measured; prior apples-only historical acceptance is not a broad benchmark.

## Test
On Linux with Python and Pillow:
```bash
python3 -B -m unittest discover -s tests -v
```
Tests use explicitly mocked GPU inference and receipts; they validate routing, request identity, failure/retry, legacy behavior, the original stage order and selection of the native runner. They do not test actual model outputs, native model residency, arbitrary GPU availability, or deployment on another machine.

## Real GPU acceptance
On the authorized GPU152 deployment, stop the web server and confirm no request or benchmark holds the comparison and GPU locks before installing a reviewed overlay. Restart and inspect /health (revision selected-method-v1).
1. Select Thu C1: baseline and Thu only, same input hash and session; other results SKIPPED. Verify baseline appears while Thu runs.
2. Select Loc and Thuy individually: each pair runs a fresh baseline then only selected method, with evidence saved.
3. Select UNICOUNT stable, then P23, on the same image/query with equivalent resources. Compare count, route, native action verdicts and request wall time; inspect p23_native_trace.jsonl for actual cache hits and peak memory. Include a case with recovery, a case with no native calls and, if exercised, pair identity.
4. Confirm old jobs still recover via the UI, and compare-all still works.
The GPU gate is unchanged. A busy GPU may delay the request. P6 detector profiling is not integrated. No model assets or production configs are included in this change.
