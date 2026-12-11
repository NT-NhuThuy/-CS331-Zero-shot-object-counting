# P0 diff review

Reference: 01f8488c8eb531ee3adcef82829bb59eb231a815.
Branch: perf/c2-ws165-gpu-placement-service-20261211; target main.
Reference remains an ancestor. Main had not merged the prerequisite commit, so
the main-target PR carries it plus the P0 commit. No other member's branch merged.

| File/group | Change and purpose |
| --- | --- |
| c2_demo/gpu_audit.py | Read-only resources, full tensor/module/offload inventory, reversible input/output observation |
| c2_demo/model_session.py | Opt-in strict admission/placement/I/O, no strict downgrade, cleanup/invalidation, scoped device traces |
| c2_demo/timing.py | Participating-device sync, full/low modes, measured overhead and raw body wall |
| c2_demo/service.py | Persistent lifecycle owner, optional HTTP, locks, idle/soft timeout, GT-free path allowlist and create-only ownership |
| c2_demo/benchmark.py | Existing live benchmark extended with service, slot guard, profiler control and contention-aware comparison |
| c2_demo/profiling_benchmark.py | Empty-stage CPU/explicit CUDA probe; no detector/Qwen inference |
| c2_demo/app.py, live_cli.py, live.py | Explicit switches, structured resource failures and evidence; original scientific decisions retained |
| c2_demo/requirements-service.txt | Optional HTTP-only tested dependencies; not installed into model runtime |
| tests/test_c2_ws165.py | 44 additional synthetic CPU/HTTP cases; original 38 tests unchanged |
| docs/c2/C2_GPU_PLACEMENT_WS165.md, C2_UNICOUNT_V22_API.md | Placement semantics, integration, teardown/timeout/lease limitations |
| docs/c2/C2_WS165_BENCHMARK_20261211.md/.json | Attributed lead feedback, explicit NOT_TESTED GPU fields, exact future commands |
| docs/c2/C2_WS165_CPU_TEST_OUTPUT.txt, C2_WS165_CPU_PROFILER_MICROBENCH.json | Actual CPU results; no GPU claim |
| docs/c2/C2_V22_RESPONSE_SCHEMA_EXAMPLE.json | Marked schema example, not measured output |
| README_C2_DEMO.md, PR_C2_WS165_P0.md | Public scope and limitations; review-ready body |

Protected scope diff is empty: src/countlab, legacy, configs, FINAL_SEALED,
End to end/deployment/ws165, contracts.py, source_loader.py and frozen.py.
AST checks also confirm unchanged _official, _feedback, _bind_native_feedback
and _gate_v75 against the reference. Earlier tests lock V7 verification and PNG
tiling helpers. No new in-memory adapter, batching or P2 sharing is present.

Review outcome: CPU/HTTP software GO; GPU acceptance HOLD. Raw lead artifacts,
deployment BERT bridge, private locked inputs/config/revision and approved WS165
slot remain needed. No weights/images/GT/ZIP/secret or virtual environment is
included. Only implementation/docs/tests are staged for Git.
