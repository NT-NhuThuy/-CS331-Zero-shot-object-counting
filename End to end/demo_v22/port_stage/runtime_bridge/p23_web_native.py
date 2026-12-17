"""Experimental request-scoped native adapter; reuse the validated P23 Engine.
No benchmark replay, no historical input, no automatic fallback to stable.
"""
import os
import re
import sys
from pathlib import Path

NEW = Path(__file__).resolve().parents[2]
PERF = NEW / "performance/p2_persistent_native"
sys.path.insert(0, str(PERF))
import unicount_v23_native_integration as p23


def main():
    assert len(sys.argv) == 3 and sys.argv[2] == "native"
    p23.p2.host_guard()
    assert p23.NEW.resolve() == NEW
    assert os.environ.get("E8_GPU_WEIGHT_MIB") == "6144"
    assert os.environ.get("E8_CPU_WEIGHT_MEMORY") == "10GiB"
    assert os.environ.get("UC_NATIVE_BOOST") != "1"
    assert p23.p2.sha(p23.WORK / "native_probe/runtime_lock.json") == p23.p2.LOCK_SHA
    p23.p2.code_for_infer()
    p23.p3.encode_code()

    session = p23.check_session(sys.argv[1])
    job = Path(os.environ["P23_WEB_JOB"]).resolve()
    assert job.parent == (NEW / "website_v22/jobs").resolve()
    assert re.fullmatch(r"[a-f0-9]{32}", job.name)
    meta = p23.p2.load(job / "job.json")
    baseline = p23.p2.load(job / "baseline_response.json")
    assert meta["request_id"] == job.name
    assert meta["selected_method"] == "unicount_v2" and meta["native_profile"] == "p23"
    assert Path(baseline["session"]).resolve() == session
    assert baseline["request_id"] == job.name
    assert baseline["image_sha256"] == meta["image_sha256"] == p23.p2.sha(job / "input.png")
    assert baseline["query"] == meta["query"]
    trace = job / "p23_native_trace.jsonl"
    # Zero native actions is a legitimate planner outcome. No fabricated trace entries.
    with trace.open("x"):
        pass

    os.environ.update(E7=str(p23.E7), WORK=str(p23.WORK))
    sys.path.insert(0, str(p23.BRIDGE))
    import ws165_runtime_fix as runner
    assert Path(runner.__file__).resolve() == p23.OLD_RUNNER.resolve()
    import live_low_vram_native_v4_fixed as v4
    v3 = v4.v3
    original = v3.direct_run
    engine = p23.Engine(session, original, v3, trace)
    v3.direct_run = engine.run
    try:
        sys.argv = [str(p23.OLD_RUNNER), str(session), "native"]
        runner.main()
    finally:
        try:
            engine.close()
        finally:
            v3.direct_run = original
    print("P23 WEB NATIVE SESSION CLOSED", flush=True)


if __name__ == "__main__":
    main()
