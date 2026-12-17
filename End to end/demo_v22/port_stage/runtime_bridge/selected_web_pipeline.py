"""Live paired comparison using original frozen stages. GPU152 host only."""
import argparse
import fcntl
import json
import math
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import unicount_ws165_live as bridge

g, rt = bridge.g, bridge.rt
NEW = bridge.DEPLOY.parent.resolve()
SESSION_ROOT = (bridge.PRIVATE / "generalized_sessions").resolve()
SCHEMA = "unicount.gpu152.selected.v1"


def write(path, obj):
    assert not path.exists(), "Refusing to overwrite evidence"
    tmp = path.with_suffix(".tmp")
    with tmp.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(tmp, path)


def count_value(value):
    assert type(value) is int and value >= 0
    return value


def seconds(value):
    value = float(value)
    assert math.isfinite(value) and value >= 0
    return value


def validate_session(session, meta, image, expected=None):
    session = Path(session).resolve()
    assert session.parent == SESSION_ROOT and session.is_dir()
    req = g.request(session)
    base = g.read_stage(session, "baseline")
    protocol = rt.load(Path(os.environ["CONFIG"]))["official_countgd"]["protocol_sha256"]
    assert bridge.sha(image) == meta["image_sha256"]
    assert req["image_sha256"] == meta["image_sha256"]
    assert req["query_text"] == meta["query"]
    assert base["detector_protocol_sha256"] == protocol
    elapsed = seconds(rt.load(g.receipt_path(session, "baseline"))["wall_seconds"])
    record = {
        "schema": SCHEMA, "status": "COMPLETE", "method": "baseline",
        "request_id": meta["request_id"], "query": meta["query"],
        "image_sha256": meta["image_sha256"], "query_id": req["query_id"],
        "session": str(session), "detector_protocol_sha256": protocol,
        "count": count_value(base["count"]), "runtime_seconds": elapsed,
        "gt_used": False,
    }
    if expected is not None:
        assert record == expected, "Baseline receipt no longer matches source evidence"
    return record, base


def run_baseline(job, image, meta):
    rt.preflight()
    assert bridge.sha(rt.HERE / "e84_qwen_4bit_pilot.py") == bridge.NF4_HASH
    assert bridge.NATIVE_RUNNER.is_file()
    assert (bridge.PRIVATE_WORK / "native_smoke.lock").is_file()
    g.HERE = bridge.PRIVATE
    assert not (job / "baseline_response.json").exists()
    session = g.create_session(SimpleNamespace(case=None, image=str(image), query=meta["query"]))
    print("SESSION:", session, flush=True)
    with (session / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bridge.run_stage(session, "baseline", lock.fileno())
        record, _ = validate_session(session, meta, image)
        write(job / "baseline_response.json", record)
    print("BASELINE COMPLETE:", record["count"], flush=True)


def run_selected(job, image, meta, phase):
    expected = rt.load(job / "baseline_response.json")
    session = Path(expected["session"]).resolve()
    assert session.parent == SESSION_ROOT
    profile = meta.get("native_profile", "stable")
    assert profile in ("stable", "p23")
    with (session / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record, base = validate_session(session, meta, image, expected)
        assert not (job / "selected_response.json").exists()
        result = {**record, "method": phase, "shared_baseline": True}
        if phase == "thu":
            assert profile == "stable"
            assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""
            from c1_ws165_live import compute_c1
            output = job / "c1_result.json"
            assert not output.exists()
            compute_c1(session, output)
            c1 = rt.load(output)
            assert c1["schema"] == "C1_STANDALONE_LIVE_DEMO_V1"
            assert c1["gt_used"] is False
            assert c1["image_sha256"] == record["image_sha256"]
            assert c1["query"] == record["query"] and c1["query_id"] == record["query_id"]
            assert c1["baseline_count"] == record["count"]
            assert Path(c1["session"]).resolve() == session
            assert seconds(c1["baseline_seconds"]) == record["runtime_seconds"]
            result.update(count=count_value(c1["count"]),
                          runtime_seconds=record["runtime_seconds"] + seconds(c1["c1_seconds"]),
                          additional_cpu_seconds=seconds(c1["c1_seconds"]))
        else:
            assert phase == "unicount_v2"
            # Same stage order and early exit as the validated V2.2 bridge.
            for stage in ("acquire", "feedback", "gate"):
                bridge.run_stage(session, stage, lock.fileno())
            loc = g.read_stage(session, "gate")
            if loc["count"] == base["count"]:
                bridge.run_stage(session, "thu", lock.fileno())
                previous = bridge.NATIVE_RUNNER
                try:
                    if profile == "p23":
                        bridge.NATIVE_RUNNER = bridge.PRIVATE / "p23_web_native.py"
                        os.environ["P23_WEB_JOB"] = str(job)
                    bridge.run_stage(session, "native", lock.fileno())
                finally:
                    bridge.NATIVE_RUNNER = previous
                    os.environ.pop("P23_WEB_JOB", None)
            else:
                print("EARLY EXIT: SKIP THU AND NATIVE", flush=True)
            g.finish(session)
            final = rt.load(session / "final_result.json")
            assert final["status"] == "E8_GENERALIZED_COMPLETE"
            assert final["full_pipeline_complete"] is True and final["gt_used"] is False
            assert final["image_sha256"] == record["image_sha256"]
            assert final["query_text"] == record["query"]
            native_effective = "stable" if final["native_executed"] else "not_used"
            result.update(count=count_value(final["final_unicount_count"]),
                          runtime_seconds=seconds(final["completed_stage_seconds"]),
                          route=final["route"], native_executed=final["native_executed"],
                          stage_wall_seconds=final["stage_wall_seconds"],
                          native_profile_requested=profile)
            if profile == "p23":
                trace = job / "p23_native_trace.jsonl"
                native_effective = "not_used"
                if trace.is_file():
                    entries = [json.loads(line) for line in trace.read_text().splitlines()]
                    infer = [x for x in entries if x["stage"] == "infer"]
                    result.update(p23_native_actions=len(infer),
                                  p23_resident_hits=sum(x.get("resident_hits", 0) for x in entries),
                                  p23_trace=str(trace))
                    if infer:
                        native_effective = "p23"
                elif final["native_executed"]:
                    raise RuntimeError("Missing experimental native trace")
            result["native_profile_effective"] = native_effective
        write(job / "selected_response.json", result)
    print("SELECTED COMPLETE:", phase, result["count"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=("baseline", "thu", "unicount_v2"))
    p.add_argument("job")
    args = p.parse_args()
    bridge.require_direct_gpu152()
    assert not sys.flags.optimize
    g.HERE = bridge.PRIVATE
    job = Path(args.job).resolve()
    assert job.parent == (NEW / "website_v22/jobs").resolve()
    assert re.fullmatch(r"[a-f0-9]{32}", job.name)
    meta = rt.load(job / "job.json")
    assert meta["request_id"] == job.name and meta["status"] == "RUNNING"
    assert meta["selected_method"] in ("thu", "unicount_v2", "loc", "thuy")
    assert args.phase == "baseline" or meta["selected_method"] == args.phase
    image = (job / "input.png").resolve()
    assert image.parent == job and image.is_file()
    assert bridge.sha(image) == meta["image_sha256"]
    if args.phase == "baseline":
        run_baseline(job, image, meta)
    else:
        run_selected(job, image, meta, args.phase)


if __name__ == "__main__":
    main()
