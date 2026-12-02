import os
import json
import time
import tempfile
import hashlib

from pathlib import Path
from types import SimpleNamespace

import torch
import live_runtime_v2 as rt

from countlab.integrations.t10_candidate_bridge import (
    project_candidate
)

from c1_live import C1Features


def gpu_free():

    free, total = torch.cuda.mem_get_info()

    return free / 1024**3


print("=== LOW VRAM LIVE SMOKE ===", flush=True)

rt.check_sources()

print("ORIGINAL SOURCE HASHES: PASS", flush=True)

assert torch.cuda.is_available()

free = gpu_free()

print("FREE VRAM:", free, "GiB", flush=True)

if free < 6:

    raise RuntimeError(
        "Low-VRAM smoke requires at least 6 GiB free"
    )


print("\n=== CREATE FRESH SESSION ===", flush=True)

sessions = rt.HERE / "low_vram_sessions"

sessions.mkdir(exist_ok=True)

session = Path(
    tempfile.mkdtemp(
        prefix="low_vram_",
        dir=sessions
    )
)

args = SimpleNamespace(
    smoke=True,
    image=None,
    query=None
)

rt.make_requests(args, session)

requests = rt.load(
    session / "requests.json"
)

# Only one query for the initial smoke.
# Selection by query identity, not GT.

selected = [
    r for r in requests
    if r["query_id"] == (
        "FSCQ_693366ddff6b2f70b5b15b0646541a59"
    )
]

assert len(selected) == 1

print("SESSION:", session, flush=True)

print("QUERIES:", len(selected), flush=True)


print("\n=== LOAD COUNTGD++ ONLY ===", flush=True)

started = time.monotonic()

detector = rt.init_detector()

torch.cuda.synchronize()

print(
    "DETECTOR LOAD SECONDS:",
    time.monotonic() - started,
    flush=True
)

print(
    "FREE VRAM AFTER LOAD:",
    gpu_free(),
    flush=True
)

if gpu_free() < 4:

    raise RuntimeError(
        "Insufficient memory after detector initialization"
    )


print("\n=== REAL BASELINE INFERENCE ===", flush=True)

for req in selected:

    started = time.monotonic()

    path = Path(req["image_path"])

    assert rt.sha(path) == req["image_sha256"]

    raw, (hs, raw2), base_run = (
        rt.capture_baseline(
            detector,
            path,
            req["query_text"],
            req["image_id"]
        )
    )

    candidates = [
        project_candidate(r)
        for r in raw
    ]

    baseline_seconds = time.monotonic() - started

    peak_allocated = (
        torch.cuda.max_memory_allocated()
        / 1024**3
    )

    peak_reserved = (
        torch.cuda.max_memory_reserved()
        / 1024**3
    )

    protocol_sha = detector.config[
        "protocol_sha256"
    ]

    print(
        "QUERY:", req["query_text"],
        flush=True
    )

    print(
        "BASELINE COUNT:", len(candidates),
        flush=True
    )

    print(
        "DETECTOR PEAK ALLOCATED GiB:",
        peak_allocated,
        flush=True
    )

    print(
        "DETECTOR PEAK RESERVED GiB:",
        peak_reserved,
        flush=True
    )


    print("\n=== RELEASE DETECTOR GPU ===", flush=True)

    import gc

    del detector

    gc.collect()

    torch.cuda.empty_cache()

    print(
        "FREE VRAM AFTER RELEASE:",
        gpu_free(),
        flush=True
    )


    print("\n=== THU ORIGINAL CPU MODELS ===", flush=True)

    started = time.monotonic()

    c1 = C1Features()

    joint = rt.JointStage()

    features = c1.compute(
        path,
        req["query_text"],
        raw,
        hs,
        raw2
    )

    features["detector_protocol_sha256"] = (
        protocol_sha
    )

    features["second_stage_raw_sha256"] = (
        base_run["second_stage_raw_sha256"]
    )

    thu = joint.compute(
        features,
        raw
    )

    cpu_seconds = time.monotonic() - started

    result = {
        "status": "LOW_VRAM_PARTIAL_INFERENCE_COMPLETE",
        "query_id": req["query_id"],
        "query_text": req["query_text"],
        "image_sha256": req["image_sha256"],

        "baseline_count": len(candidates),
        "joint_count": thu["joint_count"],
        "joint_clip_count": thu["clip_count"],
        "joint_accepted": thu["joint_accepted"],
        "clip_cosine": thu["clip_cosine"],

        "detector_peak_allocated_gib": peak_allocated,
        "detector_peak_reserved_gib": peak_reserved,
        "baseline_seconds": baseline_seconds,
        "thu_cpu_seconds": cpu_seconds,

        "loc_executed": False,
        "native_executed": False,
        "native_calls": 0,

        "final_unicount_count": None,
        "certification": "ABSTAIN",

        "full_pipeline_complete": False,
        "gt_used": False
    }

    rt.save(
        session / "baseline_evidence.json",
        {
            "request": req,
            "candidates": candidates,
            "detector_run": base_run,
            "features": features,
            "thu": thu,
            "gt_used": False
        }
    )

    rt.save(
        session / "result.json",
        result
    )

    print(
        json.dumps(result, indent=2),
        flush=True
    )

print("\nE8 LOW VRAM PARTIAL SMOKE PASS", flush=True)

print("OUTPUT:", session, flush=True)
