import os
import sys
import json
import time

from pathlib import Path
from collections import Counter

import torch
import live_runtime_v2 as rt

from loc_v7_provider import OriginalV7Provider
from loc_v7_acquisition import LiveV7Acquisition
from decision_policy import decide

session = Path(sys.argv[1]).resolve()
mode = sys.argv[2]

assert mode in {"acquire", "feedback"}

rt.check_sources()

baseline_path = session / "baseline_evidence.json"

baseline = rt.load(baseline_path)

assert baseline["gt_used"] is False

req = baseline["request"]
candidates = baseline["candidates"]

n = len(candidates)

assert n == 10
assert n == baseline["detector_run"]["output_candidates"]

image = Path(req["image_path"]).resolve()

assert image.is_relative_to(session / "images")
assert rt.sha(image) == req["image_sha256"]

os.environ["FSC_IMAGES"] = str(session / "images")

row = {
    **req,
    "baseline_count": n,
    "candidates": candidates
}

assert len({
    c["candidate_id"] for c in candidates
}) == n

acq_path = session / "live_v7_acquisition.json"
feedback_path = session / "live_v7_feedback.json"

original = OriginalV7Provider(rt.ROOT)

started = time.monotonic()

if mode == "acquire":

    assert not acq_path.exists()

    assert torch.cuda.is_available()

    free = torch.cuda.mem_get_info()[0] / 2**30

    print("FREE VRAM:", free, flush=True)

    assert free >= 12

    from countlab.integrations.qwen_unary import (
        QwenRegionUnary
    )

    acquisition = LiveV7Acquisition(original)

    verifier = QwenRegionUnary(
        revision=os.environ["QWEN_REVISION"]
    )

    acquisition.bind_verifier(verifier)

    result = acquisition.acquire(
        row,
        max_qwen_calls=9
    )

    assert result["gt_used"] is False

    assert result["query_id"] == req["query_id"]

    assert result["image_sha256"] == req["image_sha256"]

    ev = result["original_evidence"]

    assert ev["baseline_count"] == n

    result["baseline_evidence_sha256"] = rt.sha(
        baseline_path
    )

    result["peak_allocated_gib"] = (
        torch.cuda.max_memory_allocated() / 2**30
    )

    result["peak_reserved_gib"] = (
        torch.cuda.max_memory_reserved() / 2**30
    )

    rt.save(acq_path, result)

    print(json.dumps({
        "query": req["query_text"],
        "baseline": n,
        "decision": ev["decision"],
        "confounder": ev["confounder"],
        "target_evidence": ev["target_evidence"],
        "confounder_evidence": ev["confounder_evidence"],
        "retention_ratio": ev["retention_ratio"],
        "qwen_calls": result["qwen_calls_reported"],
        "verdicts": dict(Counter(
            c["graph_verdict"]
            for c in result["candidate_observations"]
        )),
        "parse_fallbacks": ev["parse_fallbacks"],
        "peak_allocated_gib": result["peak_allocated_gib"],
        "peak_reserved_gib": result["peak_reserved_gib"],
        "wall_seconds": time.monotonic() - started,
        "gt_used": False
    }, indent=2), flush=True)

    print("E8 LOW VRAM V7 ACQUISITION PASS", flush=True)

else:

    assert not feedback_path.exists()

    acquisition = rt.load(acq_path)

    assert acquisition["gt_used"] is False

    assert acquisition["query_id"] == req["query_id"]

    assert acquisition["image_sha256"] == req["image_sha256"]

    assert acquisition["baseline_evidence_sha256"] == (
        rt.sha(baseline_path)
    )

    ev = acquisition["original_evidence"]

    assert ev["gt_used"] is False

    if ev["decision"] == "USE":

        assert torch.cuda.is_available()

        free = torch.cuda.mem_get_info()[0] / 2**30

        print("FREE VRAM:", free, flush=True)

        assert free >= 6

        detector = rt.init_detector()

        original.bind_detector(detector)

    result = original.execute_feedback(
        row,
        ev,
        evidence_origin="E8_LOW_VRAM_FRESH_ACQUISITION"
    )

    assert result["gt_used"] is False

    assert result["query_id"] == req["query_id"]

    count = result["routing"]["count_proposal"]

    # Original V7.5 trigger: baseline <= 3.
    # This query has baseline = 10.

    assert n > 3

    early_exit = count != n

    final = (
        decide(
            baseline=n,
            loc_count=count
        )
        if early_exit else None
    )

    summary = {
        "status": "LOW_VRAM_LOC_COMPLETE",
        "query_id": req["query_id"],
        "query": req["query_text"],
        "baseline": n,
        "v7_count": count,
        "loc_count": count,
        "v7_route": result["routing"]["route"],
        "negative_text_count": result["negative_text_count"],
        "negative_exemplar_count": result["negative_exemplar_count"],
        "detector_forward_calls": result["detector_forward_calls"],
        "v75_eligible": False,
        "v75_executed": False,
        "early_exit": early_exit,
        "native_required": not early_exit,
        "final_unicount_count": (
            final["count"] if final else None
        ),
        "final_route": (
            final["route"] if final else None
        ),
        "certification": "ABSTAIN",
        "full_pipeline_complete": early_exit,
        "acquisition_sha256": rt.sha(acq_path),
        "gt_used": False
    }

    rt.save(feedback_path, {
        "feedback": result,
        "summary": summary
    })

    print(
        json.dumps(summary, indent=2),
        flush=True
    )

    print("E8 LOW VRAM LOC COMPLETE", flush=True)
