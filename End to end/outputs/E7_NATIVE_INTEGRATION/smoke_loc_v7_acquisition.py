import os
import json
import time
import hashlib

from pathlib import Path
from collections import Counter

import torch

from loc_v7_provider import OriginalV7Provider

from loc_v7_acquisition import (
    LiveV7Acquisition
)

from countlab.integrations.qwen_unary import (
    QwenRegionUnary
)

root = Path(os.environ["ROOT"])
out = Path(os.environ["E7"])

roster_path = (
    root / "outputs/E2A_LOC_V7_FSC1301"
    / "pilot_inputs.jsonl"
)

raw = roster_path.read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    "b40e4c15d669bb9395b70225fb9862a3f8"
    "afff2f4874a7db265e19e2aecca7f3"
)

roster = {
    r["query_id"]: r
    for r in map(json.loads, raw.splitlines())
}

assert len(roster) == 1301

diag = json.loads(
    (
        out / "loc_provider_diagnostic_roster.json"
    ).read_text()
)

assert diag["gt_used"] is False

cases = [
    r for r in diag["cases"]
    if r["case"] in {
        "V7_NEG_TEXT_EXEMPLAR",
        "V7_NEG_TEXT"
    }
]

assert len(cases) == 2

assert torch.cuda.is_available()

free, total = torch.cuda.mem_get_info()

free_gib = free / 1024**3

print("FREE VRAM:", free_gib)

if free_gib < 12:
    raise RuntimeError("Free VRAM below 12 GiB")

original = OriginalV7Provider(root)

acquisition = LiveV7Acquisition(original)

started = time.monotonic()

verifier = QwenRegionUnary(
    revision=os.environ["QWEN_REVISION"]
)

acquisition.bind_verifier(verifier)

result_dir = out / "loc_v7_live_acquisition"

result_dir.mkdir(exist_ok=True)

results = []

total_calls = 0

for case in cases:

    qid = case["query_id"]

    row = roster[qid]

    assert row["image_sha256"] == case["image_sha256"]

    assert row["query_text"] == case["query_text"]

    path = result_dir / (qid + ".json")

    # Do not overwrite previous measured evidence.
    if path.exists():
        raise FileExistsError(path)

    result = acquisition.acquire(
        row,
        max_qwen_calls=4
    )

    assert result["gt_used"] is False

    path.write_text(
        json.dumps(
            result,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        ) + "\n"
    )

    ev = result["original_evidence"]

    total_calls += result["qwen_calls_reported"]

    summary = {
        "query_id": qid,
        "query": row["query_text"],
        "baseline": row["baseline_count"],
        "verified": len(
            result["candidate_observations"]
        ),
        "confounder": ev["confounder"],
        "discovery_decision": ev["decision"],
        "target_evidence": ev["target_evidence"],
        "confounder_evidence":
            ev["confounder_evidence"],
        "retention_ratio": ev["retention_ratio"],
        "qwen_calls": ev["qwen_calls"],
        "parse_fallbacks": ev["parse_fallbacks"],
        "verdicts": dict(Counter(
            x["graph_verdict"]
            for x in result["candidate_observations"]
        )),
        "artifact_sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    }

    results.append(summary)

    print(json.dumps(summary, indent=2))

assert total_calls <= 7

report = {
    "status": "E7_LOC_V7_LIVE_ACQUISITION_COMPLETE",
    "queries": len(results),
    "results": results,
    "reported_qwen_calls": total_calls,
    "wall_seconds_including_model_load":
        time.monotonic() - started,
    "peak_allocated_vram_gib":
        torch.cuda.max_memory_allocated() / 1024**3,
    "historical_backend_parity": False,
    "negative_detector_feedback_executed": False,
    "gt_used": False,
    "benchmark_eligible": False
}

path = out / "loc_v7_live_acquisition_report.json"

assert not path.exists()

path.write_text(
    json.dumps(report, indent=2) + "\n"
)

print(json.dumps(report, indent=2))

print("E7.2C.7 LIVE V7 ACQUISITION PASS")
