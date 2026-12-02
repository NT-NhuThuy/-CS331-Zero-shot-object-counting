import os
import json
import hashlib

from pathlib import Path
from collections import Counter

from loc_v7_provider import OriginalV7Provider

root = Path(os.environ["ROOT"])

e7 = Path(os.environ["E7"])

e2a = root / "outputs/E2A_LOC_V7_FSC1301"

p = e2a / "predictions.jsonl"

expected = (
    "87a4204a1569206ecbf77dda9bb971f14"
    "ac4fab935c4e7e3eb8eb0184d7d1f9a"
)

assert hashlib.sha256(
    p.read_bytes()
).hexdigest() == expected

rows = [
    json.loads(s)
    for s in p.read_text().splitlines()
    if s.strip()
]

assert len(rows) == 1301

assert len({
    r["query_id"] for r in rows
}) == 1301

provider = OriginalV7Provider(root)

stats = Counter()
routes = Counter()
mismatches = []

for r in rows:

    qid = r["query_id"]

    assert r["gt_used"] is False

    ep = e2a / "evidence" / (qid + ".json")

    if not ep.is_file():

        stats["missing_evidence"] += 1

        continue

    evidence = json.loads(ep.read_text())

    assert evidence["gt_used"] is False

    assert evidence["query_id"] == qid

    assert evidence["baseline_count"] == (
        r["baseline_count"]
    )

    assert evidence["v4_filtered_count"] == (
        r["v4_count"]
    )

    result = provider.route(
        evidence,
        r["neg_text_count"],
        r["neg_text_exemplar_count"]
    )

    stats["tested"] += 1

    routes[result["route"]] += 1

    if (
        result["route"] != r["v7_route"]
        or result["count_proposal"] != r["v7_count"]
        or result["reason"] != r["v7_reason"]
    ):

        mismatches.append({
            "query_id": qid,

            "actual": result,

            "expected": {
                "route": r["v7_route"],
                "count": r["v7_count"],
                "reason": r["v7_reason"]
            }
        })

    else:

        stats["exact_matches"] += 1

report = {
    "status": (
        "PASS"
        if stats["exact_matches"] == 1301
        else "HOLD"
    ),
    "source_predictions_sha256": expected,
    "queries": len(rows),
    "tested": stats["tested"],
    "exact_matches": stats["exact_matches"],
    "missing_evidence": stats["missing_evidence"],
    "mismatches": len(mismatches),
    "mismatch_examples": mismatches[:5],
    "routes": dict(routes),
    "live_detector_feedback_executed": False,
    "live_qwen_acquisition_executed": False,
    "gt_used": False,
    "new_gpu_calls": 0
}

path = e7 / "loc_v7_router_replay_report.json"

raw = json.dumps(report, indent=2) + "\n"

if path.exists():
    assert path.read_text() == raw
else:
    path.write_text(raw)

print(raw)

assert report["status"] == "PASS"

print("E7.2C ORIGINAL V7 ROUTER REPLAY PASS")
