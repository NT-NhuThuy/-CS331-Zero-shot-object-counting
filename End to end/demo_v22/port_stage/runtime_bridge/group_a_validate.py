import os
import json
import hashlib
from pathlib import Path

import unicount_ws165_live as bridge

g = bridge.g
rt = bridge.rt

run = Path(os.environ["RUN"])
session = Path(os.environ["SESSION"]).resolve()
image = Path(os.environ["IMAGE"])
query = os.environ["QUERY"]

assert session.is_relative_to(
    bridge.PRIVATE / "generalized_sessions"
)

with image.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()

request = g.request(session)
baseline = g.read_stage(session, "baseline")

v2 = rt.load(session / "final_result.json")
c1 = rt.load(run / "c1_result.json")

config = rt.load(Path(os.environ["CONFIG"]))

protocol = config["official_countgd"]["protocol_sha256"]

assert request["image_sha256"] == digest
assert request["query_text"] == query

assert baseline["detector_protocol_sha256"] == protocol

assert v2["status"] == "E8_GENERALIZED_COMPLETE"
assert v2["full_pipeline_complete"] is True
assert v2["gt_used"] is False
assert v2["image_sha256"] == digest
assert v2["query_text"] == query

assert c1["schema"] == "C1_STANDALONE_LIVE_DEMO_V1"
assert c1["image_sha256"] == digest
assert c1["query"] == query
assert c1["query_id"] == request["query_id"]
assert c1["gt_used"] is False
assert c1["baseline_count"] == baseline["count"]
assert Path(c1["session"]).resolve() == session

counts = {
    "countgd_baseline": baseline["count"],
    "unicount_v2": v2["final_unicount_count"],
    "thu": c1["count"]
}

for name, count in counts.items():
    assert type(count) is int and count >= 0, name

summary = {
    "schema": "unicount.gpu152.group_a.v1",
    "status": "COMPLETED_LIVE",
    "image_sha256": digest,
    "query": query,
    "query_id": request["query_id"],
    "detector_protocol_sha256": protocol,
    "gt_used": False,
    "shared_fresh_baseline": True,
    "counts": counts,
    "baseline_seconds": c1["baseline_seconds"],
    "c1_seconds": c1["c1_seconds"],
    "session": str(session),
    "regression_smoke_match": counts == {
        "countgd_baseline": 3,
        "unicount_v2": 1,
        "thu": 3
    }
}

out = run / "group_a_result.json"

out.write_text(json.dumps(summary, indent=2))

print(json.dumps(summary, indent=2), flush=True)

assert summary["regression_smoke_match"], (
    "Actual inference completed, but regression differs"
)

print("GROUP A EVIDENCE VALIDATION PASS")
