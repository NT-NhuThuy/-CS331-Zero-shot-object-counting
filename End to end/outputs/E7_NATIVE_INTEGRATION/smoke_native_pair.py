import os
import json

from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict
from itertools import combinations

from native_t10_adapter import (
    execute_native,
    real_native_backend
)

e7 = Path(os.environ["E7"])
work = Path(os.environ["WORK"])

pilot = work / "native_integration_pilot_8q"

manifest = json.loads(
    (pilot / "identity_manifest.json").read_text()
)

decisions = [
    json.loads(s)
    for s in (
        pilot / "identity_unary_decisions.jsonl"
    ).read_text().splitlines()
    if s.strip()
]

eligible = {
    (d["query_id"], d["candidate_id"])
    for d in decisions
    if d["eligible"]
}

groups = defaultdict(list)

for x in manifest["items"]:

    key = (x["query_id"], x["candidate_id"])

    if key in eligible:
        groups[x["neutral_query_id"]].append(x)

def iou(a, b):

    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])

    intersection = (
        max(0, x1-x0) * max(0, y1-y0)
    )

    area_a = (a[2]-a[0]) * (a[3]-a[1])
    area_b = (b[2]-b[0]) * (b[3]-b[1])

    return intersection / (
        area_a + area_b - intersection
    )

pairs = []

for qid, items in groups.items():

    for a, b in combinations(items, 2):

        assert a["image_sha256"] == b["image_sha256"]

        a, b = sorted(
            [a, b],
            key=lambda x: x["candidate_id"]
        )

        pairs.append((
            iou(a["box_xyxy"], b["box_xyxy"]),
            qid,
            a["candidate_id"],
            b["candidate_id"],
            a,
            b
        ))

assert pairs

# Geometry-only selection; no GT.
pairs.sort(
    key=lambda x: (-x[0], x[1], x[2], x[3])
)

overlap, qid, aid, bid, a, b = pairs[0]

inputs = json.loads(
    (e7 / "native_t09_replay_inputs.json").read_text()
)

pool = next(
    x["manifest"]
    for x in inputs
    if x["query_id"] == qid
)

candidates = {
    c["candidate_id"]: c
    for c in pool["baseline"]
}

for x in (a, b):

    assert candidates[
        x["candidate_id"]
    ]["box_xyxy"] == x["box_xyxy"]

executor = SimpleNamespace(
    manifest=pool,
    candidates=candidates,
    image_path=a["image_path"],
    image_sha256=a["image_sha256"],
    run_id="E7_NATIVE_PAIR_SMOKE",
    used_actions=set(),
    execution_log=[]
)

action = {
    "type": "PAIR_IDENTITY",
    "a": aid,
    "b": bid
}

print("QUERY:", pool["query_text"])
print("PAIR IOU:", overlap)
print("GT LOADED: FALSE")
print("PAIR SCOPE: SAME_VIEW_DIAGNOSTIC")

result = execute_native(
    executor,
    action,
    real_native_backend
)

report = {
    "status": "E7_NATIVE_PAIR_SMOKE_COMPLETE",
    "query_id": qid,
    "query_text": pool["query_text"],
    "pair_iou": overlap,
    "event": result.event,
    "execution_log": executor.execution_log,
    "same_view_diagnostic": True,
    "identity_merge_authorized": False,
    "live_t11_executed": False,
    "gt_used": False
}

path = e7 / "native_pair_smoke_report.json"

assert not path.exists(), (
    "Existing smoke report; do not overwrite"
)

path.write_text(
    json.dumps(report, indent=2) + "\n"
)

print(json.dumps(report, indent=2))

print("E7.2B NATIVE PAIR SMOKE PASS")
