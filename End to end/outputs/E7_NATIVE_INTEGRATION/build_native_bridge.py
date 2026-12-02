import os
import json
import hashlib
from pathlib import Path
from collections import Counter

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])
out = Path(os.environ["E7"])

pilot = work / "native_integration_pilot_8q"

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def read_jsonl(path):
    return [
        json.loads(s)
        for s in path.read_text().splitlines()
        if s.strip()
    ]

def write_locked(path, data):
    raw = (
        json.dumps(data, indent=2, ensure_ascii=False)
        + "\n"
    )

    if path.exists():
        assert path.read_text() == raw, path
    else:
        path.write_text(raw)

print("=== VERIFY E3C NATIVE ARTIFACTS ===")

mp = pilot / "identity_manifest.json"
dp = pilot / "identity_unary_decisions.jsonl"

manifest = load(mp)
freeze = load(pilot / "identity_unary_freeze.json")
report = load(pilot / "pilot_report.json")

assert sha(dp) == (
    "e4141f824ccff129bba56543c843e6d4"
    "bc2e023803243fac75d4595ccb44bc1f"
)

assert freeze["decisions_sha256"] == sha(dp)
assert freeze["manifest_sha256"] == sha(mp)
assert manifest["uses_gt"] is False
assert freeze["uses_gt"] is False
assert report["gt_used"] is False

items = manifest["items"]
decisions = read_jsonl(dp)

assert len(items) == len(decisions) == 64

print("E3C HASH PASS")

print("\n=== BUILD EXACT CANDIDATE MAPPING ===")

item_map = {
    (x["query_id"], x["candidate_id"]): x
    for x in items
}

decision_map = {
    (x["query_id"], x["candidate_id"]): x
    for x in decisions
}

assert len(item_map) == 64
assert len(decision_map) == 64
assert set(item_map) == set(decision_map)

native = {}

for key, d in decision_map.items():
    x = item_map[key]

    assert d["semantic"] in {"YES", "NO", "UNKNOWN"}
    assert d["whole"] in {"YES", "NO", "UNKNOWN"}

    assert d["eligible"] == (
        d["semantic"] == "YES"
        and d["whole"] == "YES"
    )

    join_key = (
        x["neutral_query_id"],
        x["candidate_id"]
    )

    assert join_key not in native

    native[join_key] = {
        "semantic": d["semantic"],
        "whole_instance": d["whole"],
        "eligible": d["eligible"],
        "native_query_id": x["query_id"],
        "box_xyxy": x["box_xyxy"],
        "image_sha256": x["image_sha256"],
        "source": "CYCLEGRPO_NATIVE_V14B",
        "routing_status": "VERIFIED"
    }

print("NATIVE EVIDENCE MAPPING PASS")

print("\n=== JOIN SHARED BASELINE CANDIDATES ===")

e2a = root / "outputs/E2A_LOC_V7_FSC1301"
rp = e2a / "pilot_inputs.jsonl"

assert sha(rp) == load(
    e2a / "inference_report.json"
)["input_sha256"]

roster = read_jsonl(rp)

assert len(roster) == 1301

selected_queries = {
    x["neutral_query_id"] for x in items
}

assert len(selected_queries) == 8

seen = set()
joined = []
stats = Counter()

for r in roster:
    qid = r["query_id"]

    if qid not in selected_queries:
        continue

    candidates = []

    for c in r["candidates"]:
        key = (qid, c["candidate_id"])

        assert key not in seen
        seen.add(key)

        ev = native.get(key)

        if ev is not None:
            assert ev["box_xyxy"] == c["box_xyxy"]
            assert ev["image_sha256"] == r["image_sha256"]

            stats["verified"] += 1
            stats["eligible"] += int(ev["eligible"])

            if not ev["eligible"]:
                stats["not_eligible"] += 1

        else:
            ev = {
                "semantic": None,
                "whole_instance": None,
                "eligible": None,
                "source": None,
                "routing_status": "NOT_ROUTED"
            }

            stats["not_routed"] += 1

        candidates.append({
            **c,
            "native_thuy_evidence": ev
        })

        stats["baseline_candidates"] += 1

    joined.append({
        "query_id": qid,
        "query_text": r["query_text"],
        "image_path": r["image_path"],
        "image_sha256": r["image_sha256"],
        "baseline_count": r["baseline_count"],
        "candidates": candidates
    })

    print(
        r["query_text"],
        "baseline:", len(candidates),
        "verified:", sum(
            c["native_thuy_evidence"]["routing_status"]
            == "VERIFIED"
            for c in candidates
        )
    )

assert len(joined) == 8
assert set(native).issubset(seen)
assert stats["verified"] == 64
assert stats["eligible"] == 47
assert stats["not_eligible"] == 17

write_locked(
    out / "pilot_shared_candidates.json",
    joined
)

summary = {
    "status": "E7_NATIVE_EVIDENCE_BRIDGE_READY",
    "queries": len(joined),
    **dict(stats),
    "native_decisions_sha256": sha(dp),
    "shared_candidates_sha256": sha(
        out / "pilot_shared_candidates.json"
    ),
    "gt_used": False,
    "count_predictions_modified": False,
    "rescue_candidates_included": False,
    "pairwise_identity_executed": False,
    "historical_runtime_parity": False,
    "new_gpu_calls": 0
}

write_locked(
    out / "native_bridge_report.json",
    summary
)

print(json.dumps(summary, indent=2))
print("E7.1A NATIVE EVIDENCE BRIDGE PASS")
