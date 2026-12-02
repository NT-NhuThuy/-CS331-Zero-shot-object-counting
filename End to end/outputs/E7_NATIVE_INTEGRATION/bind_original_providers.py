import os
import json
import hashlib

from pathlib import Path
from collections import Counter

root = Path(os.environ["ROOT"]).resolve()
out = Path(os.environ["E7"]).resolve()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

def jsonl(p):
    return [
        json.loads(s)
        for s in p.read_text().splitlines()
        if s.strip()
    ]

def save_locked(p, obj):
    raw = json.dumps(
        obj,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False
    ) + "\n"

    if p.exists():
        assert p.read_text() == raw, p
    else:
        p.write_text(raw)

print("=== 1. VERIFY FROZEN SHARED GRAPH ===")

gp = out / "shared_graph_e7_v1.json"
rp = out / "historical_r6_evidence.json"

report = load(out / "shared_graph_report.json")

assert sha(gp) == report["shared_graph_sha256"]
assert sha(rp) == report["historical_replay_sha256"]

assert sha(gp) == (
    "f2b2de0780c0baeaed13235fce93827c"
    "5715f7f8bf455e252efd6d52080af310"
)

graphs = load(gp)
replay = load(rp)

assert len(graphs) == len(replay) == 8

assert all(
    r["status"] == "EXACT_BASELINE_BINDING_PASS"
    for r in replay
)

print("SHARED GRAPH HASH PASS")

print("\n=== 2. VERIFY ORIGINAL LOC ARTIFACTS ===")

e2a = root / "outputs/E2A_LOC_V7_FSC1301"
e2b = root / "outputs/E2B_LOC_V75_FSC1301"

v7p = e2a / "predictions.jsonl"
v75p = e2b / "predictions_1301.jsonl"

assert sha(v7p) == (
    "87a4204a1569206ecbf77dda9bb971f14"
    "ac4fab935c4e7e3eb8eb0184d7d1f9a"
)

assert sha(v75p) == "25b99bb64d76694b73342d6ef1f81f8c8cdb9d4eeff23df51c0982cf97bc2844"

v7rows = jsonl(v7p)
v75rows = jsonl(v75p)

v7 = {
    r["query_id"]: r
    for r in v7rows
}

v75 = {
    r["query_id"]: r
    for r in v75rows
}

assert len(v7rows) == len(v7) == 1301
assert len(v75rows) == len(v75) == 1301
assert set(v7) == set(v75)

assert all(
    r["gt_used"] is False
    for r in v7rows + v75rows
)

print("LOC V7/V75 SOURCE HASH PASS")

print("\n=== 3. BIND QUERY-LEVEL ARTIFACTS ===")

bound = []
stats = Counter()

for g in graphs:

    qid = g["query_id"]

    a = v7[qid]
    b = v75[qid]

    assert g["baseline_count"] == a["baseline_count"]
    assert a["baseline_count"] == b["baseline"]
    assert a["v7_count"] == b["loc_v7"]

    # Historical artifacts are retained separately.
    # They are not injected as free live evidence.
    record = {
        "query_id": qid,
        "query_text": g["query_text"],
        "image_sha256": g["image_sha256"],

        "v7_query_evidence": {
            "confounder": a["confounder"],
            "target_evidence": a["target_evidence"],
            "feedback": a["feedback"],
            "route": a["v7_route"],
            "reason": a["v7_reason"],
            "source_sha256": sha(v7p),
            "scope": "QUERY_LEVEL_HISTORICAL",
            "operational_use_authorized": False
        },

        "standalone_comparators": {
            "baseline": a["baseline_count"],
            "v4": a["v4_count"],
            "negative_text": a["neg_text_count"],
            "negative_text_exemplar":
                a["neg_text_exemplar_count"],
            "v7": a["v7_count"],
            "v75": b["loc_v75_standalone"],
            "v7_plus_v75": b["loc_v7_plus_v75"]
        },

        "v75_recovery_diagnostic": {
            "eligible": b["recovery_eligible"],
            "accepted": b["recovery_accepted"],
            "source_sha256": sha(v75p),
            "candidate_boxes_available_in_predictions":
                False
        },

        "historical_v7_cost": {
            "qwen_calls": a["qwen_calls"],
            "detector_forward_calls":
                a["detector_forward_calls"],
            "parse_fallbacks": a["parse_fallbacks"]
        },

        "new_candidates_created": 0,
        "live_events_injected": 0,
        "gt_used": False
    }

    bound.append(record)

    stats["queries_bound"] += 1
    stats["recovery_eligible"] += int(
        b["recovery_eligible"]
    )
    stats["recovery_accepted"] += int(
        b["recovery_accepted"]
    )

    print(
        g["query_text"],
        "| base:", g["baseline_count"],
        "| V7:", a["v7_count"],
        "| V7.5:", b["loc_v75_standalone"],
        "| route:", a["v7_route"],
        "| recovery:", b["recovery_accepted"]
    )

assert len(bound) == 8

save_locked(
    out / "loc_original_artifacts_8q.json",
    bound
)

print("\n=== 4. LOCATE ACTUAL C1 FEATURE CONTAINERS ===")

def shape(x):

    if isinstance(x, dict):
        return {
            "type": "dict",
            "keys": list(x)[:30]
        }

    if isinstance(x, list):
        return {
            "type": "list",
            "length": len(x),
            "first_item_keys":
                sorted(x[0])
                if x and isinstance(x[0], dict)
                else None
        }

    return {
        "type": type(x).__name__
    }

def walk(x, path, hits):

    if isinstance(x, dict):

        if "a3_query_score" in x:

            hits.append({
                "path": path,
                "fields": {
                    k: shape(v)
                    for k, v in x.items()
                },
                "a3_query_score": x["a3_query_score"]
            })

        for k, v in x.items():
            if isinstance(v, (dict, list)):
                walk(v, path + "." + k, hits)

    elif isinstance(x, list):

        for i, v in enumerate(x):
            if isinstance(v, (dict, list)):
                walk(v, path + f"[{i}]", hits)

c1_inventory = []

for r in replay:

    p = Path(r["trace_file"])

    assert sha(p) == r["trace_sha256"]

    trace = load(p)
    hits = []

    metadata = trace["t11_run"][
        "final_candidate_pool"
    ]["metadata"]

    payload = metadata.get("r4b_live_c1")

    if payload is not None:
        walk(
            payload,
            "t11_run.final_candidate_pool.metadata.r4b_live_c1",
            hits
        )

    c1_inventory.append({
        "query_id": r["query_id"],
        "trace_sha256": sha(p),
        "feature_containers": hits
    })

    print(
        r["query_id"],
        "| C1 containers:", len(hits)
    )

    if hits:
        print(
            json.dumps(
                hits[0],
                ensure_ascii=False
            )[:4000]
        )

save_locked(
    out / "c1_feature_inventory.json",
    c1_inventory
)

print("\n=== 5. FREEZE PROVIDER BINDING REPORT ===")

summary = {
    "status": "E7_PROVIDER_ARTIFACT_BINDING_READY",
    **dict(stats),
    "loc_artifacts_sha256": sha(
        out / "loc_original_artifacts_8q.json"
    ),
    "c1_inventory_sha256": sha(
        out / "c1_feature_inventory.json"
    ),
    "queries_with_c1_container": sum(
        bool(r["feature_containers"])
        for r in c1_inventory
    ),
    "live_v7_provider_bound": False,
    "live_v75_provider_bound": False,
    "live_c1_feature_binding_complete": False,
    "live_evidence_injected": False,
    "new_candidates_created": 0,
    "count_predictions_modified": False,
    "gt_used": False,
    "new_gpu_calls": 0
}

save_locked(
    out / "provider_binding_report.json",
    summary
)

print(json.dumps(summary, indent=2))

print("E7.1C.2A PROVIDER ARTIFACT BINDING PASS")
