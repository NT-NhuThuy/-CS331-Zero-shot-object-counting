import os
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

root = Path(os.environ["ROOT"]).resolve()
out = Path(os.environ["E7"]).resolve()

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def load(path):
    return json.loads(path.read_text())

def jsonl(path):
    return [
        json.loads(s)
        for s in path.read_text().splitlines()
        if s.strip()
    ]

def save_locked(path, obj):
    raw = json.dumps(
        obj, indent=2, ensure_ascii=False,
        sort_keys=True, allow_nan=False
    ) + "\n"

    if path.exists():
        assert path.read_text() == raw, (
            f"Frozen output conflict: {path}"
        )
    else:
        path.write_text(raw)

# ======================================================
# 1. Verify frozen input artifacts
# ======================================================

print("=== VERIFY E7.1A INPUT ===")

shared_path = out / "pilot_shared_candidates.json"
bridge_report = load(out / "native_bridge_report.json")

assert sha(shared_path) == (
    "84b775cbe63b3d9e421babc7dced16329db"
    "88e87cced97706007b4beb897a439"
)

assert sha(shared_path) == (
    bridge_report["shared_candidates_sha256"]
)

assert bridge_report["gt_used"] is False

shared = load(shared_path)

assert len(shared) == 8
assert sum(len(r["candidates"]) for r in shared) == 608

print("E7.1A FROZEN INPUT PASS")

# ======================================================
# 2. Order-independent evidence reduction
# ======================================================

def reduce_evidence(events):
    values = set(events)

    assert values <= {"YES", "NO", "UNKNOWN"}

    if "YES" in values and "NO" in values:
        return {
            "verdict": "UNKNOWN",
            "status": "CONFLICT"
        }

    if "YES" in values:
        return {
            "verdict": "YES",
            "status": "RESOLVED"
        }

    if "NO" in values:
        return {
            "verdict": "NO",
            "status": "RESOLVED"
        }

    if values:
        return {
            "verdict": "UNKNOWN",
            "status": "OBSERVED_UNKNOWN"
        }

    return {
        "verdict": "UNKNOWN",
        "status": "NOT_ROUTED"
    }

def test_conflict_policy():
    from itertools import permutations

    cases = [
        ([], "UNKNOWN", "NOT_ROUTED"),
        (["UNKNOWN"], "UNKNOWN", "OBSERVED_UNKNOWN"),
        (["YES", "UNKNOWN"], "YES", "RESOLVED"),
        (["NO", "UNKNOWN"], "NO", "RESOLVED"),
        (["YES", "NO"], "UNKNOWN", "CONFLICT"),
        (["YES", "NO", "YES"], "UNKNOWN", "CONFLICT"),
        (["NO", "YES", "NO"], "UNKNOWN", "CONFLICT"),
    ]

    tested = 0

    for events, verdict, status in cases:
        for p in set(permutations(events)):
            result = reduce_evidence(p)

            assert result["verdict"] == verdict
            assert result["status"] == status

            tested += 1

    print("CONFLICT TESTS PASS:", tested)

test_conflict_policy()

# ======================================================
# 3. Locate historical R6 traces
# ======================================================

r6 = root / "outputs/R6_ENGINEERING_V1_FSC1301"

r6_predictions = r6 / "predictions_1301.jsonl"

assert sha(r6_predictions) == (
    "cf89caccfa37cc15da7fe48c47f58743d"
    "20712b7b7eda4a236588873389ab948"
)

r6_rows = jsonl(r6_predictions)

r6_index = {
    r["query_id"]: r
    for r in r6_rows
}

assert len(r6_index) == len(r6_rows) == 1301

def find_t11(obj):
    matches = []

    def visit(x):
        if isinstance(x, dict):
            required = {
                "final_candidate_pool",
                "observed_events",
                "gt_used",
                "query_id"
            }

            if required <= set(x):
                matches.append(x)

            for v in x.values():
                visit(v)

        elif isinstance(x, list):
            for v in x:
                visit(v)

    visit(obj)
    return matches

# ======================================================
# 4. Build shared graph
# ======================================================

print("\n=== BUILD SHARED EVIDENCE GRAPH ===")

graphs = []
replay = []
stats = Counter()

for r in shared:

    qid = r["query_id"]
    nodes = []
    by_id = {}

    for c in r["candidates"]:

        cid = c["candidate_id"]

        assert cid not in by_id

        provenance = c["provenance"]["detector_extra"]
        native = c["native_thuy_evidence"]

        ledger = []

        if native["routing_status"] == "VERIFIED":

            for op, field in [
                ("REGION_SEMANTIC", "semantic"),
                ("REGION_WHOLE", "whole_instance"),
            ]:
                verdict = native[field]

                assert verdict in {
                    "YES", "NO", "UNKNOWN"
                }

                ledger.append({
                    "op": op,
                    "verdict": verdict,
                    "source": "CYCLEGRPO_NATIVE_V14B",
                    "phase": "E3C_PRECOMPUTED",
                    "artifact_sha256":
                        bridge_report[
                            "native_decisions_sha256"
                        ]
                })

            stats["native_verified"] += 1

            stats["native_eligible"] += int(
                native["eligible"]
            )

        else:
            assert native["routing_status"] == "NOT_ROUTED"
            stats["native_not_routed"] += 1

        node = {
            "candidate_id": cid,
            "instance_id": cid,
            "role": "baseline",
            "query_id": qid,
            "box_xyxy": c["box_xyxy"],
            "confidence": c["confidence"],
            "view_id": c["view_id"],
            "view_provenance": [c["view_id"]],
            "detector_provenance": provenance,
            "native_query_index":
                provenance["native_query_index"],

            # C1 is not silently fabricated.
            "thu_features": {
                "status": "PENDING_EXACT_FEATURE_BINDING"
            },

            # Historical evidence must not be counted
            # as free observations in a live B7 run.
            "cached_native_evidence": ledger,

            "live_evidence": []
        }

        by_id[cid] = node
        nodes.append(node)

        stats["baseline_nodes"] += 1

    graph = {
        "schema": "unicount_shared_graph_e7_v1",
        "query_id": qid,
        "query_text": r["query_text"],
        "image_path": r["image_path"],
        "image_sha256": r["image_sha256"],
        "baseline_count": r["baseline_count"],
        "nodes": nodes,
        "edges": [],
        "query_evidence": [],
        "uses_gt": False,
        "count_predictions_modified": False,
        "live_actions_executed": 0
    }

    assert len(nodes) == r["baseline_count"]

    graphs.append(graph)

    # --------------------------------------------------
    # Historical R6 replay: validate exact identities.
    # This is deliberately separate from live graph.
    # --------------------------------------------------

    old = r6_index[qid]

    trace_path = Path(old["trace_file"])

    record = {
        "query_id": qid,
        "source": "R6_HISTORICAL_REPLAY",
        "trace_file": str(trace_path),
        "operational_use_authorized": False
    }

    try:
        assert old["query_text"] == r["query_text"]
        assert old["baseline"] == len(nodes)

        trace = load(trace_path)

        runs = find_t11(trace)

        assert len(runs) == 1, (
            f"Expected one T11 trace, got {len(runs)}"
        )

        run = runs[0]

        assert run["gt_used"] is False
        assert run["query_id"] == qid

        pool = run["final_candidate_pool"]

        old_base = pool["baseline"]

        historical_ids = {
            c["candidate_id"] for c in old_base
        }

        assert len(historical_ids) == len(old_base)
        assert historical_ids == set(by_id)

        for c in old_base:
            node = by_id[c["candidate_id"]]

            assert c["box_xyxy"] == node["box_xyxy"]
            assert c["view_id"] == node["view_id"]

            old_index = (
                c["provenance"]["detector_extra"]
                ["native_query_index"]
            )

            assert old_index == node["native_query_index"]

        rescue = pool.get("rescue", [])

        rescue_ids = {
            c["candidate_id"] for c in rescue
        }

        assert len(rescue_ids) == len(rescue)
        assert not historical_ids & rescue_ids

        all_ids = historical_ids | rescue_ids

        unary_events = []
        pair_events = []

        for e in run["observed_events"]:

            op = e["op"]

            if op == "PAIR_IDENTITY":

                assert e["a"] in all_ids
                assert e["b"] in all_ids

                assert e["relation"] in {
                    "SAME", "DIFFERENT", "UNKNOWN"
                }

                pair_events.append({
                    "a": e["a"],
                    "b": e["b"],
                    "relation": e["relation"]
                })

            elif op in {
                "REGION_SEMANTIC",
                "REGION_WHOLE"
            }:
                assert e["candidate_id"] in all_ids

                assert e["verdict"] in {
                    "YES", "NO", "UNKNOWN"
                }

                unary_events.append({
                    "candidate_id": e["candidate_id"],
                    "op": op,
                    "verdict": e["verdict"]
                })

        record.update({
            "status": "EXACT_BASELINE_BINDING_PASS",
            "trace_sha256": sha(trace_path),
            "baseline_matches": len(old_base),
            "historical_rescue_candidates": rescue,
            "unary_events": unary_events,
            "pair_events": pair_events,
            "t11_keys": sorted(run),
            "trace_keys": sorted(trace)
        })

        stats["r6_exact_join_queries"] += 1
        stats["r6_exact_join_candidates"] += len(old_base)
        stats["r6_rescue_candidates"] += len(rescue)
        stats["r6_unary_events"] += len(unary_events)
        stats["r6_pair_events"] += len(pair_events)

    except Exception as e:

        record.update({
            "status": "HOLD_BINDING",
            "reason": repr(e)
        })

        stats["r6_binding_hold"] += 1

    replay.append(record)

    print(
        r["query_text"],
        "| nodes:", len(nodes),
        "| native:", sum(
            bool(x["cached_native_evidence"])
            for x in nodes
        ),
        "| R6:", record["status"]
    )

# ======================================================
# 5. Freeze graph and historical evidence separately
# ======================================================

assert len(graphs) == 8

assert stats["baseline_nodes"] == 608
assert stats["native_verified"] == 64
assert stats["native_eligible"] == 47
assert stats["native_not_routed"] == 544

graph_path = out / "shared_graph_e7_v1.json"

replay_path = out / "historical_r6_evidence.json"

save_locked(graph_path, graphs)
save_locked(replay_path, replay)

report = {
    "status": "E7_SHARED_GRAPH_INITIALIZED",
    "queries": len(graphs),
    **dict(stats),
    "shared_graph_sha256": sha(graph_path),
    "historical_replay_sha256": sha(replay_path),
    "conflict_policy_tests": "PASS",
    "thu_feature_binding_complete": False,
    "loc_v7_v75_binding_complete": False,
    "native_pairwise_executed": False,
    "live_active_loop_executed": False,
    "gt_used": False,
    "new_gpu_calls": 0
}

save_locked(
    out / "shared_graph_report.json",
    report
)

print(json.dumps(report, indent=2))

print("E7.1C.1 GRAPH INITIALIZATION PASS")
