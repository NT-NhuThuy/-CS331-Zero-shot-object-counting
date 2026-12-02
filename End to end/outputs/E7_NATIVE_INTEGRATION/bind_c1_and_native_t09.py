import os
import re
import json
import math
import hashlib

from copy import deepcopy
from pathlib import Path
from collections import Counter

from countlab.method.t03_contract_v1 import (
    validate_candidate_pool
)

from countlab.method.joint_solver_v2 import (
    validate_event_contract
)

from countlab.method.t09_delivery_v1 import (
    run_t09_delivery
)

out = Path(os.environ["E7"]).resolve()

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

def save_locked(p, obj):

    raw = json.dumps(
        obj,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False
    ) + "\n"

    if p.exists():
        assert p.read_text() == raw, (
            f"Frozen artifact conflict: {p}"
        )
    else:
        p.write_text(raw)

def valid_hash(value):
    return (
        isinstance(value, str)
        and re.fullmatch(r"[a-f0-9]{64}", value)
        is not None
    )

# ======================================================
# 1. Verify frozen artifacts
# ======================================================

print("=== 1. VERIFY FROZEN E7 INPUTS ===")

gp = out / "shared_graph_e7_v1.json"

rp = out / "historical_r6_evidence.json"

lp = out / "loc_original_artifacts_8q.json"

graph_report = load(
    out / "shared_graph_report.json"
)

provider_report = load(
    out / "provider_binding_report.json"
)

assert sha(gp) == graph_report["shared_graph_sha256"]

assert sha(rp) == graph_report["historical_replay_sha256"]

assert sha(lp) == provider_report["loc_artifacts_sha256"]

assert sha(lp) == (
    "07ddf0ecc5db005023ae108d881423d995"
    "426c67db5c85d8e5bc52135d13e3cb"
)

assert graph_report["gt_used"] is False

assert provider_report["gt_used"] is False

graphs = load(gp)

replay = {
    r["query_id"]: r for r in load(rp)
}

loc = {
    r["query_id"]: r for r in load(lp)
}

assert len(graphs) == len(replay) == len(loc) == 8

assert {
    g["query_id"] for g in graphs
} == set(replay) == set(loc)

print("FROZEN E7 INPUTS PASS")

# ======================================================
# 2. Native evidence -> original T09 event contract
# ======================================================

def native_events(graph):

    events = []

    for node in graph["nodes"]:

        for ev in node["cached_native_evidence"]:

            op = ev["op"]

            assert op in {
                "REGION_SEMANTIC",
                "REGION_WHOLE"
            }

            verdict = ev["verdict"]

            assert verdict in {
                "YES", "NO", "UNKNOWN"
            }

            fingerprint = "|".join([
                graph["query_id"],
                node["candidate_id"],
                op,
                verdict,
                ev["artifact_sha256"]
            ])

            ref = "native_v14b:" + hashlib.sha256(
                fingerprint.encode()
            ).hexdigest()

            events.append({
                "op": op,
                "candidate_id": node["candidate_id"],
                "verdict": verdict,
                "evidence_ref": ref
            })

    refs = [e["evidence_ref"] for e in events]

    assert len(refs) == len(set(refs))

    validate_event_contract(events)

    return events

# ======================================================
# 3. Bind original C1 features
# ======================================================

print("\n=== 2. EXACT C1 FEATURE BINDING ===")

stats = Counter()

bound_graphs = []

solver_inputs = []

for original_graph in graphs:

    g = deepcopy(original_graph)

    qid = g["query_id"]

    old = replay[qid]

    assert old["status"] == (
        "EXACT_BASELINE_BINDING_PASS"
    )

    trace_path = Path(old["trace_file"])

    assert sha(trace_path) == old["trace_sha256"]

    trace = load(trace_path)

    run = trace["t11_run"]

    assert run["query_id"] == qid
    assert run["gt_used"] is False

    pool = deepcopy(run["final_candidate_pool"])

    assert not pool["rescue"]

    validate_candidate_pool(pool)

    f = pool["metadata"]["r4b_live_c1"]

    assert f["query_text"] == g["query_text"]

    assert f["image_sha256"] == g["image_sha256"]

    assert f["same_filter"] is True

    assert f["official_count"] == g["baseline_count"]

    assert f["native_count"] == g["baseline_count"]

    assert f["scope"] == "BASELINE_FULL_VIEW_ONLY"

    assert f["a3_raw_proposals"] == 900

    assert f["v4_status"] == "PASS"

    assert math.isfinite(f["a3_query_score"])

    assert math.isfinite(f["clip_cosine"])

    assert 0 <= f["a3_query_score"] <= 1

    # Verify detector raw-output binding.
    full_runs = [
        d for d in trace["model_detector_runs"]
        if d["view_id"] == "full"
    ]

    assert len(full_runs) == 1

    full = full_runs[0]

    assert f["second_stage_raw_sha256"] == (
        full["second_stage_raw_sha256"]
    )

    assert valid_hash(
        f["detector_protocol_sha256"]
    )

    for key in (
        "a3_checkpoint_sha256",
        "clip_weight_sha256",
        "normalization_sha256",
        "v4_checkpoint_sha256"
    ):
        assert valid_hash(f["provenance"][key])

    features = f["per_candidate"]

    nodes = {
        n["candidate_id"]: n
        for n in g["nodes"]
    }

    base = {
        c["candidate_id"]: c
        for c in pool["baseline"]
    }

    assert len(nodes) == len(g["nodes"])
    assert len(base) == len(pool["baseline"])

    assert set(features) == set(nodes) == set(base)

    for cid, feature in features.items():

        node = nodes[cid]

        source_candidate = base[cid]

        assert source_candidate["box_xyxy"] == (
            node["box_xyxy"]
        )

        raw_index = source_candidate[
            "provenance"
        ]["detector_extra"]["native_query_index"]

        assert raw_index == node["native_query_index"]

        assert 0 <= raw_index < 900

        # If the feature payload explicitly exports
        # the raw index, verify that too.
        for key in (
            "native_query_index",
            "raw_query_index"
        ):
            if key in feature:
                assert feature[key] == raw_index

        a3 = feature["a3_score"]

        v4 = feature["v4_contribution"]

        assert math.isfinite(a3)

        assert math.isfinite(v4)

        assert 0 <= a3 <= 1

        assert v4 >= 0

        node["thu_features"] = {
            "status": "FROZEN_EXACT_ID_BOUND",
            "source": "R4E_LIVE_C1_FROZEN_TRACE",
            "trace_sha256": old["trace_sha256"],
            "native_query_index": raw_index,
            "a3_score": a3,
            "v4_contribution": v4,
            "original_feature": feature
        }

        stats["c1_bound_candidates"] += 1

    g["thu_query_features"] = {
        "a3_query_score": f["a3_query_score"],
        "clip_cosine": f["clip_cosine"],
        "r4e_recovery_prior": f["r4e_recovery_prior"],
        "detector_protocol_sha256":
            f["detector_protocol_sha256"],
        "second_stage_raw_sha256":
            f["second_stage_raw_sha256"],
        "provenance": f["provenance"],
        "calibration_used": f["calibration_used"],
        "source": "FROZEN_HISTORICAL_FEATURES"
    }

    # Preserve Loc artifacts separately from
    # operational observations.
    g["loc_historical_artifacts"] = loc[qid]

    g["loc_live_provider_bound"] = False

    g["live_active_loop_executed"] = False

    events = native_events(g)

    assert len(events) == 16

    stats["native_events"] += len(events)

    # Keep historical native events in a replay-only
    # input, never as free live observations.
    solver_inputs.append({
        "query_id": qid,
        "manifest": pool,
        "events": events,
        "fallback_count": g["baseline_count"],
        "execution_mode": "FIXED_EVIDENCE_REPLAY",
        "operational_use_authorized": False,
        "gt_used": False
    })

    bound_graphs.append(g)

    stats["queries_bound"] += 1

    print(
        g["query_text"],
        "| C1 bound:", len(features),
        "| native events:", len(events),
        "| V7 route:",
        loc[qid]["v7_query_evidence"]["route"]
    )

assert stats["queries_bound"] == 8

assert stats["c1_bound_candidates"] == 608

assert stats["native_events"] == 128

print("C1 EXACT FEATURE BINDING PASS")

# ======================================================
# 4. Freeze newly bound graph
# ======================================================

new_graph = out / "shared_graph_e7_v2.json"

inputs_path = out / "native_t09_replay_inputs.json"

save_locked(new_graph, bound_graphs)

save_locked(inputs_path, solver_inputs)

print("\n=== 3. NATIVE T09 EVENT CONTRACT PASS ===")

# ======================================================
# 5. Execute original T09 solver
# ======================================================

print("\n=== 4. ORIGINAL T09 NATIVE EVIDENCE REPLAY ===")

results = []

for x in solver_inputs:

    pool = x["manifest"]

    fallback = x["fallback_count"]

    before = run_t09_delivery(
        deepcopy(pool),
        [],
        fallback_count=fallback,
        config=None
    )

    after = run_t09_delivery(
        deepcopy(pool),
        deepcopy(x["events"]),
        fallback_count=fallback,
        config=None
    )

    for result in (before, after):

        assert result["decision"] in {
            "ZERO", "K", "ABSTAIN"
        }

    row = {
        "query_id": x["query_id"],
        "baseline": fallback,
        "native_events": len(x["events"]),

        "before": {
            "decision": before["decision"],
            "count": before["count"],
            "fallback":
                before["evaluation_fallback_count"],
            "blocking_issues":
                before["blocking_issues"]
        },

        "after": {
            "decision": after["decision"],
            "count": after["count"],
            "fallback":
                after["evaluation_fallback_count"],
            "blocking_issues":
                after["blocking_issues"]
        },

        "execution_mode":
            "NATIVE_FIXED_EVIDENCE_T09_REPLAY",

        "gt_used": False,

        "active_loop_executed": False
    }

    results.append(row)

    stats["solver_queries"] += 1

    stats["decision_changed"] += int(
        before["decision"] != after["decision"]
    )

    stats["fallback_changed"] += int(
        before["evaluation_fallback_count"]
        != after["evaluation_fallback_count"]
    )

    print(
        pool["query_text"],
        "| before:", before["decision"],
        "| after:", after["decision"],
        "| fallback:",
        before["evaluation_fallback_count"],
        "->",
        after["evaluation_fallback_count"]
    )

assert len(results) == 8

result_path = out / "native_t09_replay_results.json"

save_locked(result_path, results)

# ======================================================
# 6. Final integration preflight report
# ======================================================

report = {
    "status": "E7_C1_NATIVE_T09_REPLAY_COMPLETE",
    **dict(stats),

    "shared_graph_sha256": sha(new_graph),

    "replay_inputs_sha256": sha(inputs_path),

    "solver_results_sha256": sha(result_path),

    "c1_feature_binding_complete": True,

    "native_event_contract_validated": True,

    "original_t09_executed": True,

    "loc_live_v7_bound": False,

    "loc_live_v75_bound": False,

    "native_pairwise_executed": False,

    "live_active_loop_executed": False,

    "operational_count_correction_authorized": False,

    "gt_used": False,

    "new_gpu_calls": 0
}

save_locked(
    out / "c1_native_t09_report.json",
    report
)

print("\n=== 5. E7.2A REPORT ===")

print(json.dumps(report, indent=2))

print("E7.2A C1 NATIVE T09 REPLAY PASS")
