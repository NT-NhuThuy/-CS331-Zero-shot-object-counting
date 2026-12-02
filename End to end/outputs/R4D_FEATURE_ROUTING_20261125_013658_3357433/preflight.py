import os
import json
import copy

from pathlib import Path

from active_adapter import original, policy, snapshot

from feature_policy import (
    candidate_risk,
    rerank,
    plan_next_action
)

work = Path(os.environ["WORK"])
r4b = Path(os.environ["R4B"])

print("=== 1. SYNTHETIC POLICY TEST ===")

a = {
    "a3_score": 0.99,
    "v4_contribution": 1.01
}

b = {
    "a3_score": 0.4,
    "v4_contribution": 0.3
}

assert candidate_risk(b) > candidate_risk(a)

slots = [
    (
        1.5,
        {"type": "REGION_SEMANTIC", "candidate_id": "a"},
        "ORIGINAL"
    ),
    (
        1.4,
        {"type": "REGION_SEMANTIC", "candidate_id": "b"},
        "ORIGINAL"
    )
]

pool = {
    "query_id": "synthetic_only",
    "metadata": {
        "r4b_live_c1": {
            "v4_status": "PASS",
            "per_candidate": {"a": a, "b": b}
        }
    }
}

assert rerank(slots, pool)[0][1]["candidate_id"] == "b"

# Incomplete coverage must preserve original order.
del pool["metadata"]["r4b_live_c1"]["per_candidate"]["b"]

assert rerank(slots, pool) == slots

print("SYNTHETIC RANKING TEST PASS")

print("\n=== 2. REAL R4B INITIAL GRAPH CHECK ===")

results = []

views = [
    "g2_r0_c0",
    "g2_r0_c1",
    "g2_r1_c0",
    "g2_r1_c1"
]

for path in sorted(
    (r4b / "live/per_query").glob("*.json")
):

    run = json.loads(path.read_text())["t11_run"]

    pool = copy.deepcopy(
        run["final_candidate_pool"]
    )

    # Restore initial candidate graph.
    pool["rescue"] = []
    pool["identity_edges"] = []

    graph = snapshot(pool, [])
    before = copy.deepcopy(graph)

    old = original.plan_next_action(
        graph,
        policy,
        available_recovery_views=views,
        history=[]
    )

    new = plan_next_action(
        graph,
        policy,
        available_recovery_views=views,
        history=[]
    )

    assert graph == before
    assert old["budget"] == new["budget"]

    old_action = old["selected_action"]
    new_action = new["selected_action"]

    c1 = graph["metadata"]["r4b_live_c1"]

    record = {
        "query_id": run["query_id"],
        "baseline_count": pool["baseline_count"],
        "a3_query_score": c1["a3_query_score"],
        "original_action": old_action,
        "experimental_action": new_action,
        "changed": old_action != new_action,
        "experimental_reason": new["reason"],
        "budget_preserved": True
    }

    results.append(record)

    print(json.dumps(record, indent=2))

assert len(results) == 3

summary = {
    "status": "EXPERIMENTAL_PREFLIGHT_PASS",
    "queries": len(results),
    "changed_initial_actions": sum(
        r["changed"] for r in results
    ),
    "original_policy_preserved": True,
    "calibration_used": False,
    "new_model_calls": 0,
    "gt_used": False,
    "g0": "HOLD",
    "full_unicount_certified": False,
    "results": results
}

(work / "r4d_report.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))
print("R4D EXPERIMENTAL POLICY PREFLIGHT PASS")
