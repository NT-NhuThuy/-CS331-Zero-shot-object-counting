import os
import sys
import json
import copy
import hashlib
import importlib.util

from pathlib import Path
from collections import defaultdict

from countlab.method.t03_contract_v1 import (
    validate_candidate_pool
)

from countlab.method.joint_solver_v2 import (
    validate_event_contract
)

from countlab.method.t09_delivery_v1 import (
    run_t09_delivery
)

from c3_bridge import attach_c3

source = Path(os.environ["R34"]) / "source"
work = Path(os.environ["WORK"])

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

original_path = source / "thu_t08_original.py"
policy_path = source / "policy.json"

assert sha(original_path) == (
    "c564cb36613457e84ed6649f6803719362715"
    "b25062b84ea2320ef21e88a071f"
)

assert sha(policy_path) == (
    "fe25a758731f754609f7950ee3a4dba422"
    "55e499bdfcb6d130cb92c1c2f3fdc9"
)

name = "countlab.method.thu_t08_archived_20261120"

spec = importlib.util.spec_from_file_location(
    name,
    original_path
)

original = importlib.util.module_from_spec(spec)
sys.modules[name] = original
spec.loader.exec_module(original)

policy = json.loads(policy_path.read_text())

print("ORIGINAL T08 SOURCE AND POLICY PASS")

def snapshot(pool, events):

    validate_event_contract(events)

    graph = copy.deepcopy(pool)

    by_id = {
        c["candidate_id"]: c
        for role in ("baseline", "rescue")
        for c in graph[role]
    }

    unary = defaultdict(set)
    pairs = defaultdict(set)
    refs = defaultdict(list)

    for e in events:

        if e["op"] == "PAIR_IDENTITY":

            key = tuple(sorted((e["a"], e["b"])))

            pairs[key].add(e["relation"])
            refs[key].append(e["evidence_ref"])

        else:

            field = {
                "REGION_SEMANTIC": "semantic",
                "REGION_WHOLE": "whole_instance"
            }[e["op"]]

            key = (e["candidate_id"], field)

            unary[key].add(e["verdict"])
            refs[key].append(e["evidence_ref"])

    for (cid, field), values in unary.items():

        c = by_id[cid]

        c.setdefault("evidence", {})[field] = (
            next(iter(values))
            if len(values) == 1
            else "UNKNOWN"
        )

        c["evidence_refs"] = list(dict.fromkeys(
            c.get("evidence_refs", [])
            + refs[(cid, field)]
        ))

    assert not graph["identity_edges"]

    graph["identity_edges"] = [
        {
            "a": a,
            "b": b,
            "relation": (
                next(iter(values))
                if len(values) == 1
                else "UNKNOWN"
            ),
            "evidence_refs": refs[(a, b)]
        }
        for (a, b), values in sorted(pairs.items())
    ]

    validate_candidate_pool(graph)

    return graph


def plan_adapter(
    pool,
    *,
    observed_events,
    history,
    recovery_views,
    max_actions,
    max_pair_actions
):

    assert max_actions == policy["max_steps"]

    assert max_pair_actions >= policy["max_qwen_calls"]

    # Reconstruct observed graph for original T08.
    graph = snapshot(pool, observed_events)

    # Original C3 runs after each observation.
    strict = run_t09_delivery(
        pool,
        observed_events,
        fallback_count=pool["baseline_count"]
    )

    c3 = attach_c3({
        "query_id": pool["query_id"],
        "gt_used": False,
        "final_candidate_pool": pool,
        "observed_events": observed_events,
        "final_t09_result": strict
    })

    # Call original T08 without modifying its ranking.
    plan = original.plan_next_action(
        graph,
        policy,
        available_recovery_views=list(recovery_views),
        history=history
    )

    action = plan["selected_action"]

    audit = {
        "query_id": pool["query_id"],
        "step": len(history),
        "event_count": len(observed_events),
        "baseline_count": pool["baseline_count"],
        "rescue_count": len(pool["rescue"]),
        "selected_action": action,
        "reason": plan["reason"],
        "budget": plan["budget"],
        "fqie_count": c3["fqie"]["count"],
        "safe_iic_eligible": c3["safe_iic"]["eligible"],
        "safe_iic_components": len(
            c3["safe_iic"]["components"]
        ),
        "strict_decision": strict["decision"],
        "fallback": strict[
            "evaluation_fallback_count"
        ]
    }

    with (work / "planner_steps.jsonl").open("a") as f:
        f.write(json.dumps(audit) + "\n")

    print("R4A STEP:", json.dumps(audit), flush=True)

    return {
        "status": (
            "STOP"
            if action["type"] == "STOP"
            else "CONTINUE"
        ),
        "action": action,
        "reason": plan["reason"]
    }
