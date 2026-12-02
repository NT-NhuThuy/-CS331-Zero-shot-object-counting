import os
import sys
import json
import time
import hashlib

from pathlib import Path
from copy import deepcopy

root = Path(os.environ["ROOT"])
out = Path(os.environ["E7"])

images = Path(os.environ["FSC_IMAGES"]).resolve()

sys.path.insert(
    0,
    str(
        root / "outputs/E3_THUY_STANDALONE/original"
    )
)

sys.path.insert(
    0,
    str(
        root / "outputs/"
        "R4F_JOINT_RECONCILIATION_20261125_015459_3364512"
    )
)

from joint_reconciliation import audit

from countlab.integrations import thu_t11_live_loop

from countlab.method.t09_delivery_v1 import (
    run_t09_delivery
)

from countlab.method.t03_contract_v1 import (
    validate_candidate_pool
)

from e7_integrated_executor import (
    E7IntegratedExecutor
)

from e7_active_policy_full import build_policy
from e7_risk_recovery import rank_recovery_views


def load(p):
    return json.loads(Path(p).read_text())


def jsonl(p):

    return [
        json.loads(s)
        for s in Path(p).read_text().splitlines()
        if s.strip()
    ]


def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()


mode = sys.argv[1]

assert mode in {"preflight", "live"}

e2a = root / "outputs/E2A_LOC_V7_FSC1301"

r6 = root / "outputs/R6_ENGINEERING_V1_FSC1301"

rp = e2a / "pilot_inputs.jsonl"

assert sha(rp) == (
    "b40e4c15d669bb9395b70225fb9862a3f8"
    "afff2f4874a7db265e19e2aecca7f3"
)

roster = {
    r["query_id"]: r
    for r in jsonl(rp)
}

historical = {
    r["query_id"]: r
    for r in jsonl(
        r6 / "predictions_1301.jsonl"
    )
}

assert len(roster) == len(historical) == 1301

input_manifest_path = out / "e7_full_input_manifest_zero_v2.json"

input_manifest = load(input_manifest_path)

assert input_manifest["gt_used"] is False

cohort = os.environ["E7_COHORT"]

assert cohort in {"pilot", "full"}

if cohort == "full":

    assert input_manifest["full_ready"] is True

cases = input_manifest[cohort]

assert len(cases) == (
    32 if cohort == "pilot" else 1301
)

old_manifest = load(
    out / "e7_full_input_manifest.json"
)

restored_ids = {
    item["query_id"]
    for item in old_manifest["c1_blocked"]
}

cases = [
    case for case in cases
    if case["query_id"] in restored_ids
]

assert len(cases) == 28

for name, source in input_manifest["sources"].items():

    assert sha(source["path"]) == source["sha256"], name

v7_all = {
    r["query_id"]: r
    for r in jsonl(
        input_manifest["sources"]["v7"]["path"]
    )
}

v75_all = {
    r["query_id"]: r
    for r in jsonl(
        input_manifest["sources"]["v75"]["path"]
    )
}

assert set(v7_all) == set(v75_all) == set(roster)

print("COHORT:", cohort)
print("QUERY COUNT:", len(cases))
print("FULL EVIDENCE SOURCE HASH PASS")

result_dir = out / "empty_graph_preflight_v2"

result_dir.mkdir(exist_ok=True)

reports = []

for case in cases:

    started = time.monotonic()

    qid = case["query_id"]
    row = roster[qid]

    path = result_dir / (qid + ".json")

    if mode == "live" and path.exists():

        reports.append(load(path))

        print("RESUME COMPLETED QUERY:", qid)

        continue

    print("\n=== INTEGRATED QUERY ===")

    print(row["query_text"], qid)

    old = historical[qid]

    trace_path = Path(old["trace_file"])

    historical_trace = load(trace_path)

    run = historical_trace["t11_run"]

    assert run["gt_used"] is False
    assert run["query_id"] == qid

    pool = deepcopy(
        run["final_candidate_pool"]
    )

    # Start with the original baseline only.
    # Historical rescue/event evidence is not injected.
    pool["rescue"] = []

    assert pool["baseline_count"] == row["baseline_count"]

    assert pool["metadata"]["image_sha256"] == (
        row["image_sha256"]
    )

    assert pool["query_text"] == row["query_text"]

    base = {
        c["candidate_id"]: c
        for c in pool["baseline"]
    }

    original = {
        c["candidate_id"]: c
        for c in row["candidates"]
    }

    assert set(base) == set(original)

    for cid in base:

        assert base[cid]["box_xyxy"] == (
            original[cid]["box_xyxy"]
        )

        assert base[cid]["view_id"] == "full"

        a = base[cid]["provenance"]["detector_extra"]
        b = original[cid]["provenance"]["detector_extra"]

        assert a["native_query_index"] == (
            b["native_query_index"]
        )

        assert base[cid]["evidence"]["semantic"] == "UNKNOWN"

        assert base[cid]["evidence"]["whole_instance"] == "UNKNOWN"

    features = pool["metadata"]["r4b_live_c1"]

    assert features["same_filter"] is True

    assert features["image_sha256"] == row["image_sha256"]

    assert features["query_text"] == row["query_text"]

    assert set(features["per_candidate"]) == set(base)

    assert (
        features["v4_status"] == "PASS"
        or (
            row["baseline_count"] == 0
            and not base
            and not features["per_candidate"]
            and features["v4_status"]
                == "EMPTY_GRAPH_NOT_APPLICABLE"
        )
    ), "Invalid V4 status"

    validate_candidate_pool(pool)

    baseline_runs = [
        d for d in historical_trace["model_detector_runs"]
        if d["view_id"] == "full"
    ]

    assert len(baseline_runs) == 1

    assert features["second_stage_raw_sha256"] == (
        baseline_runs[0]["second_stage_raw_sha256"]
    )

    assert sha(trace_path) == case["trace_sha256"]

    a = v7_all[qid]
    b = v75_all[qid]

    assert a["gt_used"] is False
    assert b["gt_used"] is False

    assert a["baseline_count"] == row["baseline_count"]
    assert b["baseline"] == row["baseline_count"]

    v7 = {
        "observations": [],
        "target_evidence": a["target_evidence"],
        "count_proposal": a["v7_count"],
        "route": a["v7_route"],
        "reason": a["v7_reason"],
        "negative_text_count": a["neg_text_count"],
        "negative_exemplar_count":
            a["neg_text_exemplar_count"],
        "feedback_sha256": hashlib.sha256(
            json.dumps(
                a["feedback"],
                sort_keys=True
            ).encode()
        ).hexdigest(),
        "previous_qwen_calls": a["qwen_calls"],
        "previous_detector_forwards":
            a["detector_forward_calls"],
        "candidate_level_evidence_bound": False,
        "scene_zero_certified": False,
        "candidate_removal_authorized": False,
        "origin": "FROZEN_FULL_V7_QUERY_LEVEL",
        "v75": {
            "eligible": b["recovery_eligible"],
            "accepted": b["recovery_accepted"],
            "standalone_count":
                b["loc_v75_standalone"],
            "combined_count":
                b["loc_v7_plus_v75"],
            "origin": "FROZEN_FULL_V75_QUERY_LEVEL",
            "live_macro_executed": False
        },
        "gt_used": False
    }

    image_path = (
        images / row["image_path"]
    ).resolve()

    assert image_path.is_relative_to(images)

    executor = E7IntegratedExecutor(
        pool,
        image_path,
        run_id="E7_FULL_INTEGRATION:" + qid,
        max_recovery_views=1
    )

    context = {
        "v7": v7,
        "t09": None,
        "reconciliation": None,
        "ranking_audit": [],
        "recovery_count": 0
    }

    recovery_ranking_audit = []

    policy = build_policy(context)

    def plan_with_feedback(
        manifest,
        *,
        observed_events,
        history,
        recovery_views,
        max_actions,
        max_pair_actions
    ):

        latest = run_t09_delivery(
            deepcopy(manifest),
            deepcopy(observed_events),
            fallback_count=manifest["baseline_count"],
            config=None
        )

        # Reuse original R4F reconciliation
        # inside the active decision loop.
        reconciliation = audit({
            "model_detector_runs": (
                baseline_runs
                + executor.detector_runs
            ),
            "t11_run": {
                "query_id": qid,
                "gt_used": False,
                "final_candidate_pool": manifest,
                "observed_events": observed_events,
                "execution_log": executor.execution_log,
                "final_t09_result": latest
            }
        })

        context["t09"] = latest

        context["reconciliation"] = reconciliation

        context["recovery_count"] = (
            executor.recovery_count
        )

        ranked_views = rank_recovery_views(
            manifest,
            observed_events,
            recovery_views,
            executor.tile_lookup,
            executor.image_size
        )

        eligible_views = [
            ranked_views[0]["view_id"]
        ] if ranked_views else []

        ranking_record = {
            "step": len(history),
            "available_views": len(recovery_views),
            "selected_recovery_view":
                eligible_views[0] if eligible_views else None,
            "top5": ranked_views[:5],
            "gt_used": False
        }

        recovery_ranking_audit.append(ranking_record)

        print(
            "RISK RECOVERY RANKING:",
            json.dumps(ranking_record),
            flush=True
        )

        context["observed_events"] = deepcopy(
            observed_events
        )

        context["tile_lookup"] = executor.tile_lookup

        result = policy(
            manifest,
            observed_events=observed_events,
            history=history,
            recovery_views=eligible_views,
            max_actions=max_actions,
            max_pair_actions=max_pair_actions
        )

        print(
            "ACTIVE STEP:",
            len(history),
            "| strict:", latest["decision"],
            "| FQIE:", reconciliation["fqie_count"],
            "| action:", result.get("action"),
            "| reason:", result["reason"],
            flush=True
        )

        return result

    if mode == "preflight":

        first = plan_with_feedback(
            executor.manifest,
            observed_events=[],
            history=[],
            recovery_views=(
                executor.available_recovery_views
            ),
            max_actions=4,
            max_pair_actions=1
        )

        print(
            "C1 FEATURE BINDINGS:",
            len(features["per_candidate"])
        )

        print("V7 EVIDENCE AVAILABLE:", v7 is not None)

        print("FIRST PLAN:", first)

        print("PREFLIGHT PASS:", qid)

        continue

    original_planner = (
        thu_t11_live_loop.plan_next_action
    )

    try:

        thu_t11_live_loop.plan_next_action = (
            plan_with_feedback
        )

        result = thu_t11_live_loop.run_t11_live(
            executor,
            max_actions=4,
            max_pair_actions=1,
            solver_config=None
        )

    finally:

        thu_t11_live_loop.plan_next_action = (
            original_planner
        )

    assert result["gt_used"] is False

    assert result["actions_attempted"] <= 4

    assert executor.recovery_count <= 1

    final_reconciliation = audit({
        "model_detector_runs": (
            baseline_runs + executor.detector_runs
        ),
        "t11_run": result
    })

    native_calls = sum(
        log.get("generation_attempts", 0)
        for log in executor.execution_log
        if "native_result" in log
    )

    recovery_forwards = sum(
        log.get("detector_forward_calls", 0)
        for log in executor.execution_log
        if log.get("status") == "RECOVERY_COMPLETED"
    )

    summary = {
        "status": "E7_ACTIVE_QUERY_COMPLETE",
        "query_id": qid,
        "query_text": row["query_text"],
        "baseline": row["baseline_count"],
        "c1_features_bound": len(
            features["per_candidate"]
        ),
        "historical_feature_trace_sha256": sha(trace_path),
        "v7_preacquired_evidence": v7,
        "cohort": cohort,
        "input_manifest_sha256": sha(input_manifest_path),
        "evaluation_fallback_count":
            final_reconciliation["evaluation_fallback_count"],
        "v7_v75_proposal_count":
            v7["v75"]["combined_count"],
        "inference_mode":
            "REPLAY_ASSISTED_LIVE_ACTIVE",
        "actions_attempted": result["actions_attempted"],
        "native_generation_calls": native_calls,
        "recovery_views": executor.recovery_count,
        "recovery_detector_forwards": recovery_forwards,
        "rescue_candidates": len(
            executor.manifest["rescue"]
        ),
        "strict_decision":
            result["final_t09_result"]["decision"],
        "strict_count":
            result["final_t09_result"]["count"],
        "experimental_point_estimate":
            final_reconciliation[
                "engineering_count_experimental"
            ],
        "ranking_audit": context["ranking_audit"],
        "recovery_ranking_audit": recovery_ranking_audit,
        "final_reconciliation": final_reconciliation,
        "t11_run": result,
        "wall_seconds": time.monotonic() - started,
        "operational_count_correction_authorized": False,
        "benchmark_eligible": False,
        "gt_used": False
    }

    with path.open("x") as f:

        json.dump(
            summary, f,
            indent=2,
            allow_nan=False
        )

    reports.append(summary)

    print(
        json.dumps(
            {
                k: v for k, v in summary.items()
                if k not in {
                    "t11_run",
                    "ranking_audit",
                    "v7_preacquired_evidence"
                }
            },
            indent=2
        )
    )

if mode == "preflight":

    print("E7.2D INTEGRATED PREFLIGHT PASS")

else:

    final = {
        "status": "E7_FULL_INTEGRATION_INFERENCE_COMPLETE",
        "cohort": cohort,
        "inference_mode":
            "REPLAY_ASSISTED_LIVE_ACTIVE",
        "input_manifest_sha256": sha(input_manifest_path),
        "queries": len(reports),
        "live_t11_executed": True,
        "native_generation_calls": sum(
            r["native_generation_calls"]
            for r in reports
        ),
        "recovery_views": sum(
            r["recovery_views"]
            for r in reports
        ),
        "rescue_candidates": sum(
            r["rescue_candidates"]
            for r in reports
        ),
        "ranking_overrides": sum(
            a["changed"]
            for r in reports
            for a in r["ranking_audit"]
        ),
        "full_v75_macro_executed": False,
        "matched_cost_validated": False,
        "benchmark_eligible": False,
        "gt_used": False
    }

    report_path = (
        result_dir / "integrated_report.json"
    )

    if report_path.exists():
        assert load(report_path) == final
    else:
        report_path.write_text(
            json.dumps(final, indent=2) + "\n"
        )

    print(json.dumps(final, indent=2))

    print("E7.2D ACTIVE DIAGNOSTIC COMPLETE")
