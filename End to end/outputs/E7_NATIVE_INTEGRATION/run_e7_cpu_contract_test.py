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

from e7_active_policy import build_policy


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

assert mode == "cpu_test"

from e7_cpu_test_backend import install

install()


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

diag = load(
    out / "loc_provider_diagnostic_roster.json"
)

assert diag["gt_used"] is False

cases = [
    c for c in diag["cases"]
    if c["case"] in {
        "V7_NEG_TEXT_EXEMPLAR",
        "V75_RECOVERY_ACCEPTED"
    }
]

assert len(cases) == 2

acq_report = load(
    out / "loc_v7_live_acquisition_report.json"
)

feedback_report = load(
    out / "loc_v7_live_feedback_report.json"
)

acq_index = {
    r["query_id"]: r
    for r in acq_report["results"]
}

feedback_index = {
    r["query_id"]: r
    for r in feedback_report["results"]
}

import tempfile

result_dir = Path(tempfile.mkdtemp(
    prefix="integrated_cpu_contract_",
    dir=out
))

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

    assert features["v4_status"] == "PASS"

    validate_candidate_pool(pool)

    baseline_runs = [
        d for d in historical_trace["model_detector_runs"]
        if d["view_id"] == "full"
    ]

    assert len(baseline_runs) == 1

    assert features["second_stage_raw_sha256"] == (
        baseline_runs[0]["second_stage_raw_sha256"]
    )

    v7 = None

    if qid in acq_index:

        ap = (
            out / "loc_v7_live_acquisition"
            / (qid + ".json")
        )

        fp = (
            out / "loc_v7_live_feedback"
            / (qid + ".json")
        )

        assert sha(ap) == acq_index[qid]["artifact_sha256"]

        assert sha(fp) == feedback_index[qid]["artifact_sha256"]

        a = load(ap)
        f = load(fp)

        assert a["gt_used"] is False
        assert f["gt_used"] is False

        assert f["input_evidence_sha256"] == sha(ap)

        assert a["image_sha256"] == row["image_sha256"]

        assert f["image_sha256"] == row["image_sha256"]

        assert f["scene_zero_certified"] is False

        assert f["candidate_removal_authorized"] is False

        assert {
            x["candidate_id"]
            for x in a["candidate_observations"]
        }.issubset(base)

        v7 = {
            "observations": a["candidate_observations"],
            "target_evidence":
                a["original_evidence"]["target_evidence"],
            "count_proposal":
                f["routing"]["count_proposal"],
            "route": f["routing"]["route"],
            "previous_qwen_calls":
                a["qwen_calls_reported"],
            "previous_detector_forwards":
                f["detector_forward_calls"],
            "origin": "PREACQUIRED_REAL_E7_EVIDENCE"
        }

    image_path = (
        images / row["image_path"]
    ).resolve()

    assert image_path.is_relative_to(images)

    executor = E7IntegratedExecutor(
        pool,
        image_path,
        run_id="E7_INTEGRATED_PILOT_V1:" + qid,
        max_recovery_views=1
    )

    executor.origin = "INJECTED_TEST"

    executor.recovery_origin = "TEST_DOUBLE"

    context = {
        "v7": v7,
        "t09": None,
        "reconciliation": None,
        "ranking_audit": [],
        "recovery_count": 0
    }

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

        result = policy(
            manifest,
            observed_events=observed_events,
            history=history,
            recovery_views=recovery_views,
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

    assert result["qwen_origin"] == "INJECTED_TEST"

    assert result["recovery_origin"] == "TEST_DOUBLE"

    assert result["qwen_generation_attempts_logged"] == 0

    assert result["actions_attempted"] <= 4

    trace = result["action_trace"]

    assert len(trace) == result["actions_attempted"]

    assert [x["step"] for x in trace] == list(
        range(1, len(trace) + 1)
    )

    actions = [x["action"] for x in trace]

    from countlab.integrations.t10_replay_executor import (
        action_key
    )

    keys = [action_key(a) for a in actions]

    assert len(keys) == len(set(keys))

    assert sum(
        a["type"] == "PAIR_IDENTITY"
        for a in actions
    ) <= 1

    assert sum(
        a["type"] == "RECOVER_VIEW"
        for a in actions
    ) <= 1

    assert result["policy_stop_reason"]

    print("COMPLETE T11 ACTION HISTORY PASS")
    print("T11 BUDGET AND STOP GUARDS PASS")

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
        "status": "E7_CPU_TEST_QUERY_COMPLETE",
        "query_id": qid,
        "query_text": row["query_text"],
        "baseline": row["baseline_count"],
        "c1_features_bound": len(
            features["per_candidate"]
        ),
        "historical_feature_trace_sha256": sha(trace_path),
        "v7_preacquired_evidence": v7,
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
        "status": "E7_CPU_ACTIVE_LOOP_TEST_COMPLETE",
        "queries": len(reports),
        "live_t11_executed": False,
        "cpu_test_double_executed": True,
        "real_gpu_calls": 0,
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

    assert final["queries"] == 2

    assert final["native_generation_calls"] == 0

    print("CPU TEST ARTIFACTS:", result_dir)

    print("E7.2D FULL CPU ACTIVE LOOP PASS")
