"""Failure and safety tests for T11 CPU replay.

Synthetic data only. No GPU or real Qwen.
"""

from copy import deepcopy

import pytest

from countlab.integrations.thu_t11_replay_loop import (
    run_t11_replay,
)
from countlab.method.t03_contract_v1 import T03ContractError


def make_pool(n=1):
    candidates = []
    for i in range(1, n + 1):
        x = (i - 1) * 40
        candidates.append({
            "candidate_id": f"b{i}",
            "view_id": "full",
            "box_xyxy": [x, 0, x + 20, 20],
            "confidence": 0.9,
        })

    return {
        "schema": "countlab_candidate_pool_v1",
        "image_id": "failure-image",
        "query_id": "failure-query",
        "query_text": "chair",
        "baseline_count": n,
        "baseline": candidates,
        "rescue": [],
        "identity_edges": [],
    }


def make_bank(records=None):
    return {
        "schema": "countlab_t10_replay_bank_v0",
        "image_id": "failure-image",
        "query_id": "failure-query",
        "evidence_origin": "SYNTHETIC",
        "records": records if records is not None else [],
    }


def unary(op, cid, verdict):
    return {
        "action": {"type": op, "candidate_id": cid},
        "event": {
            "op": op,
            "candidate_id": cid,
            "verdict": verdict,
            "evidence_ref": f"{op}:{cid}",
        },
    }


def recovery(candidate):
    return {
        "action": {
            "type": "RECOVER_VIEW",
            "view_id": "tile-01",
        },
        "rescues": [candidate],
    }


def test_01_missing_evidence_abstains():
    result = run_t11_replay(
        make_pool(), make_bank(), max_actions=4,
    )

    assert result["actions_attempted"] == 2
    assert result["observed_event_count"] == 0
    assert result["final_t09_result"]["decision"] == "ABSTAIN"
    assert result["final_t09_result"]["count"] is None
    assert all(
        step["execution_status"] == "MISSING_REPLAY_RECORD"
        for step in result["action_trace"]
    )


def test_02_missing_recovery_never_certifies_zero():
    result = run_t11_replay(
        make_pool(0),
        make_bank(),
        recovery_views=["tile-01"],
    )

    assert result["actions_attempted"] == 1
    assert result["final_t09_result"]["decision"] == "ABSTAIN"
    assert result["final_t09_result"]["count"] is None
    assert result["scene_zero_certified"] is False
    assert result["original_baseline_count"] == 0


def test_03_duplicate_recovery_id_rejected():
    # Empty pool ensures T08 actually requests recovery.
    # Two recovered proposals intentionally share the same ID.
    record = recovery({
        "candidate_id": "r1",
        "view_id": "tile-01",
        "box_xyxy": [10, 10, 30, 30],
    })

    record["rescues"].append({
        "candidate_id": "r1",
        "view_id": "tile-01",
        "box_xyxy": [40, 40, 60, 60],
    })

    bank = make_bank([record])

    with pytest.raises(
        T03ContractError,
        match="duplicate candidate ID",
    ):
        run_t11_replay(
            make_pool(0),
            bank,
            recovery_views=["tile-01"],
            max_actions=3,
        )

def test_04_invalid_recovery_box_rejected():
    bank = make_bank([
        recovery({
            "candidate_id": "r1",
            "view_id": "tile-01",
            "box_xyxy": [10, 10, 10, 20],
        })
    ])

    with pytest.raises(T03ContractError):
        run_t11_replay(
            make_pool(0),
            bank,
            recovery_views=["tile-01"],
        )


def test_05_zero_budget_executes_no_actions():
    result = run_t11_replay(
        make_pool(),
        make_bank(),
        max_actions=0,
    )

    assert result["actions_attempted"] == 0
    assert result["observed_event_count"] == 0
    assert result["policy_stop_reason"] == (
        "ACTION_BUDGET_EXHAUSTED"
    )
    assert result["final_t09_result"]["decision"] == "ABSTAIN"


def test_06_hidden_manifest_answers_ignored():
    pool = make_pool()
    pool["baseline"][0]["evidence"] = {
        "semantic": "YES",
        "whole_instance": "YES",
    }

    result = run_t11_replay(
        pool, make_bank(), max_actions=4,
    )

    assert result["observed_event_count"] == 0
    assert result["final_t09_result"]["decision"] == "ABSTAIN"
    assert result["final_t09_result"]["count"] is None


def test_07_gt_leak_rejected():
    bank = make_bank()
    bank["metadata"] = {"gt_count": 99}

    with pytest.raises(ValueError, match="GT"):
        run_t11_replay(make_pool(), bank)


def test_08_two_distinct_objects_count_two():
    records = []

    for cid in ("b1", "b2"):
        records.append(unary("REGION_SEMANTIC", cid, "YES"))
        records.append(unary("REGION_WHOLE", cid, "YES"))

    records.append({
        "action": {
            "type": "PAIR_IDENTITY",
            "a": "b1",
            "b": "b2",
        },
        "event": {
            "op": "PAIR_IDENTITY",
            "a": "b1",
            "b": "b2",
            "relation": "DIFFERENT",
            "evidence_ref": "pair:b1:b2",
        },
    })

    result = run_t11_replay(
        make_pool(2),
        make_bank(records),
        max_actions=8,
    )

    assert result["actions_attempted"] == 5
    assert result["observed_event_count"] == 5
    assert result["final_t09_result"]["decision"] == "K"
    assert result["final_t09_result"]["count"] == 2
    assert result["model_calls_executed_by_t11"] == 0


def test_09_recovery_with_exhausted_budget_abstains():
    bank = make_bank([
        recovery({
            "candidate_id": "r1",
            "view_id": "tile-01",
            "box_xyxy": [10, 10, 30, 30],
        })
    ])

    result = run_t11_replay(
        make_pool(0),
        bank,
        recovery_views=["tile-01"],
        max_actions=1,
    )

    assert result["replayed_recovery_candidates"] == 1
    assert result["actions_attempted"] == 1
    assert result["observed_event_count"] == 0
    assert result["policy_stop_reason"] == (
        "ACTION_BUDGET_EXHAUSTED"
    )
    assert result["final_t09_result"]["decision"] == "ABSTAIN"

