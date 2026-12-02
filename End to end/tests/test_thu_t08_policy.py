"""Unit tests for T08 deterministic action policy.

CPU only. Synthetic data. No GPU, Qwen or GT access.
"""

from copy import deepcopy

import pytest

from countlab.method.thu_t08_policy import plan_next_action


def make_pool(two=False):
    candidates = [
        {
            "candidate_id": "b1",
            "view_id": "full",
            "box_xyxy": [0, 0, 20, 20],
            "confidence": 0.6,
        }
    ]

    if two:
        candidates.append({
            "candidate_id": "b2",
            "view_id": "full",
            "box_xyxy": [30, 30, 50, 50],
            "confidence": 0.95,
        })

    return {
        "schema": "countlab_candidate_pool_v1",
        "image_id": "test-image",
        "query_id": "test-query",
        "query_text": "chair",
        "baseline_count": len(candidates),
        "baseline": candidates,
        "rescue": [],
        "identity_edges": [],
    }


def event(op, cid, verdict):
    return {
        "op": op,
        "candidate_id": cid,
        "verdict": verdict,
        "evidence_ref": f"{op}:{cid}",
    }


def positive_events():
    return [
        event("REGION_SEMANTIC", "b1", "YES"),
        event("REGION_WHOLE", "b1", "YES"),
        event("REGION_SEMANTIC", "b2", "YES"),
        event("REGION_WHOLE", "b2", "YES"),
    ]


def test_01_empty_pool_requests_recovery():
    pool = make_pool()
    pool["baseline"] = []
    pool["baseline_count"] = 0

    result = plan_next_action(
        pool, recovery_views=["tile-01"]
    )

    assert result["status"] == "ACTION"
    assert result["action"] == {
        "type": "RECOVER_VIEW",
        "view_id": "tile-01",
    }


def test_02_empty_pool_without_views_stops():
    pool = make_pool()
    pool["baseline"] = []
    pool["baseline_count"] = 0

    result = plan_next_action(pool)

    assert result["status"] == "STOP"
    assert result["reason"] == (
        "NO_CANDIDATES_AND_NO_RECOVERY_LEFT"
    )


def test_03_first_action_is_semantic():
    result = plan_next_action(make_pool())

    assert result["action"] == {
        "type": "REGION_SEMANTIC",
        "candidate_id": "b1",
    }


def test_04_history_advances_to_whole():
    history = [{
        "type": "REGION_SEMANTIC",
        "candidate_id": "b1",
    }]

    result = plan_next_action(
        make_pool(),
        history=history,
    )

    assert result["action"] == {
        "type": "REGION_WHOLE",
        "candidate_id": "b1",
    }


def test_05_observed_event_prevents_repeated_action():
    observed = [
        event("REGION_SEMANTIC", "b1", "YES")
    ]

    result = plan_next_action(
        make_pool(),
        observed_events=observed,
    )

    assert result["action"]["type"] == "REGION_WHOLE"


def test_06_hidden_manifest_answers_are_ignored():
    pool = make_pool()
    pool["baseline"][0]["evidence"] = {
        "semantic": "YES",
        "whole_instance": "YES",
    }

    result = plan_next_action(pool)

    assert result["action"]["type"] == (
        "REGION_SEMANTIC"
    )


def test_07_risk_hint_controls_priority():
    pool = make_pool(two=True)

    pool["baseline"][0]["risk_hint"] = 0.1
    pool["baseline"][1]["risk_hint"] = 0.95

    result = plan_next_action(pool)

    assert result["action"]["candidate_id"] == "b2"


def test_08_two_positive_candidates_request_pair():
    result = plan_next_action(
        make_pool(two=True),
        observed_events=positive_events(),
    )

    assert result["action"] == {
        "type": "PAIR_IDENTITY",
        "a": "b1",
        "b": "b2",
    }


def test_09_negative_candidate_not_paired():
    observed = positive_events()
    observed[0]["verdict"] = "NO"

    result = plan_next_action(
        make_pool(two=True),
        observed_events=observed,
    )

    assert result["status"] == "STOP"
    assert result["action"] is None


def test_10_action_budget_is_enforced():
    history = [{
        "type": "REGION_SEMANTIC",
        "candidate_id": "b1",
    }]

    result = plan_next_action(
        make_pool(),
        history=history,
        max_actions=1,
    )

    assert result["status"] == "STOP"
    assert result["reason"] == (
        "ACTION_BUDGET_EXHAUSTED"
    )


def test_11_unknown_candidate_event_rejected():
    observed = [
        event("REGION_SEMANTIC", "unknown-id", "YES")
    ]

    with pytest.raises(ValueError, match="unknown candidate"):
        plan_next_action(
            make_pool(),
            observed_events=observed,
        )


def test_12_ground_truth_leak_rejected():
    pool = make_pool()
    pool["metadata"] = {"gt_count": 5}

    with pytest.raises(ValueError, match="GT"):
        plan_next_action(pool)


def test_13_pair_budget_zero_prevents_pair():
    result = plan_next_action(
        make_pool(two=True),
        observed_events=positive_events(),
        max_pair_actions=0,
    )

    assert result["status"] == "STOP"
    assert result["action"] is None
