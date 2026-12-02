"""Unit tests for T10 offline replay executor.

Synthetic evidence only. No real GPU/Qwen calls.
"""

import pytest

from countlab.integrations.t10_replay_executor import (
    ReplayActionExecutor,
    action_key,
)


def make_pool():
    return {
        "schema": "countlab_candidate_pool_v1",
        "image_id": "image-test-01",
        "query_id": "query-test-01",
        "query_text": "chair",
        "baseline_count": 2,
        "baseline": [
            {
                "candidate_id": "b1",
                "view_id": "full",
                "box_xyxy": [0, 0, 10, 10],
                "confidence": 0.9,
            },
            {
                "candidate_id": "b2",
                "view_id": "full",
                "box_xyxy": [20, 20, 30, 30],
                "confidence": 0.8,
            },
        ],
        "rescue": [],
        "identity_edges": [],
    }


def make_bank(records):
    return {
        "schema": "countlab_t10_replay_bank_v0",
        "image_id": "image-test-01",
        "query_id": "query-test-01",
        "evidence_origin": "SYNTHETIC",
        "records": records,
    }


def region_record(op, cid, verdict, ref):
    return {
        "action": {
            "type": op,
            "candidate_id": cid,
        },
        "event": {
            "op": op,
            "candidate_id": cid,
            "verdict": verdict,
            "evidence_ref": ref,
        },
    }


def test_region_semantic_yes():
    record = region_record(
        "REGION_SEMANTIC", "b1", "YES", "sem-b1"
    )
    executor = ReplayActionExecutor(
        make_bank([record]), manifest=make_pool()
    )

    result = executor.execute(record["action"])

    assert result.status == "REPLAYED_OBSERVATION"
    assert result.event["verdict"] == "YES"
    assert result.event["evidence_ref"] == "sem-b1"
    assert result.provenance == "SYNTHETIC"


def test_region_whole_no():
    record = region_record(
        "REGION_WHOLE", "b1", "NO", "whole-b1"
    )
    executor = ReplayActionExecutor(
        make_bank([record]), manifest=make_pool()
    )

    result = executor.execute(record["action"])

    assert result.event["verdict"] == "NO"
    assert result.event["op"] == "REGION_WHOLE"


def test_pair_identity():
    action = {
        "type": "PAIR_IDENTITY",
        "a": "b1",
        "b": "b2",
    }
    record = {
        "action": action,
        "event": {
            "op": "PAIR_IDENTITY",
            "a": "b1",
            "b": "b2",
            "relation": "DIFFERENT",
            "evidence_ref": "pair-01",
        },
    }
    executor = ReplayActionExecutor(
        make_bank([record]), manifest=make_pool()
    )

    result = executor.execute(action)

    assert result.event["relation"] == "DIFFERENT"
    assert result.event["evidence_ref"] == "pair-01"


def test_recover_view():
    action = {
        "type": "RECOVER_VIEW",
        "view_id": "tile-01",
    }
    record = {
        "action": action,
        "rescues": [
            {
                "candidate_id": "r1",
                "view_id": "tile-01",
                "box_xyxy": [40, 40, 50, 50],
            }
        ],
    }
    executor = ReplayActionExecutor(
        make_bank([record]), manifest=make_pool()
    )

    result = executor.execute(action)

    assert result.status == "REPLAYED_RECOVERY"
    assert result.event is None
    assert result.rescues[0]["candidate_id"] == "r1"


def test_missing_evidence_is_not_no():
    executor = ReplayActionExecutor(
        make_bank([]), manifest=make_pool()
    )

    result = executor.execute({
        "type": "REGION_SEMANTIC",
        "candidate_id": "b1",
    })

    assert result.status == "MISSING_REPLAY_RECORD"
    assert result.event is None
    assert result.rescues == []


def test_duplicate_action_rejected():
    record = region_record(
        "REGION_SEMANTIC", "b1", "YES", "sem-01"
    )

    with pytest.raises(ValueError, match="Duplicate action"):
        ReplayActionExecutor(
            make_bank([record, record]),
            manifest=make_pool(),
        )


def test_duplicate_evidence_ref_rejected():
    first = region_record(
        "REGION_SEMANTIC", "b1", "YES", "same-ref"
    )
    second = region_record(
        "REGION_WHOLE", "b1", "YES", "same-ref"
    )

    with pytest.raises(ValueError, match="Duplicate evidence reference"):
        ReplayActionExecutor(
            make_bank([first, second]),
            manifest=make_pool(),
        )


def test_gt_leak_rejected():
    bank = make_bank([])
    bank["gt_count"] = 2

    with pytest.raises(ValueError, match="GT field"):
        ReplayActionExecutor(bank, manifest=make_pool())


def test_image_query_mismatch_rejected():
    bank = make_bank([])
    bank["image_id"] = "wrong-image"

    with pytest.raises(ValueError, match="Image/query mismatch"):
        ReplayActionExecutor(bank, manifest=make_pool())


def test_repeated_execution_rejected():
    record = region_record(
        "REGION_SEMANTIC", "b1", "YES", "sem-01"
    )
    executor = ReplayActionExecutor(
        make_bank([record]), manifest=make_pool()
    )

    executor.execute(record["action"])

    with pytest.raises(ValueError, match="already executed"):
        executor.execute(record["action"])


def test_candidate_target_mismatch_rejected():
    record = region_record(
        "REGION_SEMANTIC", "b1", "YES", "sem-01"
    )
    record["event"]["candidate_id"] = "b2"

    with pytest.raises(ValueError, match="Candidate target mismatch"):
        ReplayActionExecutor(
            make_bank([record]), manifest=make_pool()
        )


def test_invalid_pair_order_rejected():
    with pytest.raises(ValueError, match="sorted"):
        action_key({
            "type": "PAIR_IDENTITY",
            "a": "b2",
            "b": "b1",
        })
