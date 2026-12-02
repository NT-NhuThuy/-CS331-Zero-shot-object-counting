"""T11 live-loop integration regression tests.

All backends are injected test doubles.
No real CountGD++, Qwen or GPU calls.
"""

import hashlib

from PIL import Image

from countlab.integrations.countgd_official import PROTOCOL_ID
from countlab.integrations.qwen_unary import QwenRegionUnary
from countlab.integrations.t10_candidate_bridge import (
    make_official_candidate_pool,
)
from countlab.integrations.t10_live_recovery import (
    LiveQwenRecoveryExecutor,
)
from countlab.integrations.thu_t11_live_loop import (
    run_t11_live,
)


class FakeDetector:
    protocol_id = PROTOCOL_ID

    def __init__(self):
        self.calls = 0

    def infer(
        self, image_path, query, *,
        role, view_id, offset, image_id
    ):
        self.calls += 1
        assert role == "rescue"

        return [{
            "candidate_id": "r1",
            "view_id": view_id,
            "box_xyxy": [
                offset[0] + 5,
                offset[1] + 5,
                offset[0] + 25,
                offset[1] + 25,
            ],
            "confidence": 0.9,
        }]


def make_case(tmp_path, baseline, generator):
    image_path = tmp_path / "test_image.png"
    Image.new("RGB", (120, 100), "white").save(image_path)

    sha = hashlib.sha256(image_path.read_bytes()).hexdigest()

    pool = make_official_candidate_pool(
        image_id="test-image",
        query_id="test-query",
        query_text="chair",
        image_sha256=sha,
        baseline=baseline,
    )

    detector = FakeDetector()

    verifier = QwenRegionUnary(
        revision="frozen-test-revision",
        generator=generator,
    )

    executor = LiveQwenRecoveryExecutor(
        image_path=image_path,
        manifest=pool,
        verifier=verifier,
        run_id="regression-test-run",
        origin="TEST_DOUBLE",
        provider=detector,
        recovery_origin="TEST_DOUBLE",
        grids=(2,),
        overlap=0.2,
        max_tiles=4,
    )

    return executor, detector, verifier


def test_01_zero_candidate_recovery_to_k1(tmp_path):
    executor, detector, verifier = make_case(
        tmp_path, [], lambda *args: "YES"
    )

    result = run_t11_live(executor, max_actions=5)

    assert [
        s["action"]["type"]
        for s in result["action_trace"]
    ] == [
        "RECOVER_VIEW",
        "REGION_SEMANTIC",
        "REGION_WHOLE",
    ]

    assert result["final_t09_result"]["decision"] == "K"
    assert result["final_t09_result"]["count"] == 1
    assert result["recovered_candidates"] == 1
    assert detector.calls == 1
    assert verifier.calls == 2
    assert result["gt_used"] is False


def test_02_pair_different_to_k2(tmp_path):
    baseline = [
        {
            "candidate_id": "b1",
            "view_id": "full",
            "box_xyxy": [10, 10, 40, 40],
            "confidence": 0.9,
        },
        {
            "candidate_id": "b2",
            "view_id": "full",
            "box_xyxy": [70, 60, 100, 90],
            "confidence": 0.9,
        },
    ]

    def generator(full, crop, prompt):
        if "SAME single physical object" in prompt:
            return "NO"
        return "YES"

    executor, detector, verifier = make_case(
        tmp_path, baseline, generator
    )

    result = run_t11_live(executor, max_actions=8)

    assert result["actions_attempted"] == 5
    assert result["observed_event_count"] == 5
    assert result["observed_events"][-1]["relation"] == "DIFFERENT"
    assert result["final_t09_result"]["decision"] == "K"
    assert result["final_t09_result"]["count"] == 2
    assert detector.calls == 0
    assert verifier.calls == 5


def test_03_qwen_failure_remains_unknown(tmp_path):
    baseline = [{
        "candidate_id": "b1",
        "view_id": "full",
        "box_xyxy": [10, 10, 40, 40],
        "confidence": 0.9,
    }]

    def broken_generator(*args):
        raise RuntimeError("Simulated model failure")

    executor, detector, verifier = make_case(
        tmp_path, baseline, broken_generator
    )

    result = run_t11_live(executor, max_actions=4)

    assert result["actions_attempted"] == 2
    assert result["final_t09_result"]["decision"] == "ABSTAIN"
    assert result["final_t09_result"]["count"] is None

    assert all(
        event["verdict"] == "UNKNOWN"
        for event in result["observed_events"]
    )

    assert verifier.calls == 2
    assert verifier.fallbacks == 2
    assert detector.calls == 0


def test_04_zero_budget_no_model_calls(tmp_path):
    executor, detector, verifier = make_case(
        tmp_path, [], lambda *args: "YES"
    )

    result = run_t11_live(executor, max_actions=0)

    assert result["actions_attempted"] == 0
    assert result["observed_event_count"] == 0
    assert result["policy_stop_reason"] == (
        "ACTION_BUDGET_EXHAUSTED"
    )
    assert result["final_t09_result"]["decision"] == "ABSTAIN"
    assert detector.calls == 0
    assert verifier.calls == 0
    assert result["execution_log"] == []
