"""Live V7 acquisition and feedback integration."""

import hashlib
import time

from pathlib import Path


class LiveV7Stage:

    def __init__(
        self,
        original_provider,
        acquisition_provider,
        *,
        max_qwen_calls
    ):

        self.original = original_provider
        self.acquisition = acquisition_provider

        if type(max_qwen_calls) is not int or max_qwen_calls <= 0:
            raise ValueError("Invalid V7 budget")

        self.max_qwen_calls = max_qwen_calls

    def __call__(self, row):

        started = time.monotonic()

        qid = row["query_id"]
        baseline = row["baseline_count"]

        assert type(baseline) is int
        assert baseline >= 0

        image = Path(row["image_path"])

        assert image.is_file()

        digest = hashlib.sha256(
            image.read_bytes()
        ).hexdigest()

        assert digest == row["image_sha256"]

        # Execute original V7 Qwen acquisition.

        acquisition = self.acquisition.acquire(
            row,
            max_qwen_calls=self.max_qwen_calls
        )

        assert isinstance(acquisition, dict)
        assert acquisition["gt_used"] is False

        if "original_evidence" in acquisition:

            evidence = acquisition["original_evidence"]

        else:

            evidence = acquisition

        assert evidence["query_id"] == qid
        assert evidence["gt_used"] is False

        if "image_sha256" in acquisition:

            assert acquisition["image_sha256"] == digest

        # Execute original negative feedback.

        feedback = self.original.execute_feedback(
            row,
            evidence,
            evidence_origin="E8_REAL_QWEN_ACQUISITION"
        )

        assert feedback["query_id"] == qid
        assert feedback["gt_used"] is False

        assert feedback["scene_zero_certified"] is False

        assert feedback[
            "candidate_removal_authorized"
        ] is False

        routing = feedback["routing"]

        count = routing["count_proposal"]

        assert type(count) is int
        assert count >= 0

        return {
            "query_id": qid,
            "baseline": baseline,
            "count": count,
            "route": routing["route"],
            "reason": routing["reason"],
            "acquisition": acquisition,
            "feedback": feedback,
            "detector_forward_calls":
                feedback["detector_forward_calls"],
            "v7_executed": True,
            "v75_executed": False,
            "scene_zero_certified": False,
            "candidate_removal_authorized": False,
            "wall_seconds": time.monotonic() - started,
            "gt_used": False
        }
