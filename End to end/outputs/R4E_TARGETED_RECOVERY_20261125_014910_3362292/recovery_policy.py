import os
import math
import json

from pathlib import Path

import numpy as np

work = Path(os.environ["WORK"])


def make_views(width, height):

    result = {}

    # Original V7.5 crop geometry:
    # rounded core boundaries + floor/ceil overlap.
    for grid in (4, 8):

        for gy in range(grid):
            for gx in range(grid):

                cx0 = int(round(gx * width / grid))
                cx1 = int(round((gx + 1) * width / grid))

                cy0 = int(round(gy * height / grid))
                cy1 = int(round((gy + 1) * height / grid))

                dx = (cx1 - cx0) * 0.2
                dy = (cy1 - cy0) * 0.2

                crop = [
                    max(0, math.floor(cx0 - dx)),
                    max(0, math.floor(cy0 - dy)),
                    min(width, math.ceil(cx1 + dx)),
                    min(height, math.ceil(cy1 + dy))
                ]

                if min(
                    crop[2] - crop[0],
                    crop[3] - crop[1]
                ) < 8:
                    continue

                vid = f"g{grid}_r{gy}_c{gx}"

                result[vid] = {
                    "grid": grid,
                    "core": [cx0, cy0, cx1, cy1],
                    "crop": crop
                }

    return result


def build_prior(
    width, height,
    boxes, detector_scores, a3_scores, indices
):

    # T08 original recovery is restricted
    # to pools containing at most one candidate.
    if len(indices) > 1:

        return {
            "status": "BASELINE_NOT_RECOVERY_ELIGIBLE",
            "views": {}
        }

    boxes = np.asarray(boxes, dtype=np.float64)

    detector_scores = np.asarray(
        detector_scores, dtype=np.float64
    )

    a3_scores = np.asarray(
        a3_scores, dtype=np.float64
    )

    assert boxes.shape == (900, 4)
    assert detector_scores.shape == (900,)
    assert a3_scores.shape == (900,)

    assert np.isfinite(boxes).all()
    assert np.isfinite(detector_scores).all()
    assert np.isfinite(a3_scores).all()

    # Uncalibrated ranking signal.
    # Not a probability of presence or absence.
    score = np.clip(
        detector_scores, 0, 1
    ) * np.clip(a3_scores, 0, 1)

    x = boxes[:, 0] * width
    y = boxes[:, 1] * height

    uncovered = (
        (x >= 0) & (x < width)
        & (y >= 0) & (y < height)
    )

    # Avoid prioritizing raw proposals centered
    # inside an existing baseline box.
    for idx in indices:

        cx, cy, bw, bh = boxes[int(idx)]

        x0 = (cx - bw / 2) * width
        x1 = (cx + bw / 2) * width

        y0 = (cy - bh / 2) * height
        y1 = (cy + bh / 2) * height

        covered = (
            (x >= x0) & (x <= x1)
            & (y >= y0) & (y <= y1)
        )

        uncovered &= ~covered

    views = make_views(width, height)

    for vid, v in views.items():

        x0, y0, x1, y1 = v["core"]

        mask = (
            uncovered
            & (x >= x0) & (x < x1)
            & (y >= y0) & (y < y1)
        )

        v["prior"] = (
            float(score[mask].max())
            if mask.any()
            else 0.0
        )

    return {
        "status": "UNCALIBRATED_TARGETED_PRIOR",
        "raw_proposals": 900,
        "views": views
    }


def uncovered_fraction(core, previous_crop):

    x0, y0, x1, y1 = core
    a0, b0, a1, b1 = previous_crop

    area = max(1, (x1 - x0) * (y1 - y0))

    intersection = (
        max(0, min(x1, a1) - max(x0, a0))
        * max(0, min(y1, b1) - max(y0, b0))
    )

    return max(0.0, 1.0 - intersection / area)


def select_view(prior, available, history):

    views = prior.get("views", {})

    attempted = [
        a["view_id"] for a in history
        if a["type"] == "RECOVER_VIEW"
    ]

    available = [
        v for v in available
        if v not in attempted and v in views
    ]

    if not available:
        return None

    # First a larger view, then a finer view.
    preferred_grid = 4 if not attempted else 8

    eligible = [
        vid for vid in available
        if views[vid]["grid"] == preferred_grid
    ]

    if not eligible:
        eligible = available

    def utility(vid):

        v = views[vid]
        value = v["prior"]

        for old in attempted:

            if old in views:

                value *= uncovered_fraction(
                    v["core"],
                    views[old]["crop"]
                )

        return value

    return min(
        eligible,
        key=lambda vid: (-utility(vid), vid)
    )


def wrap_planner(original):

    def plan(manifest, policy, *,
             available_recovery_views=None,
             history=None):

        history = history or []
        available = available_recovery_views or []

        result = original(
            manifest,
            policy,
            available_recovery_views=available,
            history=history
        )

        action = result["selected_action"]

        # Preserve T08 action-family eligibility.
        # Re-rank only when recovery is already selected.
        if action["type"] != "RECOVER_VIEW":
            return result

        c1 = manifest.get("metadata", {}).get(
            "r4b_live_c1", {}
        )

        prior = c1.get("r4e_recovery_prior", {})

        chosen = select_view(
            prior, available, history
        )

        if chosen is None:
            return result

        previous = dict(action)

        selected = {
            "type": "RECOVER_VIEW",
            "view_id": chosen
        }

        result["selected_action"] = selected

        result["reason"] = (
            "EXPERIMENTAL_A3_TARGETED_MULTISCALE"
        )

        audit = {
            "query_id": manifest["query_id"],
            "original_action": previous,
            "selected_action": selected,
            "changed": previous != selected,
            "view_prior": prior["views"][chosen]["prior"],
            "grid": prior["views"][chosen]["grid"],
            "budget": result["budget"],
            "calibrated": False
        }

        with (
            work / "recovery_ranking.jsonl"
        ).open("a") as f:

            f.write(json.dumps(audit) + "\n")

        print(
            "R4E RECOVERY:",
            json.dumps(audit),
            flush=True
        )

        return result

    return plan
