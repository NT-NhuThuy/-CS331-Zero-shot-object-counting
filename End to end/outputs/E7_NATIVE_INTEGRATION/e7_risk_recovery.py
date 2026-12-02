import math
from statistics import median


def area(box):

    x0, y0, x1, y1 = box

    return max(0, x1-x0) * max(0, y1-y0)


def intersection(a, b):

    return area([
        max(a[0], b[0]),
        max(a[1], b[1]),
        min(a[2], b[2]),
        min(a[3], b[3])
    ])


def center(box):

    return (
        (box[0] + box[2]) / 2,
        (box[1] + box[3]) / 2
    )


def rank_recovery_views(
    manifest,
    observed_events,
    available_views,
    tile_lookup,
    image_size
):

    candidates = (
        manifest["baseline"]
        + manifest["rescue"]
    )

    evidence = {}

    for event in observed_events:

        op = event["op"]

        if op not in {
            "REGION_SEMANTIC",
            "REGION_WHOLE"
        }:
            continue

        cid = event["candidate_id"]

        evidence.setdefault(
            (cid, op), set()
        ).add(event["verdict"])

    anchors = []

    for c in candidates:

        cid = c["candidate_id"]

        semantic = evidence.get(
            (cid, "REGION_SEMANTIC"), set()
        )

        whole = evidence.get(
            (cid, "REGION_WHOLE"), set()
        )

        # Dual-NO candidates are not target anchors.
        if semantic == {"NO"} and whole == {"NO"}:
            continue

        box = c["box_xyxy"]

        if area(box) <= 0:
            continue

        confidence = c.get("confidence", 0.5)

        if not isinstance(confidence, (int, float)):
            confidence = 0.5

        if not math.isfinite(confidence):
            confidence = 0.5

        confidence = max(0, min(1, confidence))

        verified = (
            semantic == {"YES"}
            and whole == {"YES"}
        )

        uncertainty = 0.25 if verified else 1.0

        anchors.append({
            "box": box,
            "confidence": confidence,
            "uncertainty": uncertainty
        })

    width, height = image_size

    object_area = (
        median([
            area(a["box"])
            for a in anchors
        ])
        if anchors else None
    )

    results = []

    for vid in sorted(set(available_views)):

        tile = tile_lookup[vid]

        tile_area = area(tile)

        if tile_area <= 0:
            continue

        tx, ty = center(tile)

        diagonal = max(
            1.0,
            math.hypot(
                tile[2] - tile[0],
                tile[3] - tile[1]
            )
        )

        proximity = 0.0
        risk = 0.0

        for a in anchors:

            cx, cy = center(a["box"])

            distance = math.hypot(
                tx-cx, ty-cy
            )

            support = math.exp(
                -distance / diagonal
            )

            support *= (
                0.5 + 0.5*a["confidence"]
            )

            proximity = max(
                proximity, support
            )

            risk = max(
                risk,
                support*a["uncertainty"]
            )

        # Approximate existing coverage.
        covered = sum(
            intersection(tile, a["box"])
            for a in anchors
        )

        uncovered = 1.0 - min(
            1.0, covered / tile_area
        )

        if object_area is not None:

            ratio = math.sqrt(
                tile_area / object_area
            )

            # Prefer space for several objects.
            scale_score = 1.0 / (
                1.0 + abs(
                    math.log2(
                        max(ratio, 1e-6) / 4.0
                    )
                )
            )

            score = (
                0.35*proximity
                + 0.25*uncovered
                + 0.25*scale_score
                + 0.15*risk
            )

            route = "CANDIDATE_GUIDED"

        else:

            # No semantic anchor available.
            # Use a coarse spatial exploration prior.
            image_diagonal = math.hypot(
                width, height
            )

            center_prior = math.exp(
                -math.hypot(
                    tx-width/2,
                    ty-height/2
                ) / max(1, image_diagonal)
            )

            scale_score = min(
                1.0,
                16*tile_area/(width*height)
            )

            score = (
                0.6*scale_score
                + 0.4*center_prior
            )

            route = "NO_ANCHOR_SPATIAL_PRIOR"

        results.append({
            "view_id": vid,
            "tile_xyxy": list(tile),
            "score": score,
            "proximity": proximity,
            "uncovered": uncovered,
            "scale_score": scale_score,
            "risk": risk,
            "anchor_count": len(anchors),
            "route": route,
            "calibrated": False,
            "gt_used": False
        })

    return sorted(
        results,
        key=lambda r: (
            -r["score"],
            r["view_id"]
        )
    )
