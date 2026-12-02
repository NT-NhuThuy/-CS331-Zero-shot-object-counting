import math


def observed_state(events, cid, op):

    values = {
        e["verdict"]
        for e in events
        if e.get("candidate_id") == cid
        and e["op"] == op
    }

    if values == {"YES"}:
        return "YES"

    if values == {"NO"}:
        return "NO"

    return "UNKNOWN"


def proposal_quality(candidate, tile_lookup):

    confidence = candidate.get("confidence", 0.5)

    if not isinstance(confidence, (int, float)):
        confidence = 0.5

    if not math.isfinite(confidence):
        confidence = 0.5

    confidence = max(0.0, min(1.0, confidence))

    box = candidate["box_xyxy"]

    x0, y0, x1, y1 = box

    width = x1 - x0
    height = y1 - y0

    assert width > 0 and height > 0

    tile = tile_lookup[candidate["view_id"]]

    tx0, ty0, tx1, ty1 = tile

    clearance = min(
        x0 - tx0,
        y0 - ty0,
        tx1 - x1,
        ty1 - y1
    )

    boundary_quality = max(
        0.0,
        min(
            1.0,
            clearance / (0.15 * min(width, height))
        )
    )

    score = confidence * (
        0.5 + 0.5 * boundary_quality
    )

    return {
        "confidence": confidence,
        "boundary_quality": boundary_quality,
        "score": score
    }


def rescue_priority(
    action,
    candidate,
    events,
    tile_lookup,
    original_index
):

    cid = candidate["candidate_id"]

    op = action["type"]

    assert op in {
        "REGION_SEMANTIC",
        "REGION_WHOLE"
    }

    semantic = observed_state(
        events, cid, "REGION_SEMANTIC"
    )

    whole = observed_state(
        events, cid, "REGION_WHOLE"
    )

    quality = proposal_quality(
        candidate, tile_lookup
    )

    complementary = (
        semantic
        if op == "REGION_WHOLE"
        else whole
    )

    # Complete promising evidence first.
    if complementary == "YES":

        stage = 0

    # Deprioritize candidates with negative evidence.
    elif complementary == "NO":

        stage = 3

    # Start semantic verification before whole.
    elif op == "REGION_SEMANTIC":

        stage = 1

    else:

        stage = 2

    return (
        stage,
        -quality["score"],
        original_index
    )
