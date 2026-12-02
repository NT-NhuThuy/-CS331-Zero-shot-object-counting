import math
import json

from PIL import Image


EXCLUDE = {
    "FSCQ_10ea39751622dac764cf78f2f724a422",
    "FSCQ_9c91a11ba4acbec1f091a2d8b28cb150"
}


def area(b):

    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def intersection(a, b):

    return area([
        max(a[0], b[0]),
        max(a[1], b[1]),
        min(a[2], b[2]),
        min(a[3], b[3])
    ])


def iou(a, b):

    inter = intersection(a, b)

    return inter / max(
        area(a) + area(b) - inter,
        1e-9
    )


def select_cases(roster, images):

    proposals = []

    for qid, row in sorted(roster.items()):

        if qid in EXCLUDE:
            continue

        if not 2 <= row["baseline_count"] <= 20:
            continue

        path = (images / row["image_path"]).resolve()

        assert path.is_relative_to(images)

        with Image.open(path) as image:
            width, height = image.size

        image_area = width * height

        for c in row["candidates"]:

            conf = c.get("confidence", 0)

            if not isinstance(conf, (float, int)):
                continue

            if not math.isfinite(conf) or conf < 0.7:
                continue

            box = c["box_xyxy"]

            fraction = area(box) / image_area

            # Prefer candidates suitable for tiled recovery.
            if not 0.002 <= fraction <= 0.05:
                continue

            scale = 1 / (
                1 + abs(math.log2(fraction / 0.01))
            )

            score = 0.7 * conf + 0.3 * scale

            proposals.append({
                "case": "TARGETED_CROSS_VIEW",
                "query_id": qid,
                "query_text": row["query_text"],
                "image_sha256": row["image_sha256"],
                "anchor_id": c["candidate_id"],
                "anchor_box": box,
                "confidence": conf,
                "selection_score": score,
                "gt_used": False
            })

    proposals.sort(
        key=lambda x: (
            -x["selection_score"],
            x["query_id"],
            x["anchor_id"]
        )
    )

    chosen = []

    seen = set()

    for item in proposals:

        digest = item["image_sha256"]

        if digest in seen:
            continue

        chosen.append(item)
        seen.add(digest)

        if len(chosen) == 3:
            break

    assert chosen, "No suitable baseline anchors"

    print("=== TARGETED CROSS VIEW ROSTER ===")

    for item in chosen:
        print(json.dumps(item))

    return chosen


def select_tile(box, views, tile_lookup):

    ranked = []

    for vid in views:

        tile = tile_lookup[vid]

        coverage = intersection(box, tile) / max(
            area(box), 1e-9
        )

        if coverage < 0.999:
            continue

        clearance = min(
            box[0] - tile[0],
            box[1] - tile[1],
            tile[2] - box[2],
            tile[3] - box[3]
        )

        scale = area(tile) / max(area(box), 1e-9)

        score = (
            1 / (1 + abs(math.log2(scale / 9)))
            + 0.2 * min(
                1.0,
                clearance / max(
                    math.sqrt(area(box)), 1
                )
            )
        )

        ranked.append((score, vid))

    if not ranked:
        return None

    ranked.sort(key=lambda x: (-x[0], x[1]))

    return ranked[0][1]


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


def make_plan(case, executor, context):

    selected_pair = None

    def result(action, reason):

        context["ranking_audit"].append({
            "selected_action": action,
            "reason": reason,
            "changed": False,
            "capability_diagnostic": True,
            "gt_used": False
        })

        return {
            "status": (
                "STOP"
                if action["type"] == "STOP"
                else "CONTINUE"
            ),
            "action": action,
            "reason": reason
        }

    def plan(
        manifest,
        *,
        observed_events,
        history,
        recovery_views,
        max_actions,
        max_pair_actions
    ):

        nonlocal selected_pair

        assert max_actions == 6
        assert max_pair_actions == 1

        if len(history) >= max_actions:

            return result(
                {"type": "STOP"},
                "DIAGNOSTIC_BUDGET_EXHAUSTED"
            )

        anchor = next(
            c for c in manifest["baseline"]
            if c["candidate_id"] == case["anchor_id"]
        )

        aid = anchor["candidate_id"]

        # Step 1: Create fresh recovery proposals.
        if not history:

            vid = select_tile(
                anchor["box_xyxy"],
                recovery_views,
                executor.tile_lookup
            )

            if vid is None:

                return result(
                    {"type": "STOP"},
                    "NO_EXECUTABLE_TILE"
                )

            print(
                "TARGETED RECOVERY TILE:",
                vid,
                executor.tile_lookup[vid],
                flush=True
            )

            return result({
                "type": "RECOVER_VIEW",
                "view_id": vid
            }, "TARGETED_CROSS_VIEW_RECOVERY")

        # Select a pair once, before observing unary verdicts.
        if selected_pair is None:

            matches = []

            for c in manifest["rescue"]:

                if c["view_id"] == anchor["view_id"]:
                    continue

                overlap = iou(
                    anchor["box_xyxy"],
                    c["box_xyxy"]
                )

                if overlap >= 0.1:

                    matches.append((
                        overlap,
                        c["candidate_id"]
                    ))

            matches.sort(
                key=lambda x: (-x[0], x[1])
            )

            if not matches:

                return result(
                    {"type": "STOP"},
                    "NO_GEOMETRIC_PAIR"
                )

            overlap, bid = matches[0]

            selected_pair = (aid, bid)

            print(
                "SELECTED CROSS VIEW PAIR:",
                json.dumps({
                    "a": aid,
                    "b": bid,
                    "iou": overlap,
                    "gt_used": False
                }),
                flush=True
            )

        aid, bid = selected_pair

        # Steps 2-5: Verify both candidates.
        for cid in (aid, bid):

            for op in (
                "REGION_SEMANTIC",
                "REGION_WHOLE"
            ):

                action = {
                    "type": op,
                    "candidate_id": cid
                }

                if action not in history:

                    return result(
                        action,
                        "TARGETED_UNARY_VERIFICATION"
                    )

                state = observed_state(
                    observed_events, cid, op
                )

                if state != "YES":

                    return result(
                        {"type": "STOP"},
                        "DUAL_YES_NOT_ESTABLISHED"
                    )

        # Step 6: Both candidates have real dual-YES.
        if any(
            h["type"] == "PAIR_IDENTITY"
            for h in history
        ):

            return result(
                {"type": "STOP"},
                "PAIR_DIAGNOSTIC_COMPLETE"
            )

        a, b = sorted((aid, bid))

        return result({
            "type": "PAIR_IDENTITY",
            "a": a,
            "b": b
        }, "TARGETED_CROSS_VIEW_IDENTITY")

    return plan
