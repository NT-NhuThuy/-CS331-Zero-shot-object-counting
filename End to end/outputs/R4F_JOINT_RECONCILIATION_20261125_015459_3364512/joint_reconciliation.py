from collections import defaultdict, Counter

from safe_iic import safe_cluster
from bidirectional_evidence_controller import reconcile
from freeze_bidirectional_decisions import iou, decision


def combine(fqie, identity):

    accepted = {
        c["candidate_id"]
        for c in fqie["accepted_instances"]
    }

    unknown_baseline = {
        c["candidate_id"]
        for c in fqie["unknown_regions"]
        if c["role"] == "baseline"
    }

    assert not accepted & unknown_baseline

    assert len(
        accepted | unknown_baseline
    ) == fqie["count"]

    seen = set()
    removed = []

    for comp in identity["components"]:

        members = set(comp["members"])

        assert not seen & members

        seen |= members

        # Only deduplicate instances actually
        # counted by FQIE as accepted.
        counted = sorted(members & accepted)

        if len(counted) > 1:

            assert comp["count_status"] == "exact"

            removed.extend(counted[1:])

    count = fqie["count"] - len(removed)

    assert count >= 0
    assert len(removed) == len(set(removed))

    return count, removed


def audit(data):

    run = data["t11_run"]

    assert run["gt_used"] is False

    pool = run["final_candidate_pool"]

    detector = {
        d["view_id"]: d
        for d in data["model_detector_runs"]
    }

    assert len(detector) == len(
        data["model_detector_runs"]
    )

    recovery = {
        e["view_id"]: e
        for e in run["execution_log"]
        if e.get("status") == "RECOVERY_COMPLETED"
    }

    rows = []
    unary = defaultdict(set)
    pairs = []

    for e in run["observed_events"]:

        if e["op"] == "PAIR_IDENTITY":

            pairs.append({
                "a": e["a"],
                "b": e["b"],
                "decision": {
                    "SAME": "YES",
                    "DIFFERENT": "NO",
                    "UNKNOWN": "UNKNOWN"
                }[e["relation"]]
            })

        else:

            unary[
                e["candidate_id"], e["op"]
            ].add(e["verdict"])


    def get(cid, op):

        values = unary[cid, op]

        return (
            next(iter(values))
            if len(values) == 1
            else "UNKNOWN"
        )


    for role in ("baseline", "rescue"):

        for c in pool[role]:

            cid = c["candidate_id"]
            view = c["view_id"]

            p = c["provenance"]["detector_extra"]
            vp = p["view_provenance"]

            w, h = vp["original_size"]
            x, y = vp["offset"]

            assert [w, h] == (
                detector[view]["original_size"]
            )

            assert (
                0 <= p["native_query_index"]
                < detector[view]["second_stage_queries"]
            )

            if role == "baseline":

                assert view == "full"
                assert x == y == 0

            else:

                assert recovery[view]["tile_xyxy"] == [
                    x, y, x+w, y+h
                ]

                assert cid in recovery[view][
                    "new_candidate_ids"
                ]

            s = get(cid, "REGION_SEMANTIC")
            t = get(cid, "REGION_WHOLE")

            rows.append({
                "candidate_id": cid,
                "instance_id": cid,
                "query_id": 1,
                "role": role,
                "view_id": view,
                "view_provenance": [view],
                "box_xyxy": c["box_xyxy"],
                "semantic": s,
                "whole_instance": t,
                "decision": decision({
                    "semantic": s,
                    "whole": t
                })
            })

    assert Counter(
        c["view_id"] for c in rows
    ) == Counter({
        v: r["output_candidates"]
        for v, r in detector.items()
        if r["output_candidates"]
    })

    base = [
        c for c in rows
        if c["role"] == "baseline"
    ]

    rescue = [
        dict(c) for c in rows
        if c["role"] == "rescue"
    ]

    assert len(base) == pool["baseline_count"]

    # Original FQIE matching rule.
    for r in rescue:

        best = max(
            (
                (
                    iou(
                        r["box_xyxy"],
                        b["box_xyxy"]
                    ),
                    b["instance_id"]
                )
                for b in base
            ),
            default=(0., None)
        )

        if best[0] >= 0.5:
            r["matched_baseline_id"] = best[1]

    fqie = reconcile(1, base, rescue)

    identity = safe_cluster(rows, pairs)

    count, removed = combine(fqie, identity)

    strict = run["final_t09_result"]

    return {
        "query_id": run["query_id"],
        "baseline_count": len(base),
        "rescue_candidates": len(rescue),
        "fqie_count": fqie["count"],
        "safe_iic_eligible": identity["eligible"],
        "safe_iic_components": len(
            identity["components"]
        ),
        "verified_duplicate_removals": removed,
        "engineering_count_experimental": count,
        "strict_decision": strict["decision"],
        "strict_count": strict["count"],
        "evaluation_fallback_count":
            strict["evaluation_fallback_count"],
        "view_provenance_validated": True,
        "gt_used": False,
        "operational_count_correction_authorized": False
    }
