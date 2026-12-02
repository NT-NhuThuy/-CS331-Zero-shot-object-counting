from collections import defaultdict

from bidirectional_evidence_controller import reconcile
from freeze_bidirectional_decisions import decision, iou
from safe_iic import safe_cluster


def attach_c3(run):

    pool = run["final_candidate_pool"]

    assert run["gt_used"] is False

    rows = []

    for role in ("baseline", "rescue"):
        for c in pool[role]:

            rows.append({
                "candidate_id": c["candidate_id"],
                "instance_id": c["candidate_id"],
                "query_id": 1,
                "role": role,
                "view_id": c["view_id"],
                "box_xyxy": c["box_xyxy"]
            })

    by_id = {
        c["candidate_id"]: c
        for c in rows
    }

    assert len(by_id) == len(rows)

    unary = defaultdict(set)
    pairs = []
    refs = set()

    for e in run["observed_events"]:

        ref = e["evidence_ref"]

        assert ref not in refs

        refs.add(ref)

        if e["op"] in (
            "REGION_SEMANTIC",
            "REGION_WHOLE"
        ):

            assert e["candidate_id"] in by_id

            assert e["verdict"] in (
                "YES", "NO", "UNKNOWN"
            )

            unary[
                e["candidate_id"], e["op"]
            ].add(e["verdict"])

        elif e["op"] == "PAIR_IDENTITY":

            assert e["a"] in by_id
            assert e["b"] in by_id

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
            raise ValueError(e["op"])

    def verdict(cid, op):

        values = unary[cid, op]

        return (
            next(iter(values))
            if len(values) == 1
            else "UNKNOWN"
        )

    for c in rows:

        cid = c["candidate_id"]

        c["semantic"] = verdict(
            cid, "REGION_SEMANTIC"
        )

        c["whole_instance"] = verdict(
            cid, "REGION_WHOLE"
        )

        # Call Thuys original decision function.
        c["decision"] = decision({
            "semantic": c["semantic"],
            "whole": c["whole_instance"]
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

    # Preserve the original FQIE IoU matching rule.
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
            default=(0.0, None)
        )

        if best[0] >= 0.5:
            r["matched_baseline_id"] = best[1]

    # Original FQIE.
    fqie = reconcile(1, base, rescue)

    # Original Safe IIC.
    identity = safe_cluster(rows, pairs)

    return {
        "status": "DIAGNOSTIC_ONLY",
        "gt_used": False,
        "query_id": run["query_id"],
        "baseline_count": len(base),
        "rescue_candidates": len(rescue),
        "fqie": fqie,
        "safe_iic": identity,
        "pair_events": len(pairs),
        "strict_decision":
            run["final_t09_result"]["decision"],
        "fallback_count":
            run["final_t09_result"][
                "evaluation_fallback_count"
            ],
        "operational_count_correction_authorized":
            False
    }
