import os
import sys
import math
import json
import types
import hashlib

from pathlib import Path

from active_adapter import original, policy

work = Path(os.environ["WORK"])

def candidate_risk(feature):

    a3 = float(feature["a3_score"])
    v4 = float(feature["v4_contribution"])

    assert math.isfinite(a3)
    assert math.isfinite(v4)
    assert 0 <= a3 <= 1
    assert v4 >= 0

    semantic = 1.0 - a3
    structural = min(1.0, abs(v4 - 1.0))

    return max(semantic, structural)


def rerank(slots, manifest):

    if not slots:
        return slots

    original_action = slots[0][1]

    # Preserve original selection between action families.
    # Never introduce new eligible actions.
    if original_action["type"] not in (
        "REGION_SEMANTIC",
        "REGION_WHOLE"
    ):
        return slots

    payload = manifest.get("metadata", {}).get(
        "r4b_live_c1", {}
    )

    if payload.get("v4_status") != "PASS":
        return slots

    features = payload.get("per_candidate", {})

    unary = [
        (i, entry)
        for i, entry in enumerate(slots)
        if entry[1]["type"] in (
            "REGION_SEMANTIC",
            "REGION_WHOLE"
        )
    ]

    # Fail closed to original policy when feature
    # coverage is incomplete, including rescue nodes.
    for _, entry in unary:

        cid = entry[1]["candidate_id"]

        if cid not in features:
            return slots

        f = features[cid]

        if (
            f.get("a3_score") is None
            or f.get("v4_contribution") is None
        ):
            return slots

    ranked = sorted(
        unary,
        key=lambda item: (
            -candidate_risk(
                features[item[1][1]["candidate_id"]]
            ),
            item[0]
        )
    )

    selected_index, selected = ranked[0]

    cid = selected[1]["candidate_id"]

    audit = {
        "query_id": manifest["query_id"],
        "original_action": original_action,
        "selected_action": selected[1],
        "changed": original_action != selected[1],
        "selected_risk": candidate_risk(features[cid]),
        "eligible_unary_actions": len(unary),
        "calibrated": False
    }

    with (work / "ranking_audit.jsonl").open("a") as f:
        f.write(json.dumps(audit) + "\n")

    chosen = (
        selected[0],
        selected[1],
        "EXPERIMENTAL_A3_V4_UNARY_RANKING"
    )

    return [
        chosen,
        *[
            entry
            for i, entry in enumerate(slots)
            if i != selected_index
        ]
    ]


# Build a separate variant from frozen T08 source.
# The original T08 file remains unchanged.
path = Path(original.__file__)

raw = path.read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    "c564cb36613457e84ed6649f6803719362715"
    "b25062b84ea2320ef21e88a071f"
)

code = raw.decode("utf-8")

anchor = (
    "    if slots:\n"
    "        priority, next_action, reason = slots[0]\n"
)

assert code.count(anchor) == 1

patched = code.replace(
    anchor,
    "    slots = _r4d_select(slots, manifest)\n"
    + anchor,
    1
)

name = "countlab.method.thu_t08_r4d_experimental"

variant = types.ModuleType(name)

variant.__file__ = str(path)
variant.__package__ = "countlab.method"
variant.__dict__["_r4d_select"] = rerank

sys.modules[name] = variant

exec(
    compile(patched, str(path), "exec"),
    variant.__dict__
)

plan_next_action = variant.plan_next_action

print("R4D POLICY LOADED")
