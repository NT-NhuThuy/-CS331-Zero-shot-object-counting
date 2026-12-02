import sys
import math
import types
import hashlib

from pathlib import Path
from e7_selective_verification import rescue_priority

from countlab.method import thu_t08_policy


def build_policy(context):

    path = Path(__file__).resolve().with_name("thu_t08_original_frozen.py")

    raw = path.read_bytes()

    expected = (
        "c564cb36613457e84ed6649f6803719362715"
        "b25062b84ea2320ef21e88a071f"
    )

    assert hashlib.sha256(raw).hexdigest() == expected

    code = raw.decode("utf-8")

    anchor = (
        "    if slots:\n"
        "        priority, next_action, reason = slots[0]\n"
    )

    assert code.count(anchor) == 1

    def rerank(slots, manifest):

        # R4A passes a reconstructed observed graph.
        # E7 features must come from the exact bound
        # candidate pool, not an assumed graph schema.

        current = context["current_manifest"]

        assert manifest["query_id"] == current["query_id"]

        manifest = current

        if not slots:
            return slots

        original = slots[0]

        # Apply the real E7 pair quota before ranking.
        # Never create additional eligible actions.

        # Registered historical views are NOT
        # executable recovery actions.
        executable_views = set(
            context["available_recovery_views"]
        )

        slots = [
            slot for slot in slots
            if (
                slot[1]["type"] != "RECOVER_VIEW"
                or slot[1]["view_id"] in executable_views
            )
        ]

        if not slots:
            return slots

        if context["pair_budget_remaining"] == 0:

            slots = [
                slot for slot in slots
                if slot[1]["type"] != "PAIR_IDENTITY"
            ]

        if not slots:
            return slots

        latest = context["t09"]

        reconciled = context["reconciliation"]

        v7 = context.get("v7")

        n = manifest["baseline_count"]

        contraction = (
            v7 is not None
            and v7["count_proposal"] < n
        )

        expansion = (
            v7 is not None
            and v7.get("v75", {}).get("accepted", False)
            and v7["v75"]["standalone_count"] > n
        )

        prefer_baseline = contraction and not expansion

        query_route = (
            "CONFLICT" if contraction and expansion
            else "CONTRACTION" if contraction
            else "EXPANSION" if expansion
            else "NEUTRAL"
        )

        payload = manifest.get(
            "metadata", {}
        ).get("r4b_live_c1", {})

        features = payload.get(
            "per_candidate", {}
        )

        by_id = {
            c["candidate_id"]: c
            for role in ("baseline", "rescue")
            for c in manifest[role]
        }

        rescue_ids = {
            c["candidate_id"]
            for c in manifest["rescue"]
        }

        v7_negative = set()

        v7_disagreement = False

        if v7 is not None:

            v7_negative = {
                x["candidate_id"]
                for x in v7["observations"]
                if x["graph_verdict"] == "NO"
            }

            v7_disagreement = (
                v7["count_proposal"]
                != manifest["baseline_count"]
                or v7["target_evidence"] == "STRONG"
                and bool(v7_negative)
            )

        unresolved = (
            latest["decision"] == "ABSTAIN"
            or bool(latest["blocking_issues"])
        )

        choice = 0
        reason = "ORIGINAL_T08"

        # Recovery is selected only when T08 has
        # already made that action eligible.
        if (
            unresolved
            and manifest["baseline_count"] <= 3
            and not context["recovery_count"]
            and not prefer_baseline
        ):

            recovery = [
                i for i, s in enumerate(slots)
                if s[1]["type"] == "RECOVER_VIEW"
            ]

            if recovery:

                choice = recovery[0]

                reason = (
                    "E7_UNRESOLVED_LOW_COUNT_RECOVERY"
                )

        # If the joint solver still abstains, prioritize
        # eligible cross-view identity actions.

        if (
            reason == "ORIGINAL_T08"
            and unresolved
            and reconciled["safe_iic_eligible"] >= 2
        ):

            pair = [
                i for i, s in enumerate(slots)
                if s[1]["type"] == "PAIR_IDENTITY"
                and by_id[s[1]["a"]]["view_id"]
                != by_id[s[1]["b"]]["view_id"]
            ]

            if pair:

                choice = pair[0]

                reason = (
                    "E7_CROSS_VIEW_IDENTITY"
                )

        if (
            reason == "ORIGINAL_T08"
            and unresolved
        ):

            unary = [
                (i, s)
                for i, s in enumerate(slots)
                if s[1]["type"] in {
                    "REGION_SEMANTIC",
                    "REGION_WHOLE"
                }
            ]

            def rank(entry):

                i, slot = entry

                cid = slot[1]["candidate_id"]

                if cid in rescue_ids:

                    return (
                        1 if prefer_baseline else -1,
                        *rescue_priority(
                            slot[1],
                            by_id[cid],
                            context["observed_events"],
                            context["tile_lookup"],
                            i
                        )
                    )

                f = features.get(cid, {})

                a3 = f.get("a3_score")
                v4 = f.get("v4_contribution")

                risk = 0.0

                if a3 is not None and v4 is not None:

                    assert math.isfinite(a3)
                    assert math.isfinite(v4)

                    # Original R4D count-impact heuristic.
                    risk = max(
                        1.0 - a3,
                        min(1.0, abs(v4 - 1.0))
                    )

                return (
                    -int(cid in rescue_ids),
                    -int(
                        v7_disagreement
                        and cid in v7_negative
                    ),
                    -risk,
                    i
                )

            if unary:

                choice, _ = min(
                    unary,
                    key=rank
                )

                reason = (
                    "E7_C1_V7_SOLVER_AWARE_RANKING"
                )

        selected = slots[choice]

        context["ranking_audit"].append({
            "original_action": original[1],
            "selected_action": selected[1],
            "reason": reason,
            "changed": original[1] != selected[1],
            "strict_decision": latest["decision"],
            "blocking_issues": latest["blocking_issues"],
            "fqie_count": reconciled["fqie_count"],
            "v7_disagreement": v7_disagreement,
            "query_route": query_route,
            "prefer_baseline": prefer_baseline,
            "eligible_action_count": len(slots),
            "calibrated": False
        })

        if reason == "ORIGINAL_T08":
            return slots

        selected = (
            selected[0],
            selected[1],
            reason
        )

        return [
            selected,
            *[
                s for i, s in enumerate(slots)
                if i != choice
            ]
        ]

    patched = code.replace(
        anchor,
        "    slots = _e7_rerank(slots, manifest)\n"
        + anchor,
        1
    )

    name = "countlab.method.thu_t08_e7_variant"

    variant = types.ModuleType(name)

    variant.__file__ = str(path)
    variant.__package__ = "countlab.method"
    variant.__dict__["_e7_rerank"] = rerank

    sys.modules[name] = variant

    exec(
        compile(patched, str(path), "exec"),
        variant.__dict__
    )

    from e7_t08_compat import bind_original_adapter

    return bind_original_adapter(
        variant,
        context
    )
