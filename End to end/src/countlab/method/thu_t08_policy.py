"""T08: deterministic, GT-blind action policy for CPU E2E v0.

This is an integration heuristic, not a calibrated research policy.
No model calls, no ground truth, no certified scene absence.
"""

from __future__ import annotations

from itertools import combinations

from countlab.method.t03_contract_v1 import validate_candidate_pool
from countlab.method.joint_solver_v2 import validate_event_contract


REGION_OPS = ("REGION_SEMANTIC", "REGION_WHOLE")


def _key(action):
    kind = action["type"]

    if kind in REGION_OPS:
        return kind, action["candidate_id"]

    if kind == "PAIR_IDENTITY":
        a, b = sorted((action["a"], action["b"]))
        if a == b:
            raise ValueError("Pair candidates must differ")
        return kind, a, b

    if kind == "RECOVER_VIEW":
        return kind, action["view_id"]

    raise ValueError(f"Unsupported action: {kind}")


def _event_action(event):
    kind = event["op"]

    if kind in REGION_OPS:
        return {"type": kind, "candidate_id": event["candidate_id"]}

    return {
        "type": "PAIR_IDENTITY",
        "a": event["a"],
        "b": event["b"],
    }


def _priority(candidate):
    """Higher risk/uncertainty gets checked first."""
    risk = candidate.get("risk_hint")

    if risk is None:
        confidence = candidate.get("confidence")
        risk = (
            0.5 if confidence is None
            else 1.0 - abs(float(confidence) - 0.5) * 2.0
        )

    return (-float(risk), candidate["candidate_id"])


def plan_next_action(
    manifest,
    *,
    observed_events=None,
    history=None,
    recovery_views=None,
    max_actions=8,
    max_pair_actions=4,
):
    """Return one next action or an explicit STOP.

    History contains actions already attempted.
    Observed events are the only source of verifier answers.
    Hidden answers inside manifest candidates are ignored.
    """

    validate_candidate_pool(manifest)

    events = list(observed_events or [])
    actions = list(history or [])
    views = list(recovery_views or [])

    validate_event_contract(events)

    if type(max_actions) is not int or max_actions < 0:
        raise ValueError("max_actions must be nonnegative int")

    if type(max_pair_actions) is not int or max_pair_actions < 0:
        raise ValueError("max_pair_actions must be nonnegative int")

    def stop(reason):
        return {
            "status": "STOP",
            "action": None,
            "reason": reason,
            "actions_used": len(actions),
        }

    if len(actions) >= max_actions:
        return stop("ACTION_BUDGET_EXHAUSTED")

    candidates = manifest["baseline"] + manifest["rescue"]
    candidate_ids = {p["candidate_id"] for p in candidates}

    if not candidates:
        attempted = {_key(a) for a in actions}

        for view in views:
            action = {"type": "RECOVER_VIEW", "view_id": view}

            if _key(action) not in attempted:
                return {
                    "status": "ACTION",
                    "action": action,
                    "reason": "EMPTY_POOL_REQUIRES_RECOVERY",
                    "actions_used": len(actions),
                }

        return stop("NO_CANDIDATES_AND_NO_RECOVERY_LEFT")

    attempted = {_key(a) for a in actions}
    answers = {}

    for event in events:
        kind = event["op"]

        if kind == "PAIR_IDENTITY":
            if event["a"] not in candidate_ids or event["b"] not in candidate_ids:
                raise ValueError("Observed pair references unknown candidate")
        elif event["candidate_id"] not in candidate_ids:
            raise ValueError("Observed unary references unknown candidate")

        attempted.add(_key(_event_action(event)))

        if kind in REGION_OPS:
            slot = (event["candidate_id"], kind)
            answers.setdefault(slot, set()).add(event["verdict"])

    ordered = sorted(candidates, key=_priority)

    # Check individual candidates before pairwise identity.
    for candidate in ordered:
        cid = candidate["candidate_id"]

        for kind in REGION_OPS:
            action = {"type": kind, "candidate_id": cid}

            if _key(action) not in attempted:
                return {
                    "status": "ACTION",
                    "action": action,
                    "reason": "UNOBSERVED_REGION_EVIDENCE",
                    "actions_used": len(actions),
                }

    # Only sufficiently verified positive candidates can be paired.
    positive = []

    for candidate in ordered:
        cid = candidate["candidate_id"]

        semantic = answers.get((cid, "REGION_SEMANTIC"), set())
        whole = answers.get((cid, "REGION_WHOLE"), set())

        if semantic == {"YES"} and whole == {"YES"}:
            positive.append(cid)

    pairs_used = sum(
        1 for action in actions
        if action.get("type") == "PAIR_IDENTITY"
    )

    if pairs_used < max_pair_actions:
        for a, b in combinations(sorted(positive), 2):
            action = {"type": "PAIR_IDENTITY", "a": a, "b": b}

            if _key(action) not in attempted:
                return {
                    "status": "ACTION",
                    "action": action,
                    "reason": "POSITIVE_CANDIDATES_NEED_IDENTITY",
                    "actions_used": len(actions),
                }

    return stop("NO_MORE_ELIGIBLE_ACTIONS")
