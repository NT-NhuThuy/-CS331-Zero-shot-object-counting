"""UNICOUNT V2 adaptive execution orchestrator."""

import time

from decision_policy import decide, POLICY_VERSION


def run_query(
    request,
    *,
    baseline_provider,
    loc_provider,
    thu_provider,
    native_provider
):
    """
    Execute providers conditionally.

    Provider exceptions propagate to the caller.
    Missing evidence must not become fabricated
    negative evidence or an artificial zero count.
    """

    started = time.monotonic()

    stages = []
    timings = {}

    def execute(name, provider, *args):

        t0 = time.monotonic()

        result = provider(*args)

        if not isinstance(result, dict):
            raise ValueError(
                f"{name}: invalid response"
            )

        if result.get("gt_used") is not False:
            raise ValueError(
                f"{name}: GT-free contract violated"
            )

        timings[name] = time.monotonic() - t0
        stages.append(name)

        return result

    # Stage 1: baseline detection.

    base = execute(
        "BASELINE",
        baseline_provider,
        request
    )

    n = base["count"]

    if type(n) is not int or n < 0:
        raise ValueError("Invalid baseline count")

    # Stage 2: original Loc correction.

    loc = execute(
        "LOC",
        loc_provider,
        request,
        base
    )

    loc_count = loc["count"]

    if type(loc_count) is not int or loc_count < 0:
        raise ValueError("Invalid Loc count")

    # Early exit: do not invoke Thu or Native.

    if loc_count != n:

        decision = decide(
            baseline=n,
            loc_count=loc_count
        )

        return {
            "policy_version": POLICY_VERSION,
            "count": decision["count"],
            "route": decision["route"],
            "baseline": n,
            "loc_count": loc_count,
            "native_executed": False,
            "native_calls": 0,
            "certification": {
                "decision": "ABSTAIN",
                "count": None,
                "reason": "VERIFICATION_NOT_EXECUTED"
            },
            "executed_stages": stages,
            "stage_seconds": timings,
            "wall_seconds": time.monotonic() - started,
            "gt_used": False
        }

    # Stage 3: original Thu structural evidence.

    thu = execute(
        "THU",
        thu_provider,
        request,
        base
    )

    # Stage 4: original native controller.

    native = execute(
        "NATIVE",
        native_provider,
        request,
        base,
        loc,
        thu
    )

    calls = native["native_calls"]

    if type(calls) is not int or calls < 0:
        raise ValueError("Invalid native call count")

    # Stage 5: frozen point estimator.

    decision = decide(
        baseline=n,
        loc_count=loc_count,
        native_count=native["count"],
        dual_yes=native["dual_yes"],
        thu_clip=thu["clip_count"],
        joint_accepted=thu["joint_accepted"]
    )

    strict = native["strict_decision"]
    strict_count = native["strict_count"]

    if strict not in {"ZERO", "K", "ABSTAIN"}:
        raise ValueError("Invalid strict decision")

    if strict == "ABSTAIN" and strict_count is not None:
        raise ValueError("Invalid abstention")

    if strict == "ZERO" and strict_count != 0:
        raise ValueError("Invalid ZERO certification")

    if strict == "K" and (
        type(strict_count) is not int
        or strict_count <= 0
    ):
        raise ValueError("Invalid K certification")

    return {
        "policy_version": POLICY_VERSION,
        "count": decision["count"],
        "route": decision["route"],
        "baseline": n,
        "loc_count": loc_count,
        "native_count": native["count"],
        "thu_clip_count": thu["clip_count"],
        "native_executed": True,
        "native_calls": calls,
        "certification": {
            "decision": strict,
            "count": strict_count,
            "scope": "NATIVE_EVIDENCE_GRAPH",
            "point_count_matches": (
                strict != "ABSTAIN"
                and strict_count == decision["count"]
            )
        },
        "executed_stages": stages,
        "stage_seconds": timings,
        "wall_seconds": time.monotonic() - started,
        "gt_used": False
    }
