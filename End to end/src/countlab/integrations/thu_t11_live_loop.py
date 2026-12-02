"""T11 active loop using T10's live action interface.

Works with injected CPU backends or real pinned GPU backends.
T08 selects actions; T10 executes; T09 reasons from observations.

No GT, no scene-zero certification, no assumed model parity.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from countlab.integrations.t10_live_recovery import (
    LiveQwenRecoveryExecutor,
)
from countlab.method.thu_t08_policy import plan_next_action
from countlab.method.t03_contract_v1 import validate_candidate_pool
from countlab.method.joint_solver_v2 import validate_event_contract
from countlab.method.t09_delivery_v1 import run_t09_delivery


def run_t11_live(
    executor: LiveQwenRecoveryExecutor,
    *,
    max_actions: int = 8,
    max_pair_actions: int = 4,
    solver_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one active image-query session.

    The executor is initialized outside this function with
    the frozen detector pool, image, verifier and provider.
    """

    if not isinstance(executor, LiveQwenRecoveryExecutor):
        raise TypeError("LiveQwenRecoveryExecutor required")

    if executor.used_actions or executor.execution_log:
        raise ValueError("T11 requires a fresh executor")

    pool = deepcopy(executor.manifest)
    validate_candidate_pool(pool)

    baseline_count = pool["baseline_count"]

    events = []
    history = []
    trace = []
    evidence_refs = set()

    latest = run_t09_delivery(
        pool,
        events,
        fallback_count=baseline_count,
        config=solver_config,
    )

    initial_decision = latest["decision"]

    while True:
        plan = plan_next_action(
            pool,
            observed_events=events,
            history=history,
            recovery_views=executor.available_recovery_views,
            max_actions=max_actions,
            max_pair_actions=max_pair_actions,
        )

        if plan["status"] == "STOP":
            stop_reason = plan["reason"]
            break

        action = deepcopy(plan["action"])
        op = action["type"]

        result = executor.execute(action)

        added_ids = []
        observed_event = None

        if op == "RECOVER_VIEW":
            if result.event is not None:
                raise ValueError(
                    "Recovery must not fabricate a Qwen event"
                )

            proposed_pool = deepcopy(pool)
            proposed_pool["rescue"].extend(
                deepcopy(result.rescues)
            )

            validate_candidate_pool(proposed_pool)

            # T10 already updated its internal manifest.
            # Verify synchronization instead of adding twice.
            if executor.manifest != proposed_pool:
                raise ValueError(
                    "T10/T11 recovery manifest mismatch"
                )

            pool = proposed_pool
            added_ids = [
                p["candidate_id"]
                for p in result.rescues
            ]

        else:
            if result.rescues:
                raise ValueError(
                    "Non-recovery action returned candidates"
                )

            event = deepcopy(result.event)

            validate_event_contract([event])

            if event["op"] != op:
                raise ValueError("Action/event operation mismatch")

            if op == "PAIR_IDENTITY":
                if sorted((event["a"], event["b"])) != [
                    action["a"], action["b"]
                ]:
                    raise ValueError(
                        "Pair observation target mismatch"
                    )
            elif event["candidate_id"] != action["candidate_id"]:
                raise ValueError(
                    "Region observation target mismatch"
                )

            ref = event["evidence_ref"]

            if ref in evidence_refs:
                raise ValueError("Duplicate evidence reference")

            evidence_refs.add(ref)
            events.append(event)
            observed_event = event

            if executor.manifest != pool:
                raise ValueError(
                    "T10 unexpectedly changed candidate pool"
                )

        history.append(action)

        # Recompute graph after every executed action.
        latest = run_t09_delivery(
            pool,
            events,
            fallback_count=baseline_count,
            config=solver_config,
        )

        trace.append({
            "step": len(history),
            "action": action,
            "policy_reason": plan["reason"],
            "execution_status": result.status,
            "evidence_origin": result.provenance,
            "observed_event": observed_event,
            "new_candidate_ids": added_ids,
            "t09_decision": latest["decision"],
            "t09_count": latest["count"],
            "t09_blocking_issues": deepcopy(
                latest["blocking_issues"]
            ),
        })

    validate_candidate_pool(pool)

    logs = deepcopy(executor.execution_log)

    return {
        "schema": "countlab_t11_live_v0",
        "image_id": pool["image_id"],
        "query_id": pool["query_id"],
        "execution_mode": "LIVE_EXECUTOR_INTERFACE",
        "qwen_origin": executor.origin,
        "recovery_origin": executor.recovery_origin,
        "original_baseline_count": baseline_count,
        "initial_t09_decision": initial_decision,
        "final_candidate_pool": pool,
        "observed_events": events,
        "action_trace": trace,
        "execution_log": logs,
        "actions_attempted": len(history),
        "observed_event_count": len(events),
        "recovered_candidates": (
            len(pool["rescue"])
            - len(executor.manifest["rescue"])
            + sum(
                len(t["new_candidate_ids"])
                for t in trace
            )
        ),
        "qwen_generation_attempts_logged": sum(
            log.get("generation_attempts", 0)
            for log in logs
        ),
        "policy_stop_reason": stop_reason,
        "final_t09_result": latest,
        "gpu_cost_measured": False,
        "gt_used": False,
        "scene_zero_certified": False,
        "limitations": [
            "T09 decisions are conditional on observed candidates",
            "T08 policy is heuristic, not calibrated",
            "Test-double runs are not real GPU inference",
            "GPU memory and token costs are not yet measured",
            "No scene-wide absence certification",
        ],
    }
