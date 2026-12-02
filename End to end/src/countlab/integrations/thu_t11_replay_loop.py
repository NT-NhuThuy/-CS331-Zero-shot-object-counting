"""T11 CPU E2E replay loop for UNICOUNT v0.

T08 policy -> T10 replay executor -> T09 graph solver.
No GPU/Qwen calls. No GT. No scene-zero certification.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from countlab.integrations.t10_replay_executor import (
    ReplayActionExecutor,
)
from countlab.method.thu_t08_policy import plan_next_action
from countlab.method.t03_contract_v1 import validate_candidate_pool
from countlab.method.t09_delivery_v1 import run_t09_delivery


def run_t11_replay(
    manifest: dict[str, Any],
    bank: dict[str, Any],
    *,
    recovery_views: list[str] | None = None,
    max_actions: int = 8,
    max_pair_actions: int = 4,
    solver_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute deterministic CPU replay with C3 feedback.

    Missing evidence remains missing, never NO.
    Recovery extends the candidate pool but never the baseline.
    The T09 result is conditional on observed candidates.
    """

    validate_candidate_pool(manifest)

    current_pool = deepcopy(manifest)
    executor = ReplayActionExecutor(
        bank,
        manifest=current_pool,
    )

    observed_events = []
    action_history = []
    trace = []

    fallback_count = current_pool["baseline_count"]

    # Evaluate initial graph state before any action.
    latest = run_t09_delivery(
        current_pool,
        observed_events,
        fallback_count=fallback_count,
        config=solver_config,
    )

    initial_decision = latest["decision"]

    while True:

        # T08 chooses an action based on current observations.
        plan = plan_next_action(
            current_pool,
            observed_events=observed_events,
            history=action_history,
            recovery_views=recovery_views,
            max_actions=max_actions,
            max_pair_actions=max_pair_actions,
        )

        if plan["status"] == "STOP":
            stop_reason = plan["reason"]
            break

        action = deepcopy(plan["action"])

        # T10 replays the frozen result of this action.
        execution = executor.execute(action)

        action_history.append(action)

        new_candidate_ids = []

        if execution.event is not None:
            observed_events.append(
                deepcopy(execution.event)
            )

        if execution.rescues:

            # Build a prospective pool and validate before
            # accepting newly recovered proposals.
            proposed = deepcopy(current_pool)

            proposed["rescue"].extend(
                deepcopy(execution.rescues)
            )

            # This also rejects duplicate candidate IDs,
            # invalid geometry and GT leakage.
            validate_candidate_pool(proposed)

            current_pool = proposed

            new_candidate_ids = [
                p["candidate_id"]
                for p in execution.rescues
            ]

        # T09 resolves the graph from ACTUALLY observed
        # evidence only; hidden manifest answers are ignored.
        latest = run_t09_delivery(
            current_pool,
            observed_events,
            fallback_count=fallback_count,
            config=solver_config,
        )

        trace.append({
            "step": len(action_history),
            "action": action,
            "policy_reason": plan["reason"],
            "execution_status": execution.status,
            "evidence_origin": execution.provenance,
            "observed_event": deepcopy(
                execution.event
            ),
            "new_candidate_ids": new_candidate_ids,
            "t09_decision": latest["decision"],
            "t09_count": latest["count"],
            "t09_fallback_count": latest[
                "evaluation_fallback_count"
            ],
            "t09_blocking_issues": deepcopy(
                latest["blocking_issues"]
            ),
        })

    validate_candidate_pool(current_pool)

    return {
        "schema": "countlab_t11_cpu_replay_v0",
        "image_id": current_pool["image_id"],
        "query_id": current_pool["query_id"],
        "query_text": current_pool["query_text"],
        "execution_mode": "CPU_REPLAY_NO_MODEL_CALLS",
        "evidence_origin": executor.evidence_origin,
        "initial_t09_decision": initial_decision,
        "original_baseline_count": fallback_count,
        "final_candidate_pool": current_pool,
        "observed_events": observed_events,
        "action_trace": trace,
        "actions_attempted": len(action_history),
        "observed_event_count": len(observed_events),
        "replayed_recovery_candidates": len(
            current_pool["rescue"]
        ) - len(manifest["rescue"]),
        "policy_stop_reason": stop_reason,
        "final_t09_result": latest,
        "model_calls_executed_by_t11": 0,
        "actual_model_calls": None,
        "measured_gpu_seconds": None,
        "gt_used": False,
        "scene_zero_certified": False,
        "limitations": [
            "CPU replay only; no GPU/Qwen inference executed",
            "Replay evidence is not independent truth",
            "T08 heuristic is not a calibrated active policy",
            "T09 count is conditional on observed candidate pool",
            "Policy STOP does not certify scene absence",
            "Real model calls and GPU cost are not measured",
        ],
    }
