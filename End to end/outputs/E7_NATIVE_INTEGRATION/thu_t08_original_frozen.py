"""T08 / Thư: GT-blind, deterministic next-action heuristic for UNICOUNT v2.

This module chooses ONE action. It does not run CountGD++, call Qwen,
write evidence, execute a full active feedback loop (T11), or calibrate p(N=0).
Qwen call slots and detector-call slots are *budget accounting*, not measured
runtime/costs. The C2 action executor and C3 solver own execution/output.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from .schema import box_iou, parse_input

SCHEMA = "countlab_thu_t08_action_policy_v1"
ACTIONS = frozenset({
    "REGION_SEMANTIC", "REGION_WHOLE", "PAIR_IDENTITY", "RECOVER_VIEW"
})
# The shared v1 schema checks its own forbidden keys. This extends that
# exclusion to presence annotations and target counts in all T08 inputs.
FORBIDDEN_GT_KEYS = frozenset({
    "gt", "ground_truth", "ground_truth_count", "gt_count",
    "true_count", "target_count", "label_count", "presence_label",
    "count_target", "source_gt_count", "annotation_label",
    "is_absent", "is_present", "ground_truth_presence", "gt_presence",
    "gt_instances", "oracle_instance_id", "oracle_relation",
    "label_status", "pair_type",
})


def _no_gt(value: Any, path: str = "root") -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if str(key).casefold() in FORBIDDEN_GT_KEYS:
                raise ValueError(f"GT/label field is forbidden at {path}.{key}")
            _no_gt(child, f"{path}.{key}")
    elif isinstance(value, list):
        for i, child in enumerate(value):
            _no_gt(child, f"{path}[{i}]")


def _digest(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _integer(name: str, val: Any, *, minimum: int = 0) -> int:
    if type(val) is not int or val < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return val


@dataclass(frozen=True)
class T08Policy:
    max_qwen_calls: int
    max_detector_calls: int
    max_recovery_views: int
    max_steps: int
    detector_calls_per_view: int
    recover_when_candidate_count_le: int
    min_pair_iou: float
    b8_all_verify_qwen_calls: int | None
    max_b8_fraction: float
    strategy: str
    seed: int

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "T08Policy":
        if not isinstance(raw, dict):
            raise ValueError("policy must be a JSON object")
        _no_gt(raw)
        fields = {
            "schema", "max_qwen_calls", "max_detector_calls", "max_recovery_views",
            "max_steps", "detector_calls_per_view", "recover_when_candidate_count_le",
            "min_pair_iou", "b8_all_verify_qwen_calls", "max_b8_fraction",
            "strategy", "seed",
        }
        if set(raw) != fields or raw.get("schema") != SCHEMA:
            raise ValueError("policy keys/schema must match the locked T08 v1 contract")
        n = {name: _integer(name, raw[name], minimum=1 if name in {
            "max_steps", "detector_calls_per_view"
        } else 0) for name in (
            "max_qwen_calls", "max_detector_calls", "max_recovery_views", "max_steps",
            "detector_calls_per_view", "recover_when_candidate_count_le", "seed"
        )}
        if raw["strategy"] not in {
            "impact_heuristic", "confidence_uncertainty", "margin_proxy", "hash_random"
        }:
            raise ValueError("unknown frozen ranking strategy")
        pair_iou, fraction = raw["min_pair_iou"], raw["max_b8_fraction"]
        if (type(pair_iou) not in (int, float) or not math.isfinite(pair_iou)
                or not 0 < pair_iou <= 1):
            raise ValueError("min_pair_iou must be in (0,1]")
        if (type(fraction) not in (int, float) or not math.isfinite(fraction)
                or float(fraction) != 0.5):
            raise ValueError("primary B7 comparison requires max_b8_fraction=0.5")
        b8 = raw["b8_all_verify_qwen_calls"]
        if b8 is not None:
            _integer("b8_all_verify_qwen_calls", b8, minimum=0)
            if n["max_qwen_calls"] > (b8 // 2):
                raise ValueError("Qwen budget exceeds 50% of frozen B8 reference")
        return cls(**n, min_pair_iou=float(pair_iou),
                   b8_all_verify_qwen_calls=b8, max_b8_fraction=0.5,
                   strategy=raw["strategy"])

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEMA, **{k: getattr(self, k) for k in (
            "max_qwen_calls", "max_detector_calls", "max_recovery_views", "max_steps",
            "detector_calls_per_view", "recover_when_candidate_count_le",
            "min_pair_iou", "b8_all_verify_qwen_calls", "max_b8_fraction",
            "strategy", "seed"
        )}}


def _validate_history(history: list[dict], ids: set[str], views: list[str]) -> tuple[set[tuple], int, int, int]:
    if not isinstance(history, list):
        raise ValueError("history must be a list of already-attempted actions")
    used = set()
    qwen, detector, recovery = 0, 0, 0
    for i, action in enumerate(history):
        if not isinstance(action, dict) or not isinstance(action.get("type"), str):
            raise ValueError(f"history[{i}] must be an action object")
        kind = action["type"]
        if kind not in ACTIONS:
            raise ValueError(f"history[{i}] unsupported action")
        if kind.startswith("REGION_"):
            if set(action) != {"type", "candidate_id"} or action["candidate_id"] not in ids:
                raise ValueError(f"history[{i}] unknown candidate")
            key = kind, action["candidate_id"]
            qwen += 1
        elif kind == "PAIR_IDENTITY":
            if set(action) != {"type", "a", "b"}:
                raise ValueError(f"history[{i}] invalid pair")
            a, b = action["a"], action["b"]
            if a not in ids or b not in ids or a >= b:
                raise ValueError(f"history[{i}] pair must be sorted and distinct")
            key = kind, a, b
            qwen += 1
        else:
            if set(action) != {"type", "view_id"} or action["view_id"] not in views:
                raise ValueError(f"history[{i}] unregistered recovery view")
            key = kind, action["view_id"]
            recovery += 1
        if key in used:
            raise ValueError(f"history[{i}] repeated action: {key}")
        used.add(key)
    return used, qwen, detector, recovery


def plan_next_action(manifest: dict, policy: dict, *,
                     available_recovery_views: list[str] | None = None,
                     history: list[dict] | None = None) -> dict[str, Any]:
    """Choose a GT-free next action based on the current updated graph snapshot.

    The caller MUST pass a fresh manifest after each C2/C3 observation. A
    history entry consumes a budget slot even if Qwen returned UNKNOWN or
    failed. No Qwen evidence, source labels, or GT is examined for ranking.
    """
    _no_gt(manifest)
    _no_gt(history if history is not None else [])
    parsed_policy = T08Policy.parse(policy)
    baseline, rescue, edges = parse_input(manifest)
    candidates = baseline + rescue
    candidate_ids = {x.candidate_id for x in candidates}
    query_id = str(manifest["query_id"])
    if query_id.upper().startswith(("POS__", "HARD__")):
        raise ValueError("label-encoded historical query ID forbidden in T08 inference")

    views = [] if available_recovery_views is None else available_recovery_views
    if (not isinstance(views, list) or len(views) != len(set(views))
            or not all(isinstance(v, str) and v.strip() and len(v) <= 128 for v in views)):
        raise ValueError("available recovery views must be unique nonempty strings")
    actions = [] if history is None else history
    attempted, used_qwen, _, used_recovery = _validate_history(actions, candidate_ids, views)
    # A recovery view corresponds to an *estimated* fixed CountGD++ number
    # of detector calls. This is not actual observed calls or GPU billing.
    used_detector = used_recovery * parsed_policy.detector_calls_per_view
    if (used_qwen > parsed_policy.max_qwen_calls
            or used_detector > parsed_policy.max_detector_calls
            or used_recovery > parsed_policy.max_recovery_views
            or len(actions) > parsed_policy.max_steps):
        raise ValueError("history exceeds frozen action budget")

    remaining_qwen = parsed_policy.max_qwen_calls - used_qwen
    remaining_detector = parsed_policy.max_detector_calls - used_detector
    remaining_recovery = parsed_policy.max_recovery_views - used_recovery
    slots = []
    confidences = [p.confidence for p in candidates if p.confidence is not None]
    confidence_max = max(confidences) if confidences else None
    # Proxy only: a failed search cannot establish absence or search coverage.
    zero_candidate = len(candidates) == 0
    coverage_warning = ("NO_CANDIDATE_NOT_ABSENCE_EVIDENCE" if zero_candidate
                        else "COVERAGE_UNCALIBRATED")

    if len(actions) < parsed_policy.max_steps:
        if remaining_detector >= parsed_policy.detector_calls_per_view and remaining_recovery > 0:
            for view in views:
                action = {"type": "RECOVER_VIEW", "view_id": view}
                if ("RECOVER_VIEW", view) in attempted:
                    continue
                if zero_candidate:
                    priority = 4.0  # zero-count search failure must be investigated
                elif len(candidates) <= parsed_policy.recover_when_candidate_count_le:
                    priority = 0.65
                else:
                    priority = 0.0
                if priority > 0:
                    slots.append((priority, action, "SEARCH_COVERAGE_HEURISTIC"))

        if remaining_qwen > 0:
            for p in candidates:
                conf = 0.5 if p.confidence is None else p.confidence
                uncertainty = 1.0 - conf
                for field, evidence in (("REGION_SEMANTIC", p.semantic),
                                        ("REGION_WHOLE", p.whole)):
                    if evidence != "UNKNOWN" or (field, p.candidate_id) in attempted:
                        continue
                    # A rescue already rejected by either unary NO cannot
                    # become a positive instance under the conservative C3
                    # YES/YES admission rule: do not spend another Qwen call.
                    if p.role == "rescue" and (p.semantic == "NO" or p.whole == "NO"):
                        continue
                    # One uncertain baseline can change the count by one;
                    # an accepted rescue also carries one-instance impact.
                    role_weight = 0.35 if p.role == "baseline" else 0.25
                    value = 0.7 + 0.55 * uncertainty + role_weight
                    slots.append((value, {"type": field, "candidate_id": p.candidate_id},
                                  "UNRESOLVED_CANDIDATE_COUNT_IMPACT_PROXY"))

            for i, a in enumerate(candidates):
                for b in candidates[i + 1:]:
                    if a.view_id == b.view_id:
                        continue
                    # T07 online pairwise executor only permits YES/YES on
                    # both candidates, so never request an ineligible pair.
                    if (a.semantic, a.whole) != ("YES", "YES"):
                        continue
                    if (b.semantic, b.whole) != ("YES", "YES"):
                        continue
                    iou = box_iou(a.box, b.box)
                    if iou < parsed_policy.min_pair_iou:
                        continue
                    left, right = sorted((a.candidate_id, b.candidate_id))
                    key = (left, right)
                    if key in edges or ("PAIR_IDENTITY", left, right) in attempted:
                        continue
                    # Evidence mismatch increases ambiguity, but cannot imply SAME.
                    priority = 1.1 + 0.7 * iou + (0.15 if a.role != b.role else 0.0)
                    slots.append((priority, {"type": "PAIR_IDENTITY", "a": left, "b": right},
                                  "POTENTIAL_DUPLICATE_OR_COLLISION_PROXY"))

    # Frozen heuristic and ablations share EXACTLY the same eligible actions.
    # No GT, observed outcome or future-turn information affects ranking.
    strategy = parsed_policy.strategy
    if strategy != "impact_heuristic":
        by_id = {p.candidate_id: p for p in candidates}
        def rank_action(entry: tuple) -> tuple:
            _, action, reason = entry
            key = json.dumps(action, sort_keys=True)
            if strategy == "hash_random":
                # Deterministic random baseline, not Python's salted hash.
                digest = hashlib.sha256(f"{parsed_policy.seed}:{query_id}:{key}".encode()).hexdigest()
                return (-int(digest, 16), key)
            if action["type"] == "RECOVER_VIEW":
                score = 2.0 if zero_candidate else 0.1
            else:
                ps = ([by_id[action["candidate_id"]]] if "candidate_id" in action else
                      [by_id[action["a"]], by_id[action["b"]]])
                scores = [0.5 if p.confidence is None else p.confidence for p in ps]
                if strategy == "confidence_uncertainty":
                    score = sum(1.0 - c for c in scores) / len(scores)
                else:  # margin_proxy -- raw score-distance proxy, not a learned margin
                    score = sum(1.0 - 2.0 * abs(c - 0.5) for c in scores) / len(scores)
            return (-score, key)
        slots.sort(key=rank_action)
    else:
        slots.sort(key=lambda x: (-x[0], json.dumps(x[1], sort_keys=True)))
    if slots:
        priority, next_action, reason = slots[0]
        terminal = "CONTINUE"
    else:
        priority, next_action = 0.0, {"type": "STOP"}
        reason = "BUDGET_EXHAUSTED_OR_NO_ELIGIBLE_ACTION"
        terminal = ("ABSTAIN_RECOMMENDED_NOT_FINAL_DECISION" if zero_candidate
                    else "DEFER_FINAL_ZERO_K_ABSTAIN_TO_C3")

    return {
        "schema": "countlab_thu_t08_next_action_v1",
        "query_id": query_id, "image_id": str(manifest["image_id"]),
        "pool_sha256": _digest(manifest),
        "policy_sha256": _digest(parsed_policy.to_dict()),
        "history_sha256": _digest(actions),
        "selected_action": next_action,
        "heuristic_priority_proxy": round(priority, 8),
        "reason": reason, "terminal_intent": terminal,
        "selection_strategy": parsed_policy.strategy,
        "query_state": {
            "n_candidates": len(candidates), "baseline_count": len(baseline),
            "rescue_count": len(rescue), "confidence_max": confidence_max,
            "coverage_warning": coverage_warning,
            "is_calibrated_absence_probability": False,
        },
        "budget": {
            "qwen_slots_used": used_qwen,
            "qwen_slots_remaining": remaining_qwen,
            "recovery_views_used": used_recovery,
            "recovery_views_remaining": remaining_recovery,
            "detector_call_slots_used": used_detector,
            "detector_call_slots_remaining": remaining_detector,
            "step_slots_remaining": parsed_policy.max_steps - len(actions),
            "b8_50_percent_arithmetic_checked": parsed_policy.b8_all_verify_qwen_calls is not None,
        },
        "limitations": [
            "T08 is an uncalibrated GT-blind heuristic, not a learned/validated risk model",
            "Slots are planned action counts, not observed GPU calls/cost or tokens",
            "T11 must apply action, update graph via C2/C3, and invoke this planner again",
            "STOP is not a zero/positive count decision; C3 owns ZERO/K/ABSTAIN",
        ],
        "g0_data_decision": "HOLD",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="C1 T08 next-action request from a frozen GT-free candidate pool")
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--view", action="append", default=[], help="eligible frozen recovery view ID (repeatable)")
    parser.add_argument("--history", type=Path, help="JSON array of previously attempted actions")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.out_dir.exists():
        raise FileExistsError(f"create-only directory already exists: {args.out_dir}")
    pool = json.loads(args.pool.read_text(encoding="utf-8"))
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    history = (json.loads(args.history.read_text(encoding="utf-8")) if args.history else [])
    output = plan_next_action(pool, policy, available_recovery_views=args.view, history=history)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "next_action.json").write_text(
        json.dumps(output, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: output[k] for k in ("selected_action", "reason", "terminal_intent", "query_state", "budget")},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
