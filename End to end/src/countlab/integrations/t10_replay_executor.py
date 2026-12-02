"""T10 offline replay executor for UNICOUNT CPU E2E.

No GPU or Qwen model calls are performed.
Missing evidence is not interpreted as NO.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from countlab.method.joint_solver_v2 import validate_event_contract
from countlab.method.t03_contract_v1 import validate_candidate_pool


BANK_SCHEMA = "countlab_t10_replay_bank_v0"

OPERATIONS = {
    "REGION_SEMANTIC",
    "REGION_WHOLE",
    "PAIR_IDENTITY",
    "RECOVER_VIEW",
}


def reject_gt(value: Any) -> None:
    """Ensure evaluation labels never enter inference."""

    forbidden = {
        "gt", "gtcount", "groundtruth", "groundtruthcount",
        "truecount", "targetcount", "counttarget",
        "presencelabel", "labelcount", "annotation",
        "annotations", "isabsent", "ispresent",
        "oraclecount", "pairtype",
    }

    if isinstance(value, dict):
        for key, child in value.items():
            normalized = "".join(
                c for c in str(key).casefold() if c.isalnum()
            )
            if normalized in forbidden or normalized.startswith("groundtruth"):
                raise ValueError(f"GT field forbidden: {key}")

            reject_gt(child)

    elif isinstance(value, list):
        for child in value:
            reject_gt(child)


def action_key(action: dict) -> tuple:
    """Convert an action to a deterministic lookup key."""

    if not isinstance(action, dict):
        raise ValueError("Action must be a dictionary")

    kind = action.get("type")

    if kind in ("REGION_SEMANTIC", "REGION_WHOLE"):
        if set(action) != {"type", "candidate_id"}:
            raise ValueError("Invalid region action")

        candidate = action["candidate_id"]

        if not isinstance(candidate, str) or not candidate:
            raise ValueError("Invalid candidate ID")

        return kind, candidate

    if kind == "PAIR_IDENTITY":
        if set(action) != {"type", "a", "b"}:
            raise ValueError("Invalid pair action")

        a, b = action["a"], action["b"]

        if not isinstance(a, str) or not isinstance(b, str):
            raise ValueError("Invalid pair IDs")

        if not a or not b or a >= b:
            raise ValueError("Pair IDs must be distinct and sorted")

        return kind, a, b

    if kind == "RECOVER_VIEW":
        if set(action) != {"type", "view_id"}:
            raise ValueError("Invalid recovery action")

        view = action["view_id"]

        if not isinstance(view, str) or not view:
            raise ValueError("Invalid view ID")

        return kind, view

    raise ValueError("Unsupported action")


@dataclass(frozen=True)
class ReplayExecution:
    status: str
    event: dict | None
    rescues: list[dict]
    provenance: str


class ReplayActionExecutor:
    """Execute actions using a frozen GT-free evidence bank."""

    def __init__(self, bank: dict, *, manifest: dict):

        validate_candidate_pool(manifest)
        reject_gt(bank)

        required = {
            "schema", "image_id", "query_id",
            "evidence_origin", "records",
        }

        if not isinstance(bank, dict) or set(bank) != required:
            raise ValueError("Invalid T10 bank fields")

        if bank["schema"] != BANK_SCHEMA:
            raise ValueError("Invalid bank schema")

        if bank["evidence_origin"] not in (
            "SYNTHETIC", "RECORDED_REAL"
        ):
            raise ValueError("Invalid evidence origin")

        if (
            bank["image_id"] != manifest["image_id"]
            or bank["query_id"] != manifest["query_id"]
        ):
            raise ValueError("Image/query mismatch")

        if not isinstance(bank["records"], list):
            raise ValueError("Records must be a list")

        self.evidence_origin = bank["evidence_origin"]
        self._entries = {}
        self._consumed = set()

        used_refs = set()

        for record in bank["records"]:

            action = record["action"]
            key = action_key(action)

            if key in self._entries:
                raise ValueError("Duplicate action in bank")

            if action["type"] == "RECOVER_VIEW":

                if set(record) != {"action", "rescues"}:
                    raise ValueError("Invalid recovery record")

                if not isinstance(record["rescues"], list):
                    raise ValueError("Invalid recovery proposals")

                for proposal in record["rescues"]:

                    if proposal.get("view_id") != action["view_id"]:
                        raise ValueError("Recovery view mismatch")

            else:
                if set(record) != {"action", "event"}:
                    raise ValueError("Invalid event record")

                event = record["event"]
                validate_event_contract([event])

                if event["op"] != action["type"]:
                    raise ValueError("Action/event mismatch")

                if action["type"] == "PAIR_IDENTITY":
                    if sorted([event["a"], event["b"]]) != [
                        action["a"], action["b"]
                    ]:
                        raise ValueError("Pair target mismatch")

                else:
                    if event["candidate_id"] != action["candidate_id"]:
                        raise ValueError("Candidate target mismatch")

                ref = event["evidence_ref"]

                if ref in used_refs:
                    raise ValueError("Duplicate evidence reference")

                used_refs.add(ref)

            self._entries[key] = deepcopy(record)

    def execute(self, action: dict) -> ReplayExecution:

        key = action_key(action)

        if key in self._consumed:
            raise ValueError("Action was already executed")

        self._consumed.add(key)

        record = self._entries.get(key)

        if record is None:
            return ReplayExecution(
                status="MISSING_REPLAY_RECORD",
                event=None,
                rescues=[],
                provenance=self.evidence_origin,
            )

        if action["type"] == "RECOVER_VIEW":
            return ReplayExecution(
                status="REPLAYED_RECOVERY",
                event=None,
                rescues=deepcopy(record["rescues"]),
                provenance=self.evidence_origin,
            )

        return ReplayExecution(
            status="REPLAYED_OBSERVATION",
            event=deepcopy(record["event"]),
            rescues=[],
            provenance=self.evidence_origin,
        )
