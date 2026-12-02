"""Bridge official CountGD++ proposals to strict T03 candidate pools.

GT-blind, CPU-only transformation. No detector/model calls.
Candidate IDs, boxes and original detector provenance are preserved.
"""

from __future__ import annotations

from copy import deepcopy
import re

from countlab.integrations.countgd_official import PROTOCOL_ID
from countlab.method.t03_contract_v1 import validate_candidate_pool


CANDIDATE_FIELDS = {
    "candidate_id",
    "view_id",
    "box_xyxy",
    "confidence",
    "risk_hint",
    "evidence",
    "evidence_refs",
    "provenance",
}


def project_candidate(raw: dict) -> dict:
    """Move detector-specific fields into candidate provenance."""

    if not isinstance(raw, dict):
        raise ValueError("Candidate must be a dictionary")

    # Never accept precomputed verifier answers as real observations.
    evidence = raw.get("evidence", {})

    if not isinstance(evidence, dict):
        raise ValueError("Invalid source evidence")

    if any(
        key not in {"semantic", "whole_instance"}
        or value != "UNKNOWN"
        for key, value in evidence.items()
    ):
        raise ValueError(
            "Detector source must not supply decisive verifier answers"
        )

    result = deepcopy({
        key: value
        for key, value in raw.items()
        if key in CANDIDATE_FIELDS and key != "evidence"
    })

    # These values are not Qwen observations.
    result["evidence"] = {
        "semantic": "UNKNOWN",
        "whole_instance": "UNKNOWN",
    }

    provenance = deepcopy(result.get("provenance", {}))

    if not isinstance(provenance, dict):
        raise ValueError("Invalid candidate provenance")

    extras = deepcopy({
        key: value
        for key, value in raw.items()
        if key not in CANDIDATE_FIELDS
    })

    if extras:
        if "detector_extra" in provenance:
            raise ValueError("Reserved provenance key collision")

        provenance["detector_extra"] = extras

    if provenance:
        result["provenance"] = provenance

    return result


def make_official_candidate_pool(
    *,
    image_id: str,
    query_id: str,
    query_text: str,
    image_sha256: str,
    baseline: list,
    rescue: list | None = None,
) -> dict:
    """Build strict GT-free manifest from official detector proposals.

    Identity edges and observed Qwen events must be supplied separately.
    """

    if not isinstance(image_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", image_sha256
    ):
        raise ValueError("Real source image SHA256 required")

    if not isinstance(baseline, list):
        raise ValueError("Baseline must be a list")

    if rescue is not None and not isinstance(rescue, list):
        raise ValueError("Rescue must be a list")

    projected_baseline = [
        project_candidate(item) for item in baseline
    ]

    projected_rescue = [
        project_candidate(item) for item in (rescue or [])
    ]

    manifest = {
        "schema": "countlab_candidate_pool_v1",
        "image_id": image_id,
        "query_id": query_id,
        "query_text": query_text,
        "baseline_count": len(projected_baseline),
        "baseline": projected_baseline,
        "rescue": projected_rescue,
        "identity_edges": [],
        "metadata": {
            "backend_protocol": PROTOCOL_ID,
            "image_sha256": image_sha256,
            "candidate_adapter": "t10_candidate_bridge_v0",
        },
    }

    # Fail closed on duplicate IDs, invalid boxes, GT leakage,
    # unsupported source fields and all other T03 constraints.
    validate_candidate_pool(manifest)

    return manifest
