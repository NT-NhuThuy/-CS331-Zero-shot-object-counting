"""CPU-only contract checks for a future CycleGRPO capability probe.

This file never loads a model. Free-form model text is retained, never silently
converted into semantic facts or a negative detection.
"""
from __future__ import annotations

import json
import re
import base64
import math
from pathlib import Path
from typing import Any

MT_SPAN = re.compile(r"<\|mt_start\|><\|mt_(\d{4})\|><\|mt_(\d{4})\|><\|mt_end\|>")
MT_ANY = re.compile(r"<\|mt_[^>]*\|>")
TYPES = {"whole_object", "part", "multiple_objects", "background", "unclear"}
AMBIGUITY = {"clear", "uncertain", "unresolved"}


def pixel_bounds_from_xyxy(box_xyxy: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Half-open rectangle-mask policy shared by visual audit and VQ adapter."""
    if len(box_xyxy) != 4 or not all(type(x) in (int, float) and math.isfinite(x) for x in box_xyxy):
        raise ValueError("finite xyxy box required")
    x0, y0, x1, y1 = box_xyxy
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("source-image box out of range")
    return math.floor(x0), math.floor(y0), min(width, math.ceil(x1)), min(height, math.ceil(y1))


def _fail(message: str) -> None:
    raise ValueError(message)


def native_region_token(code0: int, code1: int) -> str:
    """Serialize two *native-encoder* codes; never derive them from a box.

    Native codebook depth is two, size 256; book 1 is offset by 256.
    Source: evaluation/gar/qwen3vl_gar_vqa_infer.py:138-148.
    """
    if type(code0) is not int or type(code1) is not int or not (0 <= code0 < 256 and 0 <= code1 < 256):
        _fail("native encoder must return exactly two integer codes in [0,255]")
    return f"<|mt_start|><|mt_{code0:04d}|><|mt_{code1 + 256:04d}|><|mt_end|>"


def parse_native_mask_tokens(raw: str) -> dict[str, Any]:
    """Strictly parse emitted mask spans; missing/invalid means UNKNOWN, not absent.

    This intentionally rejects the upstream evaluator's repair/zero-mask fallbacks.
    Decoded codes still need VQ_SAM2.forward_with_codes and localization checks.
    """
    if not isinstance(raw, str):
        return {"status": "invalid", "reason": "response_not_text", "codes": [], "raw_response": raw}
    spans = MT_SPAN.findall(raw)
    if not spans:
        return {"status": "unknown", "reason": "no_complete_mask_span", "codes": [], "raw_response": raw}
    if len(MT_ANY.findall(raw)) != 4 * len(spans):
        return {"status": "invalid", "reason": "extra_or_partial_mask_tokens", "codes": [], "raw_response": raw}
    codes = []
    for a, b in spans:
        first, second = int(a), int(b)
        if not (0 <= first < 256 and 256 <= second < 512):
            return {"status": "invalid", "reason": "codebook_range", "codes": [], "raw_response": raw}
        codes.append([first, second - 256])
    return {"status": "mask_tokens_valid", "reason": None, "codes": codes, "raw_response": raw,
            "localization_status": "pending_native_decode"}


def _object(raw: str, stage: str) -> dict[str, Any]:
    if not isinstance(raw, str) or not raw.strip():
        return {"parse_status": "unknown", "reason": "empty_response", "raw_response": raw}
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return {"parse_status": "unknown", "reason": "not_structured_json", "raw_response": raw}
    if not isinstance(obj, dict) or obj.get("stage") != stage or obj.get("schema_version") != 1:
        return {"parse_status": "invalid", "reason": "wrong_stage_or_schema", "raw_response": raw}
    return obj


def _bbox(box: Any, width: int, height: int) -> bool:
    return (isinstance(box, list) and len(box) == 4 and
            all(type(x) in (int, float) for x in box) and
            0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height)


def clean_jpeg_data_url(image_path: str) -> str:
    """Build the clean-image content used by the official GAR/DLC examples."""
    data = Path(image_path).read_bytes()
    if not data.startswith(b"\xff\xd8"):
        _fail("native data URL helper expects an existing clean JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def parse_region_observation(raw: str, allowed_proposal_ids: set[str]) -> dict[str, Any]:
    """Validate a *requested* typed answer, not a native model capability claim."""
    obj = _object(raw, "region_observation")
    if "parse_status" in obj:
        return obj
    if obj.get("proposal_id") not in allowed_proposal_ids:
        return {"parse_status": "invalid", "reason": "unknown_proposal_id", "raw_response": raw}
    if obj.get("region_type") not in TYPES or obj.get("ambiguity") not in AMBIGUITY:
        return {"parse_status": "invalid", "reason": "bad_type_or_ambiguity", "raw_response": raw}
    if not isinstance(obj.get("referent_text"), str):
        return {"parse_status": "invalid", "reason": "missing_referent_text", "raw_response": raw}
    if obj["region_type"] in {"part", "multiple_objects"} and obj["ambiguity"] == "clear":
        # A unary caption can describe a part but cannot establish an owner ID.
        obj["ownership_status"] = "unverified_by_unary_observation"
    else:
        obj["ownership_status"] = "not_claimed"
    obj["parse_status"] = "schema_valid_only"
    obj["raw_response"] = raw
    return obj


def parse_joint_assignment(raw: str, allowed_proposal_ids: set[str], image_size: tuple[int, int]) -> dict[str, Any]:
    """Validate referent bindings and parent graph; validity is not correctness."""
    obj = _object(raw, "joint_assignment")
    if "parse_status" in obj:
        return obj
    nodes, bindings = obj.get("referents"), obj.get("bindings")
    if not isinstance(nodes, list) or not isinstance(bindings, list):
        return {"parse_status": "invalid", "reason": "missing_referents_or_bindings", "raw_response": raw}
    ids = [n.get("referent_id") for n in nodes if isinstance(n, dict)]
    if len(ids) != len(nodes) or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
        return {"parse_status": "invalid", "reason": "bad_or_duplicate_referent_id", "raw_response": raw}
    by_id = {n["referent_id"]: n for n in nodes}
    width, height = image_size
    for n in nodes:
        if n.get("region_type") not in TYPES or n.get("ambiguity") not in AMBIGUITY:
            return {"parse_status": "invalid", "reason": "bad_node_type", "raw_response": raw}
        if not isinstance(n.get("referent_text"), str):
            return {"parse_status": "invalid", "reason": "missing_referent_text", "raw_response": raw}
        parent = n.get("parent_id")
        if parent is not None and (parent not in by_id or parent == n["referent_id"]):
            return {"parse_status": "invalid", "reason": "missing_or_self_parent", "raw_response": raw}
        if parent is not None and n["region_type"] != "part":
            return {"parse_status": "invalid", "reason": "parent_only_allowed_for_part", "raw_response": raw}
        loc = n.get("localization")
        if n["ambiguity"] == "clear":
            if not isinstance(loc, dict) or not _bbox(loc.get("bbox_xyxy"), width, height):
                return {"parse_status": "invalid", "reason": "clear_node_missing_localization", "raw_response": raw}
        if n["region_type"] == "multiple_objects" and n["ambiguity"] == "clear":
            return {"parse_status": "invalid", "reason": "multi_object_requires_individual_referents", "raw_response": raw}
        if parent is not None and not _bbox((by_id[parent].get("localization") or {}).get("bbox_xyxy"), width, height):
            return {"parse_status": "invalid", "reason": "parent_missing_localization", "raw_response": raw}
    for node_id in ids:
        seen = set()
        cur = node_id
        while cur is not None:
            if cur in seen:
                return {"parse_status": "invalid", "reason": "parent_cycle", "raw_response": raw}
            seen.add(cur)
            cur = by_id[cur].get("parent_id")
    bound = set()
    for b in bindings:
        if not isinstance(b, dict) or b.get("proposal_id") not in allowed_proposal_ids or b.get("proposal_id") in bound:
            return {"parse_status": "invalid", "reason": "invalid_or_duplicate_proposal_binding", "raw_response": raw}
        bound.add(b["proposal_id"])
        if "referent_id" not in b:
            return {"parse_status": "invalid", "reason": "missing_referent_binding", "raw_response": raw}
        if b.get("referent_id") is not None and b["referent_id"] not in by_id:
            return {"parse_status": "invalid", "reason": "binding_to_missing_referent", "raw_response": raw}
    if bound != allowed_proposal_ids:
        return {"parse_status": "invalid", "reason": "incomplete_group_binding", "raw_response": raw}
    obj["parse_status"] = "schema_valid_only"
    obj["raw_response"] = raw
    obj["semantic_correctness"] = "unverified"
    return obj


def native_caption_message(mask_tokens: str, image_ref: str) -> list[dict[str, Any]]:
    if parse_native_mask_tokens(mask_tokens)["status"] != "mask_tokens_valid":
        _fail("native region token span required")
    # Same task form as official evaluation/dlc_bench/inference.py:349-375.
    return [{"role": "user", "content": [
        {"type": "image", "image": image_ref},
        {"type": "text", "text": f"Given a detailed description of this region {mask_tokens}."},
    ]}]


def native_relation_message(mask_tokens_a: str, mask_tokens_b: str, image_ref: str) -> list[dict[str, Any]]:
    for token in (mask_tokens_a, mask_tokens_b):
        if parse_native_mask_tokens(token)["status"] != "mask_tokens_valid":
            _fail("native region token span required")
    # Official GAR detail task is pairwise, NOT a joint ownership guarantee.
    prompt = (f"1. Describe {mask_tokens_a} in detail 2. Describe the relationship "
              f"between {mask_tokens_a} and {mask_tokens_b}.")
    return [{"role": "user", "content": [{"type": "image", "image": image_ref},
                                         {"type": "text", "text": prompt}]}]


def native_grounding_message(description: str, clean_image_ref: str) -> list[dict[str, Any]]:
    """Native text-to-mask request. Caller must pass image without overlays/IDs."""
    if not isinstance(description, str) or not description.strip():
        _fail("nonempty referent description required")
    if MT_ANY.search(description):
        _fail("grounding description must not contain source mask tokens")
    return [{"role": "user", "content": [
        {"type": "image", "image": clean_image_ref},
        {"type": "text", "text": f"Please carefully check the image and detect the object this sentence describes: {description}"},
    ]}]


def unary_query_yesno_message(mask_tokens: str, query_text: str, image_ref: str) -> list[dict[str, Any]]:
    """Same-checkpoint binary control; no ownership information requested."""
    if parse_native_mask_tokens(mask_tokens)["status"] != "mask_tokens_valid" or not query_text.strip():
        _fail("valid region and query required")
    question = (f"Does region {mask_tokens} depict an instance of '{query_text}'? "
                "Answer only yes, no, or uncertain.")
    return [{"role": "user", "content": [{"type": "image", "image": image_ref},
                                         {"type": "text", "text": question}]}]


def pairwise_owner_yesno_message(mask_tokens_a: str, mask_tokens_b: str, image_ref: str) -> list[dict[str, Any]]:
    """Binary relation control; task order is first region part of second."""
    for token in (mask_tokens_a, mask_tokens_b):
        if parse_native_mask_tokens(token)["status"] != "mask_tokens_valid":
            _fail("valid native region tokens required")
    question = (f"Is the visible object or part in region {mask_tokens_a} physically part of "
                f"the specific object in region {mask_tokens_b}? Answer only yes, no, or uncertain.")
    return [{"role": "user", "content": [{"type": "image", "image": image_ref},
                                         {"type": "text", "text": question}]}]


def experimental_joint_message(local_regions: list[tuple[str, str]], image_ref: str) -> list[dict[str, Any]]:
    """One simultaneous assignment request; experimental, NOT a native API."""
    if len(local_regions) != 3 or len({r for r, _ in local_regions}) != 3:
        _fail("joint smoke is locked to three distinct local regions")
    for _, token in local_regions:
        if parse_native_mask_tokens(token)["status"] != "mask_tokens_valid":
            _fail("valid native region tokens required")
    definitions = " ".join(f"{name}={token}" for name, token in local_regions)
    prompt = ("Inspect all three regions together on this image: " + definitions +
              " Identify any whole object, part, or multiple objects. Assign local referent IDs; "
              "for a part, give a parent_id only if its specific owner is visible and localized. "
              "Bind each of r0,r1,r2 to a referent_id or null if unresolved. "
              'Return one valid JSON object with "schema_version":1 and "stage":"joint_assignment", '
              "referents [{referent_id,region_type,referent_text,parent_id,ambiguity," 
              'localization:{bbox_xyxy:[x0,y0,x1,y1],source:"unverified"}}], '
              "bindings [{proposal_id,referent_id}]. Use proposal_id r0,r1,r2; "
              "region_type is whole_object, part, multiple_objects, background, or unclear; "
              "ambiguity is clear, uncertain, or unresolved. Coordinates are pixels of the original image. "
              "Use ambiguity='unresolved' and null binding where evidence is insufficient.")
    return [{"role": "user", "content": [{"type": "image", "image": image_ref},
                                         {"type": "text", "text": prompt}]}]
