import os
import sys
import ast
import gc
import json
import time
import hashlib
import inspect
import zipfile
import subprocess

from pathlib import Path

import numpy as np
import torch

from PIL import Image

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])
repo = Path(os.environ["CGD"])
images = Path(os.environ["FSC_IMAGES"]).resolve()

def sha(path):

    with Path(path).open("rb") as f:

        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def save(path, obj):

    tmp = path.with_suffix(".tmp")

    tmp.write_text(
        json.dumps(obj, indent=2)
    )

    tmp.replace(path)

print("=== LOAD ORIGINAL LOC NOTEBOOK ===")

archive = (
    root / "outputs/"
    "TEAM_ORIGINAL_METHODS_20261125_003351.zip"
)

name = (
    "loc_shared/notebooks/02_joint_test/"
    "V7_Auto_Run_Remaining_944.ipynb"
)

with zipfile.ZipFile(archive) as z:

    raw = z.read(name)

assert hashlib.sha256(raw).hexdigest() == (
    "2d66bf59ca1c42bd503aac3fd944f095"
    "af3d3c0bae0508e2fd0c7c92971c49f3"
)

cells = json.loads(raw)["cells"]

ns = {
    "__name__": "loc_v7_original",
    "CONTACT_SHEET_SIZE": 12,
    "PANEL_SIZE": 224,
    "CROP_PADDING_FRAC": 0.30,
    "MAX_POS_BOXES_TO_VERIFY_PER_IMAGE": 80,
    "DISCOVERY_REJECTED_CROPS": 6,
    "MAX_KEEP_CROPS": 6,
    "MAX_REJECT_CROPS": 6,
    "MIN_KEEP_BOXES_FOR_TARGET_CONSENSUS": 5,
    "RETENTION_THRESHOLD": 0.50,
    "KEEP_ON_PARSE_FAILURE": True,
    "COUNTGD_THRESH": 0.23
}

# Reuse original utility, prompt, parser,
# native feedback wrapper and frozen router cells.
for index in (9, 10, 11, 12, 13, 14):

    code = "".join(cells[index]["source"])

    exec(
        compile(
            code,
            f"LOC_ORIGINAL_CELL_{index}",
            "exec"
        ),
        ns
    )

print("ORIGINAL V7 FUNCTIONS LOADED")

inputs_path = work / "pilot_inputs.jsonl"

rows = [
    json.loads(line)
    for line in inputs_path.read_text().splitlines()
    if line.strip()
]

assert len(rows) == 1301

for row in rows:

    assert row["query_id"].startswith("FSCQ_")

    assert set(row) == {
        "image_id",
        "query_id",
        "query_text",
        "image_path",
        "image_sha256",
        "baseline_count",
        "candidates"
    }

    p = (images / row["image_path"]).resolve()

    assert p.is_relative_to(images)
    assert sha(p) == row["image_sha256"]

print("PILOT INPUT HASH PASS")

# Verify native API source before loading any GPU model.
native_path = repo / "test_dataset.py"

native_raw = native_path.read_bytes()

native_git = subprocess.check_output([
    "git", "-C", str(repo),
    "show", "HEAD:test_dataset.py"
])

assert native_raw == native_git

native_source = native_raw.decode("utf-8")

cut = native_source.find("logging.basicConfig")

assert cut >= 0

native_defs = native_source[:cut]

tree = ast.parse(native_defs)

functions = {
    n.name
    for n in tree.body
    if isinstance(n, ast.FunctionDef)
}

assert "_predict" in functions
assert "get_box_coords_from_boxes" in functions

print(
    "NATIVE SOURCE SHA256:",
    sha(native_path)
)

print("NATIVE API SOURCE PREFLIGHT PASS")

evidence_dir = work / "evidence"
result_dir = work / "results"

evidence_dir.mkdir(exist_ok=True)
result_dir.mkdir(exist_ok=True)

pending = [
    r for r in rows
    if not (
        evidence_dir / (r["query_id"] + ".json")
    ).exists()
]

print("QWEN PENDING:", len(pending))

if pending:

    from countlab.integrations.qwen_unary import (
        QwenRegionUnary
    )

    from qwen_vl_utils import process_vision_info

    verifier = QwenRegionUnary(
        revision=os.environ["QWEN_REVISION"]
    )

    ns.update(
        qwen_processor=verifier.processor,
        qwen_model=verifier.model,
        process_vision_info=process_vision_info
    )

    for index, row in enumerate(pending, 1):

        t0 = time.monotonic()

        qid = row["query_id"]
        target = row["query_text"]
        baseline = row["baseline_count"]

        with Image.open(
            images / row["image_path"]
        ) as im:

            image = im.convert("RGB")

        candidates = sorted(
            row["candidates"],
            key=lambda c: (
                -float(c["confidence"]),
                c["candidate_id"]
            )
        )

        boxes = [
            {
                "candidate_id": c["candidate_id"],
                "box_json": json.dumps(c["box_xyxy"]),
                "score": float(c["confidence"])
            }
            for c in candidates[:80]
        ]

        verified = []
        raw_sheets = []
        qcalls = 0

        for start in range(0, len(boxes), 12):

            chunk = boxes[start:start+12]

            raw, _ = ns["qwen_verify_sheet"](
                image, target, chunk
            )

            qcalls += 1

            parsed = ns["parse_sheet_output"](
                raw, len(chunk)
            )

            raw_sheets.append(raw)

            for local_id, box in enumerate(chunk):

                fallback = local_id not in parsed

                verdict = parsed.get(
                    local_id, "YES"
                )

                assert verdict in ("YES", "NO")

                verified.append({
                    **box,
                    "verdict": verdict,
                    "parse_fallback": fallback
                })

        rejected = [
            b for b in verified
            if b["verdict"] == "NO"
        ]

        kept = [
            b for b in verified
            if b["verdict"] == "YES"
        ]

        filtered = baseline - len(rejected)

        decision = "NONE"
        confounder = ""
        rep_box = None
        discovery_raw = ""

        if rejected:

            discovery = rejected[:6]

            discovery_raw, obj, _ = (
                ns["qwen_discover_confounder"](
                    image,
                    target,
                    discovery
                )
            )

            qcalls += 1

            assert isinstance(obj, dict), (
                "Invalid discovery JSON",
                qid,
                discovery_raw
            )

            proposed = str(
                obj.get("confounder", "")
            ).strip()

            try:

                rep_id = int(
                    obj.get("representative_id", -1)
                )

            except (ValueError, TypeError):

                rep_id = -1

            if (
                str(obj.get("decision", "")).upper()
                == "USE"
                and proposed
                and not ns["labels_too_close"](
                    proposed, target
                )
                and 0 <= rep_id < len(discovery)
            ):

                decision = "USE"
                confounder = proposed

                rep_box = json.loads(
                    discovery[rep_id]["box_json"]
                )

        target_evidence = "WEAK"
        confounder_evidence = "LOW"
        router_raw = ""

        if baseline > 0:

            keep_sheet = ns["make_sheet"](
                image,
                kept[:6],
                "V4 KEEP candidates",
                6
            )

            reject_sheet = ns["make_sheet"](
                image,
                rejected[:6],
                "V4 REJECT candidates",
                6
            )

            router_raw = ns["qwen_route_evidence"](
                image,
                target,
                keep_sheet,
                reject_sheet
            )

            qcalls += 1

            obj = ns["extract_json_object"](
                router_raw
            )

            assert isinstance(obj, dict), (
                "Invalid router JSON",
                qid,
                router_raw
            )

            target_evidence = str(
                obj.get("target_evidence", "WEAK")
            ).upper()

            confounder_evidence = str(
                obj.get("confounder_evidence", "LOW")
            ).upper()

            assert target_evidence in (
                "STRONG", "WEAK", "NONE"
            )

            assert confounder_evidence in (
                "HIGH", "MEDIUM", "LOW", "NONE"
            )

        retention = (
            filtered / baseline
            if baseline else 1.0
        )

        consensus = (
            min(len(kept), 6) >= 5
            and retention >= 0.5
        )

        result = {
            "query_id": qid,
            "baseline_count": baseline,
            "v4_filtered_count": filtered,
            "verified_boxes": len(verified),
            "verified": verified,
            "parse_fallbacks": sum(
                b["parse_fallback"]
                for b in verified
            ),
            "retention_ratio": retention,
            "target_consensus": consensus,
            "decision": decision,
            "confounder": confounder,
            "representative_box": rep_box,
            "target_evidence": target_evidence,
            "confounder_evidence":
                confounder_evidence,
            "qwen_calls": qcalls,
            "raw_sheets": raw_sheets,
            "discovery_raw": discovery_raw,
            "router_raw": router_raw,
            "seconds": time.monotonic() - t0,
            "gt_used": False
        }

        save(
            evidence_dir / (qid + ".json"),
            result
        )

        print(
            f"[QWEN {index}/{len(pending)}]",
            qid,
            target,
            "baseline=", baseline,
            "verified_count=", filtered,
            "evidence=", target_evidence,
            "confounder=", confounder,
            flush=True
        )

    ns.pop("qwen_model")
    ns.pop("qwen_processor")

    del verifier

    gc.collect()
    torch.cuda.empty_cache()

print("QWEN EVIDENCE COMPLETE")

pending = [
    row for row in rows
    if not (
        result_dir / (
            row["query_id"] + ".json"
        )
    ).exists()
]

need_detector = any(
    json.loads(
        (
            evidence_dir /
            (row["query_id"] + ".json")
        ).read_text()
    )["decision"] == "USE"
    for row in pending
)

provider = None
detector_counter = [0]

if need_detector:

    # Same Transformers compatibility bridge
    # as the previous R35 GPU probe.
    from transformers import BertModel

    if not hasattr(BertModel, "get_head_mask"):

        def get_head_mask_compat(
            self,
            head_mask,
            num_hidden_layers,
            is_attention_chunked=False
        ):

            assert head_mask is None

            return [None] * num_hidden_layers

        BertModel.get_head_mask = (
            get_head_mask_compat
        )

    original = BertModel.get_extended_attention_mask

    parameters = list(
        inspect.signature(original).parameters
    )

    if (
        len(parameters) >= 4
        and parameters[3] == "dtype"
    ):

        def extended_mask_compat(
            self,
            attention_mask,
            input_shape,
            device=None
        ):

            return original(
                self,
                attention_mask,
                input_shape
            )

        BertModel.get_extended_attention_mask = (
            extended_mask_compat
        )

    from countlab.integrations.countgd_official import (
        OfficialCountGD
    )

    cfg = json.loads(
        Path(os.environ["CONFIG"]).read_text()
    )

    cfg = cfg.get("official_countgd", cfg)

    flags = cfg["protocol"]["runtime_flags"]

    torch.backends.cuda.matmul.allow_tf32 = (
        flags["matmul_allow_tf32"]
    )

    torch.backends.cudnn.allow_tf32 = (
        flags["cudnn_allow_tf32"]
    )

    torch.backends.cudnn.benchmark = (
        flags["cudnn_benchmark"]
    )

    torch.use_deterministic_algorithms(
        flags["deterministic_algorithms"]
    )

    provider = OfficialCountGD(cfg)

    backend = provider.engine.backend

    # Use original native _predict definitions,
    # but bind the pinned and validated model.
    native = {
        "__name__": "loc_native_feedback",
        "__file__": str(native_path)
    }

    previous_cwd = os.getcwd()

    try:

        os.chdir(repo)

        exec(
            compile(
                native_defs,
                str(native_path),
                "exec"
            ),
            native
        )

    finally:

        os.chdir(previous_cwd)

    native.update(
        model=backend.model,
        transform=backend.transform,
        device=backend.device,
        CONF_THRESH=0.23
    )

    inspect.signature(
        native["_predict"]
    ).bind(None, "", {}, [], [])

    ns["ns"] = native

    def count_forward(module, args):

        detector_counter[0] += 1

    handle = backend.model.register_forward_pre_hook(
        count_forward
    )

    print("NATIVE NEGATIVE API ACTIVE")

for index, row in enumerate(pending, 1):

    qid = row["query_id"]

    evidence = json.loads(
        (
            evidence_dir / (qid + ".json")
        ).read_text()
    )

    assert evidence["gt_used"] is False

    baseline = row["baseline_count"]

    negative_text = baseline
    negative_exemplar = baseline

    feedback = {}

    start_calls = detector_counter[0]

    if evidence["decision"] == "USE":

        assert provider is not None

        with torch.inference_mode():

            with provider.engine.seeded():

                text_result = ns["countgd_feedback"](
                    images / row["image_path"],
                    row["query_text"],
                    evidence["confounder"],
                    None,
                    False
                )

            with provider.engine.seeded():

                exemplar_result = ns["countgd_feedback"](
                    images / row["image_path"],
                    row["query_text"],
                    evidence["confounder"],
                    evidence["representative_box"],
                    True
                )

        negative_text = text_result["count"]
        negative_exemplar = exemplar_result["count"]

        feedback = {
            "negative_text": text_result,
            "negative_exemplar": exemplar_result
        }

        assert detector_counter[0] > start_calls

    router_input = {
        **evidence,
        "neg_text_count": negative_text,
        "neg_text_exemplar_count":
            negative_exemplar
    }

    route, count, reason = ns["route_v7"](
        router_input
    )

    assert int(count) >= 0

    result = {
        "query_id": qid,
        "baseline_count": baseline,
        "v4_count":
            evidence["v4_filtered_count"],
        "neg_text_count": negative_text,
        "neg_text_exemplar_count":
            negative_exemplar,
        "v7_count": int(count),
        "v7_route": route,
        "v7_reason": reason,
        "confounder": evidence["confounder"],
        "target_evidence":
            evidence["target_evidence"],
        "feedback": feedback,
        "qwen_calls": evidence["qwen_calls"],
        "detector_forward_calls":
            detector_counter[0] - start_calls,
        "parse_fallbacks":
            evidence["parse_fallbacks"],
        "gt_used": False
    }

    save(
        result_dir / (qid + ".json"),
        result
    )

    print(
        f"[V7 {index}/{len(pending)}]",
        qid,
        baseline,
        "->",
        count,
        route,
        flush=True
    )

if provider is not None:

    handle.remove()

results = [
    json.loads(
        (
            result_dir /
            (row["query_id"] + ".json")
        ).read_text()
    )
    for row in rows
]

assert len(results) == len(rows)

assert all(
    r["gt_used"] is False for r in results
)

path = work / "predictions.jsonl"

path.write_text("".join(
    json.dumps(r) + "\n"
    for r in results
))

report = {
    "status": "V204_V7_TRANSFER_COMPLETE",
    "queries": len(rows),
    "predictions_sha256": sha(path),
    "input_sha256": sha(inputs_path),
    "original_notebook_sha256":
        hashlib.sha256(raw if isinstance(raw, bytes)
                       else native_raw).hexdigest(),
    "native_source_sha256": sha(native_path),
    "qwen_calls": sum(
        r["qwen_calls"] for r in results
    ),
    "new_detector_forward_calls": sum(
        r["detector_forward_calls"]
        for r in results
    ),
    "parse_fallbacks": sum(
        r["parse_fallbacks"] for r in results
    ),
    "gt_used": False,
    "historical_backend_parity": False,
    "baseline_protocol": "OFFICIAL_PSEUDO3",
    "verification_cap": 80
}

# Notebook digest was independently checked
# at the beginning of this run.
report["original_notebook_sha256"] = (
    "2d66bf59ca1c42bd503aac3fd944f095"
    "af3d3c0bae0508e2fd0c7c92971c49f3"
)

save(
    work / "inference_report.json",
    report
)

print(json.dumps(report, indent=2))
print("V204 LOC V7 TRANSFER INFERENCE COMPLETE")
