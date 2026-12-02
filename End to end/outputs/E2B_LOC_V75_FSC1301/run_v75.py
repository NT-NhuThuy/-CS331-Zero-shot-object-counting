import os
import ast
import gc
import re
import json
import time
import math
import hashlib
import zipfile
import inspect

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])
loc = root / "outputs/E2A_LOC_V7_FSC1301"
images = Path(os.environ["FSC_IMAGES"]).resolve()

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def jsonl(path):
    return [
        json.loads(s)
        for s in Path(path).read_text().splitlines()
        if s.strip()
    ]

print("=== 1. VERIFY ORIGINAL V7.5 SOURCE ===", flush=True)

name = (
    "loc_shared/notebooks/04_validation/"
    "V7_5_Replication_240.ipynb"
)

archive = root / "outputs/TEAM_ORIGINAL_METHODS_20261125_003351.zip"

with zipfile.ZipFile(archive) as z:
    raw = z.read(name)

digest = hashlib.sha256(raw).hexdigest()

assert digest == (
    "acd1bd498df4e13d0d266a865df74a292"
    "5b0560954c36df33da409e656d6bc00"
)

cells = json.loads(raw)["cells"]

def source(i):
    return "".join(cells[i]["source"])

print("ORIGINAL V7.5 SHA256 PASS", digest)

print("\n=== 2. VERIFY ROSTER ===")

report = load(loc / "inference_report.json")

assert report["status"] == "V204_V7_TRANSFER_COMPLETE"
assert report["queries"] == 1301
assert report["gt_used"] is False

assert sha(loc / "predictions.jsonl") == (
    report["predictions_sha256"]
)

assert sha(loc / "pilot_inputs.jsonl") == (
    report["input_sha256"]
)

preds = {
    r["query_id"]: r
    for r in jsonl(loc / "predictions.jsonl")
}

inputs = {
    r["query_id"]: r
    for r in jsonl(loc / "pilot_inputs.jsonl")
}

assert len(preds) == len(inputs) == 1301
assert set(preds) == set(inputs)

triggers = []
base_counts = {}

for qid, row in sorted(inputs.items()):

    assert qid.startswith("FSCQ_")

    baseline = row["baseline_count"]

    assert baseline == preds[qid]["baseline_count"]

    base_counts[qid] = baseline

    if baseline <= 3:

        path = (images / row["image_path"]).resolve()

        assert path.is_relative_to(images)
        assert sha(path) == row["image_sha256"]

        triggers.append({
            "group_id": qid,
            "image_path": str(path),
            "target": row["query_text"]
        })

assert len(triggers) == 30

trigger_ids = {
    r["group_id"] for r in triggers
}

print("TRIGGER QUERIES:", len(triggers))
print("GT LOADED: FALSE")

print("\n=== 3. LOAD FROZEN NOTEBOOK FUNCTIONS ===")

box_dir = work / "tiling_boxes"
box_dir.mkdir(exist_ok=True)

ns = dict(globals())

ns.update(
    ROOT=work,
    OUT=work,
    BOX_DIR=box_dir,
    BASE_CKPT=work / "v75rep_baseline.csv",
    TILE_CKPT=work / "v75rep_tiles.csv",
    GATE_CKPT=work / "v75rep_qwen_gate.csv",
    base_counts=base_counts,
    triggers=pd.DataFrame(triggers)
)

constants = {
    "SEED",
    "COUNTGD_THRESH",
    "TILE_OVERLAP_FRAC",
    "NMS_IOU",
    "N_SAMPLE",
    "MIN_LOCAL_YES",
    "CONTEXT_MULTIPLIER",
    "PANEL_SIZE",
    "TRIGGER_BASELINE_MAX",
    "MIN_TILED",
    "MAX_SCALE_RATIO",
    "FINE_GRIDS",
    "QWEN_MODEL_ID",
    "PROTOCOL"
}

nodes = [
    n for n in ast.parse(source(1)).body
    if isinstance(n, ast.Assign)
    and len(n.targets) == 1
    and isinstance(n.targets[0], ast.Name)
    and n.targets[0].id in constants
]

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        "original_config",
        "exec"
    ),
    ns
)

assert constants.issubset(ns)
assert ns["TRIGGER_BASELINE_MAX"] == 3

protocol_path = work / "v75rep_frozen_protocol.json"

if protocol_path.exists():
    assert load(protocol_path) == ns["PROTOCOL"] or (
        load(protocol_path) == json.loads(
            json.dumps(ns["PROTOCOL"])
        )
    )
else:
    protocol_path.write_text(
        json.dumps(ns["PROTOCOL"], indent=2)
    )

# Load the original checkpoint functions,
# excluding Kaggle restore side effects.
nodes = [
    n for n in ast.parse(source(10)).body
    if isinstance(n, ast.FunctionDef)
]

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        "original_checkpoint",
        "exec"
    ),
    ns
)

# Keep atomic CSV checkpoints.
# Disable redundant ZIP snapshots only.
ns["snapshot"] = lambda: None

def run_cell(i):
    exec(
        compile(source(i), f"original_cell_{i}", "exec"),
        ns
    )

run_cell(9)
run_cell(15)

def done_ids(path):

    if not path.exists():
        return set()

    df = pd.read_csv(path)

    assert df.group_id.is_unique
    assert set(df.group_id) <= trigger_ids

    return set(
        df.loc[df.status.eq("ok"), "group_id"]
    )

tiles_done = done_ids(ns["TILE_CKPT"])

print("TILING ALREADY COMPLETE:", len(tiles_done))

print("\n=== 4. ORIGINAL MULTI-SCALE TILING ===")

if len(tiles_done) < len(triggers):

    from transformers import BertModel

    if not hasattr(BertModel, "get_head_mask"):

        def get_head_mask_compat(
            self, head_mask, num_hidden_layers,
            is_attention_chunked=False
        ):

            assert head_mask is None
            return [None] * num_hidden_layers

        BertModel.get_head_mask = get_head_mask_compat

    original = BertModel.get_extended_attention_mask

    params = list(inspect.signature(original).parameters)

    if len(params) >= 4 and params[3] == "dtype":

        def extended_mask_compat(
            self, attention_mask, input_shape, device=None
        ):

            return original(
                self, attention_mask, input_shape
            )

        BertModel.get_extended_attention_mask = (
            extended_mask_compat
        )

    from countlab.integrations.countgd_official import (
        OfficialCountGD
    )

    cfg_path = Path(os.environ["CONFIG"])

    assert sha(cfg_path) == (
        "7e8156097344ccbd2f1bb4593bb95dce"
        "bbf00817d6ca83f30907c81fdb1096e7"
    )

    cfg = load(cfg_path)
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

    tile_path = work / "current_tile.png"
    tile_counter = [0]

    def count_adapter(
        im, target, exemplar,
        positive, negative, threshold, other
    ):

        assert exemplar["image"] is im
        assert exemplar["points"] == []
        assert positive == negative == []
        assert threshold == ns["COUNTGD_THRESH"]
        assert other is False

        gid = ns["r"].group_id

        tile_counter[0] += 1

        im.save(tile_path, format="PNG")

        cs = provider.infer(
            tile_path,
            target,
            role="rescue",
            view_id=f"tile_{tile_counter[0]:06d}",
            image_id=inputs[gid]["image_id"]
        )

        record = {
            "query_id": gid,
            "tile_size": list(im.size),
            "detections": len(cs),
            "detector_calls":
                provider.runs[-1]["detector_calls"]
        }

        with (work / "tile_cost.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")

        if tile_counter[0] % 16 == 0:

            print(
                "TILE PROGRESS:",
                gid,
                "session tiles:",
                tile_counter[0],
                flush=True
            )

        return (
            [c["box_xyxy"] for c in cs],
            [c["confidence"] for c in cs],
            None
        )

    ns["countgd_namespace"] = {
        "count": count_adapter
    }

    # Execute original notebook's tiling loop.
    run_cell(12)

    ns["countgd_namespace"].clear()

    del count_adapter
    del provider

    gc.collect()
    torch.cuda.empty_cache()

    tile_path.unlink(missing_ok=True)

assert done_ids(ns["TILE_CKPT"]) == trigger_ids

print("ALL 30 TILING QUERIES COMPLETE")

print("\n=== 5. ORIGINAL QWEN RECOVERY GATE ===")

gate_done = done_ids(ns["GATE_CKPT"])

tiles = pd.read_csv(ns["TILE_CKPT"])

pending_gate = tiles[
    ~tiles.group_id.isin(gate_done)
]

needs_qwen = (
    (pending_gate.grid8 >= ns["MIN_TILED"])
    & (pending_gate.grid12 >= ns["MIN_TILED"])
).any()

if needs_qwen:

    from countlab.integrations.qwen_unary import (
        QwenRegionUnary
    )

    from qwen_vl_utils import process_vision_info

    verifier = QwenRegionUnary(
        revision=os.environ["QWEN_REVISION"]
    )

    ns.update(
        torch=torch,
        processor=verifier.processor,
        model=verifier.model,
        process_vision_info=process_vision_info
    )

    run_cell(16)

# Original gate also handles cases where
# two viable tile scales are unavailable.
run_cell(17)

assert done_ids(ns["GATE_CKPT"]) == trigger_ids

print("\n=== 6. FREEZE PREDICTIONS ===")

gates = pd.read_csv(ns["GATE_CKPT"])

assert gates.group_id.is_unique
assert set(gates.group_id) == trigger_ids

by_id = gates.set_index("group_id").to_dict("index")

results = []

for qid, p in sorted(preds.items()):

    baseline = p["baseline_count"]
    v7 = p["v7_count"]
    v75 = baseline
    accepted = False

    if qid in by_id:

        g = by_id[qid]

        assert int(g["baseline_count"]) == baseline

        v75 = int(g["v75rep_count"])
        accepted = bool(g["rescue_accepted"])

        assert v75 >= baseline

        if not accepted:
            assert v75 == baseline

    results.append({
        "query_id": qid,
        "baseline": baseline,
        "loc_v7": v7,

        # Original V7.5 standalone output.
        "loc_v75_standalone": v75,

        # Explicit experimental composition:
        # retain V7 except where recovery is accepted.
        "loc_v7_plus_v75": v75 if accepted else v7,

        "recovery_eligible": qid in trigger_ids,
        "recovery_accepted": accepted,
        "gt_used": False
    })

assert len(results) == 1301

out = work / "predictions_1301.jsonl"

content = "".join(
    json.dumps(r) + "\n" for r in results
)

if out.exists():
    assert out.read_text() == content
else:
    out.write_text(content)

cost_rows = (
    jsonl(work / "tile_cost.jsonl")
    if (work / "tile_cost.jsonl").exists()
    else []
)

summary = {
    "status": "E2B_LOC_V75_INFERENCE_COMPLETE",
    "queries": 1301,
    "recovery_eligible": len(trigger_ids),
    "recovery_accepted": sum(
        r["recovery_accepted"] for r in results
    ),
    "standalone_changed": sum(
        r["loc_v75_standalone"] != r["baseline"]
        for r in results
    ),
    "composition_changed": sum(
        r["loc_v7_plus_v75"] != r["loc_v7"]
        for r in results
    ),
    "logged_tile_calls_including_retries": len(cost_rows),
    "logged_detector_forwards": sum(
        r["detector_calls"] for r in cost_rows
    ),
    "predictions_sha256": sha(out),
    "original_notebook_sha256": digest,
    "historical_backend_parity": False,
    "gt_used": False,
    "threshold_tuning": False
}

(work / "inference_report.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))
print("E2B LOC V75 INFERENCE COMPLETE")
