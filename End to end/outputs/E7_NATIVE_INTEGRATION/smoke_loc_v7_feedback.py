import os
import json
import inspect
import hashlib
import time

from pathlib import Path

import torch

from loc_v7_provider import OriginalV7Provider

root = Path(os.environ["ROOT"])
out = Path(os.environ["E7"])

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

print("=== VERIFY LIVE V7 ACQUISITION ===")

report = load(
    out / "loc_v7_live_acquisition_report.json"
)

assert report["status"] == (
    "E7_LOC_V7_LIVE_ACQUISITION_COMPLETE"
)

assert report["gt_used"] is False
assert report["queries"] == 2

rp = (
    root / "outputs/E2A_LOC_V7_FSC1301"
    / "pilot_inputs.jsonl"
)

assert sha(rp) == (
    "b40e4c15d669bb9395b70225fb9862a3f8"
    "afff2f4874a7db265e19e2aecca7f3"
)

roster = {
    r["query_id"]: r
    for r in map(json.loads, rp.read_text().splitlines())
}

jobs = []

for item in report["results"]:

    qid = item["query_id"]

    ep = out / "loc_v7_live_acquisition" / (qid + ".json")

    assert sha(ep) == item["artifact_sha256"]

    acquisition = load(ep)

    assert acquisition["gt_used"] is False

    row = roster[qid]

    assert acquisition["image_sha256"] == row["image_sha256"]

    evidence = acquisition["original_evidence"]

    assert evidence["query_id"] == qid
    assert evidence["gt_used"] is False

    jobs.append((row, evidence, sha(ep)))

print("LIVE EVIDENCE HASH PASS")

result_dir = out / "loc_v7_live_feedback"
result_dir.mkdir(exist_ok=True)

report_path = out / "loc_v7_live_feedback_report.json"

if report_path.exists():
    raise FileExistsError(
        "Feedback report already exists; do not rerun."
    )

print("\n=== LOAD ORIGINAL DETECTOR ===")

free, total = torch.cuda.mem_get_info()

print("FREE VRAM:", free / 1024**3)

assert free / 1024**3 >= 12

# Preserve original E2A compatibility bridge.
from transformers import BertModel

if not hasattr(BertModel, "get_head_mask"):

    def get_head_mask_compat(
        self, head_mask, num_hidden_layers,
        is_attention_chunked=False
    ):
        assert head_mask is None
        return [None] * num_hidden_layers

    BertModel.get_head_mask = get_head_mask_compat

original_mask = BertModel.get_extended_attention_mask

parameters = list(
    inspect.signature(original_mask).parameters
)

if len(parameters) >= 4 and parameters[3] == "dtype":

    def extended_mask_compat(
        self, attention_mask, input_shape, device=None
    ):
        return original_mask(
            self, attention_mask, input_shape
        )

    BertModel.get_extended_attention_mask = (
        extended_mask_compat
    )

from countlab.integrations.countgd_official import (
    OfficialCountGD
)

cfg = load(Path(os.environ["CONFIG"]))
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

started = time.monotonic()

detector = OfficialCountGD(cfg)

original = OriginalV7Provider(root)
original.bind_detector(detector)

print("\n=== EXECUTE ORIGINAL NEGATIVE FEEDBACK ===")

summaries = []

for row, evidence, evidence_sha in jobs:

    qid = row["query_id"]
    path = result_dir / (qid + ".json")

    if path.exists():

        result = load(path)

        assert result["input_evidence_sha256"] == evidence_sha
        assert result["query_id"] == qid
        assert result["gt_used"] is False

        print("RESUME EXISTING RESULT:", qid)

    else:

        result = original.execute_feedback(
            row,
            evidence,
            evidence_origin="E7_REAL_QWEN_ACQUISITION"
        )

        result["input_evidence_sha256"] = evidence_sha

        with path.open("x") as f:
            json.dump(
                result, f,
                indent=2,
                ensure_ascii=False,
                allow_nan=False
            )

    assert result["gt_used"] is False
    assert result["scene_zero_certified"] is False
    assert result["candidate_removal_authorized"] is False

    summary = {
        "query_id": qid,
        "query": row["query_text"],
        "baseline": row["baseline_count"],
        "confounder": evidence["confounder"],
        "negative_text": result["negative_text_count"],
        "negative_exemplar": result["negative_exemplar_count"],
        "route": result["routing"]["route"],
        "count_proposal": result["routing"]["count_proposal"],
        "reason": result["routing"]["reason"],
        "detector_forward_calls": result["detector_forward_calls"],
        "artifact_sha256": sha(path)
    }

    summaries.append(summary)

    print(json.dumps(summary, indent=2))

final = {
    "status": "E7_LOC_V7_LIVE_FEEDBACK_COMPLETE",
    "queries": len(summaries),
    "results": summaries,
    "recorded_detector_forward_calls": sum(
        x["detector_forward_calls"]
        for x in summaries
    ),
    "wall_seconds_current_session": (
        time.monotonic() - started
    ),
    "peak_allocated_vram_gib": (
        torch.cuda.max_memory_allocated() / 1024**3
    ),
    "historical_backend_parity": False,
    "live_t11_executed": False,
    "operational_count_correction_authorized": False,
    "gt_used": False
}

with report_path.open("x") as f:
    json.dump(final, f, indent=2)

print(json.dumps(final, indent=2))
print("E7.2C.8 LIVE V7 NEGATIVE FEEDBACK PASS")
