import os
import csv
import json
import hashlib
import math

from pathlib import Path
from collections import Counter

from PIL import Image

from loc_v75_provider import OriginalV75Provider

root = Path(os.environ["ROOT"])
out = Path(os.environ["E7"])
images = Path(os.environ["FSC_IMAGES"]).resolve()

e2a = root / "outputs/E2A_LOC_V7_FSC1301"
e2b = root / "outputs/E2B_LOC_V75_FSC1301"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

def read_csv(p):

    with p.open(newline="") as f:
        return list(csv.DictReader(f))

def flag(x):

    x = str(x).strip().lower()

    assert x in {"true", "false", "1", "0"}

    return x in {"true", "1"}

print("=== VERIFY FROZEN V75 PREDICTIONS ===")

pred = e2b / "predictions_1301.jsonl"

assert sha(pred) == (
    "25b99bb64d76694b73342d6ef1f81f8c8"
    "cdb9d4eeff23df51c0982cf97bc2844"
)

rp = e2a / "pilot_inputs.jsonl"

assert sha(rp) == (
    "b40e4c15d669bb9395b70225fb9862a3f8"
    "afff2f4874a7db265e19e2aecca7f3"
)

roster = {
    r["query_id"]: r
    for r in map(json.loads, rp.read_text().splitlines())
}

predictions = {
    r["query_id"]: r
    for r in map(json.loads, pred.read_text().splitlines())
}

gates = read_csv(
    e2b / "v75rep_qwen_gate.csv"
)

tiles = read_csv(
    e2b / "v75rep_tiles.csv"
)

tile_index = {
    r["group_id"]: r
    for r in tiles
}

assert len(gates) == len(tiles) == len(tile_index) == 30

assert len({
    g["group_id"] for g in gates
}) == 30

eligible = {
    qid for qid, r in predictions.items()
    if r["recovery_eligible"]
}

assert eligible == set(tile_index)

assert eligible == {
    g["group_id"] for g in gates
}

assert eligible == {
    qid for qid, r in roster.items()
    if r["baseline_count"] <= 3
}

provider = OriginalV75Provider(root)

print("\n=== ORIGINAL V75 GATE REPLAY ===")

results = []
stats = Counter()

for old in gates:

    qid = old["group_id"]

    row = roster[qid]
    p = predictions[qid]
    tile = tile_index[qid]

    assert p["gt_used"] is False

    assert old["status"] == tile["status"] == "ok"

    bp = e2b / "tiling_boxes" / (qid + ".json")

    boxes = load(bp)

    assert set(boxes) == {
        "grid4", "grid8", "grid12"
    }

    image_path = (images / row["image_path"]).resolve()

    assert image_path.is_relative_to(images)
    assert sha(image_path) == row["image_sha256"]

    with Image.open(image_path) as im:
        width, height = im.size

    for grid in (4, 8, 12):

        key = f"grid{grid}"

        assert len(boxes[key]) == int(tile[key])

        assert len(boxes[key]) == int(old[key])

        for box in boxes[key]:

            assert box["grid"] == grid

            gx, gy = box["cell"]

            assert 0 <= gx < grid
            assert 0 <= gy < grid

            x0, y0, x1, y1 = box["box"]

            assert 0 <= x0 < x1 <= width
            assert 0 <= y0 < y1 <= height

            assert math.isfinite(float(box["score"]))

            stats["validated_boxes"] += 1

    baseline = row["baseline_count"]

    assert baseline == int(old["baseline_count"])

    assert baseline == p["baseline"]

    # Replay previously recorded raw Qwen responses.
    # These are not newly generated observations.
    result = provider.gate(
        baseline,
        boxes,
        full_presence=lambda: old["full_raw"],
        local_confirmation=lambda chosen: old["panel_raw"]
    )

    assert result["full_gate"] == old["full_gate"]

    assert result["local_yes"] == int(
        old["local_yes"]
    )

    assert result["panel_complete"] == flag(
        old["panel_complete"]
    )

    assert result["rescue_accepted"] == flag(
        old["rescue_accepted"]
    )

    assert result["rescue_accepted"] == (
        p["recovery_accepted"]
    )

    assert result["v75rep_count"] == int(
        old["v75rep_count"]
    )

    assert result["v75rep_count"] == (
        p["loc_v75_standalone"]
    )

    assert math.isclose(
        result["ratio_8_12"],
        float(old["ratio_8_12"]),
        abs_tol=1e-8
    )

    result.update({
        "query_id": qid,
        "query": row["query_text"],
        "image_sha256": row["image_sha256"],
        "box_artifact_sha256": sha(bp),
        "execution_mode": "FIXED_EVIDENCE_REPLAY",
        "raw_candidate_identity_recovered": False,
        "operational_use_authorized": False
    })

    results.append(result)

    stats["exact_matches"] += 1

    stats["recovery_accepted"] += int(
        result["rescue_accepted"]
    )

    stats["replayed_qwen_logical_calls"] += (
        result["qwen_logical_calls"]
    )

    print(
        row["query_text"],
        "|", baseline, "->", result["v75rep_count"],
        "| grids:",
        result["grid4"],
        result["grid8"],
        result["grid12"],
        "| accepted:", result["rescue_accepted"]
    )

assert stats["exact_matches"] == 30
assert stats["recovery_accepted"] == 11

report = {
    "status": "E7_ORIGINAL_V75_GATE_REPLAY_COMPLETE",
    **dict(stats),
    "queries": len(results),
    "notebook_sha256": provider.notebook_sha256,
    "gate_csv_sha256": sha(
        e2b / "v75rep_qwen_gate.csv"
    ),
    "tile_csv_sha256": sha(
        e2b / "v75rep_tiles.csv"
    ),
    "source_predictions_sha256": sha(pred),
    "historical_box_artifacts_available": True,
    "live_tiling_executed": False,
    "live_qwen_gate_executed": False,
    "raw_candidate_identity_recovered": False,
    "gt_used": False,
    "new_gpu_calls": 0
}

for name, data in (
    ("loc_v75_replay_results.json", results),
    ("loc_v75_replay_report.json", report)
):

    path = out / name

    raw = json.dumps(
        data, indent=2,
        sort_keys=True,
        allow_nan=False
    ) + "\n"

    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)

print(json.dumps(report, indent=2))

print("E7.2C.10 ORIGINAL V75 GATE REPLAY PASS")
