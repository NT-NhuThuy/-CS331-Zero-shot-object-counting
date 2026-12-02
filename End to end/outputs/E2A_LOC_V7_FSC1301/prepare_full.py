import os
import json
import hashlib
from pathlib import Path

r6 = Path(os.environ["R6"])
pilot = Path(os.environ["PILOT"])
work = Path(os.environ["WORK"])

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def write_locked(path, content):

    if path.exists():
        assert path.read_bytes() == content, (
            "Existing artifact mismatch", str(path)
        )
    else:
        path.write_bytes(content)

report = load(r6 / "inference_complete.json")

assert report["status"] == "PASS_FSC1301_INFERENCE"
assert report["queries"] == 1301
assert report["gt_loaded"] is False

raw = (r6 / "predictions_1301.jsonl").read_bytes()

assert sha(raw) == report["predictions_sha256"]

assert sha(raw) == (
    "cf89caccfa37cc15da7fe48c47f58743"
    "d20712b7b7eda4a236588873389ab948"
)

preds = [
    json.loads(line)
    for line in raw.splitlines()
    if line.strip()
]

assert len(preds) == 1301
assert len({p["query_id"] for p in preds}) == 1301

pilot_report = load(pilot / "inference_report.json")

assert pilot_report["status"] == (
    "V204_V7_TRANSFER_COMPLETE"
)

assert pilot_report["queries"] == 32
assert pilot_report["gt_used"] is False

assert sha(
    (pilot / "predictions.jsonl").read_bytes()
) == pilot_report["predictions_sha256"]

assert load(
    pilot / "pilot_evaluation.json"
)["status"] == "V204_PAIRED_EVALUATION_COMPLETE"

inputs = []
trigger_count = 0

for p in preds:

    data = load(p["trace_file"])
    run = data["t11_run"]
    roster = data["roster_row_without_labels"]

    assert run["query_id"] == p["query_id"]
    assert run["gt_used"] is False
    assert roster["query_id"].startswith("FSCQ_")

    full = next(
        r for r in data["model_detector_runs"]
        if r["view_id"] == "full"
    )

    boxes = run["final_candidate_pool"]["baseline"]

    assert len(boxes) == p["baseline"]

    assert len({
        c["candidate_id"] for c in boxes
    }) == len(boxes)

    inputs.append({
        "image_id": roster["image_id"],
        "query_id": roster["query_id"],
        "query_text": roster["query_text"],
        "image_path": roster["image_path"],
        "image_sha256": full["image_sha256"],
        "baseline_count": p["baseline"],
        "candidates": boxes
    })

    trigger_count += p["baseline"] <= 3

# Neutral ordering. No cohort-dependent routing.
inputs.sort(key=lambda r: r["query_id"])

raw_inputs = "".join(
    json.dumps(r, ensure_ascii=False) + "\n"
    for r in inputs
).encode()

write_locked(
    work / "pilot_inputs.jsonl",
    raw_inputs
)

# Reuse the successful V204 runner.
source_path = pilot / "run_v7.py"
source = source_path.read_text()

original_hash = sha(source_path.read_bytes())

# Only replace fixed pilot-size assertions
# and the report's query count.
replacements = [
    (
        "assert len(rows) == 32",
        "assert len(rows) == 1301"
    ),
    (
        "assert len(results) == 32",
        "assert len(results) == len(rows)"
    ),
    (
        '"queries": 32,',
        '"queries": len(rows),'
    )
]

for old, new in replacements:

    assert source.count(old) == 1, old
    source = source.replace(old, new, 1)

compile(source, "run_full_v7.py", "exec")

write_locked(
    work / "run_full_v7.py",
    source.encode()
)

manifest = {
    "status": "E2A_READY",
    "queries": len(inputs),
    "baseline_protocol": "OFFICIAL_PSEUDO3",
    "baseline_predictions_sha256": sha(raw),
    "inputs_sha256": sha(raw_inputs),
    "pilot_runner_sha256": original_hash,
    "full_runner_sha256": sha(source.encode()),
    "algorithm_changed": False,
    "verification_cap": 80,
    "gt_loaded": False,
    "v75_trigger_eligible": trigger_count,
    "dataset_status": "EXPOSED_REFERENCE"
}

write_locked(
    work / "benchmark_manifest.json",
    json.dumps(manifest, indent=2).encode()
)

print(json.dumps(manifest, indent=2))
print("E2A FULL ROSTER PREPARE PASS")
