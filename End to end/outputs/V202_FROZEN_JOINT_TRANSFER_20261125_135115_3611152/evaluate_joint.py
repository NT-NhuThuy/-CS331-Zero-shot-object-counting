import os
import csv
import json
import hashlib
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

root = Path(os.environ["ROOT"])
xamxi = Path(os.environ["XAMXI"])
r6 = Path(os.environ["R6"])
work = Path(os.environ["WORK"])

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def load_json(p):
    return json.loads(Path(p).read_text())

print("=== 1. LOAD ORIGINAL FROZEN SOURCE ===")

archive = (
    root / "outputs/"
    "TEAM_ORIGINAL_METHODS_20261125_003351.zip"
)

names = [
    "experiment_joint_v3_p11_reliability.py",
    "p14_08b_09_joint_unified.py"
]

modules = {}
source_hashes = {}

with zipfile.ZipFile(archive) as z:

    for name in names:

        raw = z.read(
            "thu_original/scripts/" + name
        )

        source_hashes[name] = sha(raw)

        # Execute original functions without main().
        namespace = {
            "__name__": name[:-3],
            "__file__": str(
                xamxi / "scripts" / name
            )
        }

        exec(
            compile(raw, name, "exec"),
            namespace
        )

        modules[name] = namespace

        print(name, sha(raw))

p11 = modules[names[0]]
p14 = modules[names[1]]

model_path = (
    xamxi / "outputs/joint_semantic_counting_v1/"
    "joint_v3_p12_locked_transfer_v1/"
    "locked_p11_models.joblib"
)

model_sha = sha(model_path.read_bytes())

assert model_sha == (
    "890e6393d910476e2470d4cd851406e814"
    "4569c670a60c124984fc07319ec40d"
)

lock = load_json(
    model_path.parent / "lock_manifest.json"
)

assert lock["model_sha256"] == model_sha

if "p11" in lock.get("source_sha256", {}):

    assert source_hashes[names[0]] == (
        lock["source_sha256"]["p11"]
    )

models = joblib.load(model_path)

print("ORIGINAL P12 MODEL PASS")

print("\n=== 2. REPLAY ORIGINAL VAL ===")

p14["replay"](
    models,
    p11["candidate"],
    p11["apply_reliability"]
)

print("ORIGINAL VAL REPLAY PASS")

print("\n=== 3. BUILD FEATURES FROM R6 TRACES ===")

report = load_json(
    r6 / "inference_complete.json"
)

raw = (
    r6 / "predictions_1301.jsonl"
).read_bytes()

assert sha(raw) == report["predictions_sha256"]
assert report["status"] == "PASS_FSC1301_INFERENCE"
assert report["gt_loaded"] is False

preds = [
    json.loads(line)
    for line in raw.splitlines()
    if line.strip()
]

assert len(preds) == 1301

graph_ids = []
structural = []
semantic = []

native = []
v4 = []
presence_scores = []
keys = []

for gid, pred in enumerate(preds):

    trace = load_json(pred["trace_file"])
    run = trace["t11_run"]

    assert run["gt_used"] is False

    pool = run["final_candidate_pool"]

    c1 = pool["metadata"]["r4b_live_c1"]

    candidates = pool["baseline"]
    features = c1["per_candidate"]

    assert len(candidates) == pred["baseline"]

    assert set(features) == {
        c["candidate_id"] for c in candidates
    }

    n = len(candidates)

    if n:

        assert c1["v4_status"] == "PASS"

    else:

        assert c1["v4_status"] == (
            "EMPTY_GRAPH_NOT_APPLICABLE"
        )

    values = []

    for candidate in candidates:

        cid = candidate["candidate_id"]
        f = features[cid]

        r = float(f["v4_contribution"])
        s = float(f["a3_score"])

        assert np.isfinite(r)
        assert np.isfinite(s)

        assert r >= 0
        assert 0 <= s <= 1

        graph_ids.append(gid)
        structural.append(r)
        semantic.append(s)

        values.append(r)

    native.append(n)
    v4.append(sum(values))

    presence_scores.append(
        float(c1["a3_query_score"])
    )

    keys.append({
        "image_id": pred["image_id"],
        "neutral_query_id": pred["query_id"]
    })

assert len(native) == 1301
assert len(graph_ids) == sum(native)

print("GRAPHS:", len(native))
print("BOUND NODES:", len(graph_ids))

data = p14["features"](
    graph_ids,
    structural,
    semantic,
    native,
    v4
)

print("STRUCTURAL FEATURES:", data["xs"].shape)
print("JOINT FEATURES:", data["xj"].shape)

print("\n=== 4. RUN ORIGINAL JOINT V3.2 ===")

result = p14["infer"](
    data,
    models,
    p11["candidate"],
    p11["apply_reliability"]
)

threshold = 0.9910586476325989

keep = (
    np.asarray(presence_scores) >= threshold
)

out = pd.DataFrame(keys)

out["CountGD"] = native
out["V4"] = v4

for name, values in result.items():

    out[name] = values

out["V4_A3"] = np.where(
    keep, out["V4"], 0
)

out["Joint_V32_A3"] = np.where(
    keep, out["Joint_V32"], 0
)

out["a3_query_score"] = presence_scores

# Lock predictions before loading GT.
prediction_path = work / "joint_predictions.csv"

out.to_csv(prediction_path, index=False)

prediction_sha = sha(
    prediction_path.read_bytes()
)

print("PREDICTIONS SHA256:", prediction_sha)
print("JOINT INFERENCE COMPLETE")

print("\n=== 5. EVALUATION ONLY ===")

gt = pd.read_csv(
    r6 / "paired_results_1301.csv",
    dtype={
        "image_id": str,
        "neutral_query_id": str
    }
)

out = out.merge(
    gt[[
        "image_id",
        "neutral_query_id",
        "gt",
        "engineering"
    ]],
    on=[
        "image_id",
        "neutral_query_id"
    ],
    validate="one_to_one"
)

assert len(out) == 1301

pos = out["gt"] > 0
neg = out["gt"] == 0

assert pos.sum() == 1190
assert neg.sum() == 111

methods = [
    "CountGD",
    "engineering",
    "V4",
    "P8_joint",
    "P11_struct",
    "P11_joint_structrisk",
    "Joint_V32",
    "V4_A3",
    "Joint_V32_A3"
]

metrics = {}

print(
    f"{'METHOD':<24}"
    f"{'MAE':>10}"
    f"{'RMSE':>10}"
    f"{'P-MAE':>10}"
    f"{'A-MAE':>10}"
    f"{'AZA%':>9}"
    f"{'FZR+%':>9}"
)

for name in methods:

    p = out[name].to_numpy(float)
    y = out["gt"].to_numpy(float)

    err = p-y

    m = {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err**2).mean())),
        "present_MAE": float(
            np.abs(err[pos]).mean()
        ),
        "absent_MAE": float(
            np.abs(err[neg]).mean()
        ),
        "AZA": float((p[neg] == 0).mean()),
        "FZR_positive": float(
            (p[pos] == 0).mean()
        )
    }

    metrics[name] = m

    print(
        f"{name:<24}"
        f"{m['MAE']:>10.4f}"
        f"{m['RMSE']:>10.4f}"
        f"{m['present_MAE']:>10.4f}"
        f"{m['absent_MAE']:>10.4f}"
        f"{100*m['AZA']:>9.2f}"
        f"{100*m['FZR_positive']:>9.2f}"
    )

print("\n=== 6. JOINT CORRECTION ANALYSIS ===")

print(
    "ACCEPTED JOINT CORRECTIONS:",
    int(out["accepted"].sum())
)

print(
    "JOINT DIFFERENT FROM V4:",
    int(
        (~np.isclose(
            out["Joint_V32"], out["V4"]
        )).sum()
    )
)

print(
    "JOINT DIFFERENT FROM BASELINE:",
    int(
        (~np.isclose(
            out["Joint_V32"], out["CountGD"]
        )).sum()
    )
)

summary = {
    "status": "FROZEN_JOINT_TRANSFER_COMPLETE",
    "queries": len(out),
    "original_val_replay": "PASS",
    "source_hashes": source_hashes,
    "model_sha256": model_sha,
    "predictions_sha256": prediction_sha,
    "metrics": metrics,
    "new_gpu_calls": 0,
    "training": False,
    "threshold_tuning": False,
    "count_rounding": False,
    "protocol": "OFFICIAL_PSEUDO3_TRANSFER",
    "dataset_status": "EXPOSED_REFERENCE"
}

(work / "joint_transfer_report.json").write_text(
    json.dumps(summary, indent=2)
)

out.to_csv(
    work / "joint_evaluation_1301.csv",
    index=False
)

print("\nNEW GPU CALLS: 0")
print("TRAINING: NONE")
print("THRESHOLD TUNING: NONE")
print("V202 FROZEN JOINT TRANSFER COMPLETE")
