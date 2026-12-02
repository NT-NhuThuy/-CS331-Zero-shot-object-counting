import os
import json
import hashlib
import zipfile

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

xamxi = Path(os.environ["XAMXI"])
root = Path(os.environ["ROOT"])
r6 = Path(os.environ["R6"])
v202 = Path(os.environ["V202"])
work = Path(os.environ["WORK"])

base = xamxi / "outputs/fsc147_presence_v4"
frozen = base / "frozen_fusion_v2"
test = base / "official_test_v2"

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def load(path):
    return json.loads(Path(path).read_text())

def norm(text):
    return " ".join(
        str(text).strip().lower().split()
    )

print("=== 1. VERIFY ORIGINAL PRESENCE ARTIFACTS ===")

model_path = frozen / "presence_fusion_v2.joblib"
param_path = frozen / "presence_fusion_v2_parameters.npz"
manifest_path = frozen / "manifest.json"

expected = {
    model_path:
        "3e73e5fff4fbf1cac6806bb99cca94fcbc"
        "52fc287e36702794c2724e8041a22a",

    param_path:
        "6e57929b92b4e4b9e618237057cb7f34a"
        "5e18f1b4585f946edc4e43d64c8a906",

    manifest_path:
        "9764293cea331498933df7576615fbcd29"
        "bbfae182ce6cfe0c0abb294bba400b"
}

for path, digest in expected.items():

    assert path.is_file(), path
    assert sha(path) == digest, path

    print("HASH PASS:", path.name)

manifest = load(manifest_path)

assert manifest["status"] == "FROZEN_BEFORE_TEST"

features = [
    "clip_cosine",
    "native_count",
    "stage1_fraction",
    "pos_max",
    "pos_mean",
    "pos_q95",
    "pos_q99",
    "pos_top5_mean",
    "content_max",
    "content_top5_mean",
    "margin_max",
    "margin_mean",
    "margin_top5_mean"
]

with np.load(
    param_path,
    allow_pickle=False
) as params:

    assert params["feature_names"].tolist() == features

    fusion_thr = float(
        params["threshold"][0]
    )

assert np.isclose(
    fusion_thr,
    manifest["operating_point"]["threshold"],
    atol=1e-12,
    rtol=0
)

clip_dev_path = (
    base / "clip_baseline_v1/summary.json"
)

clip_thr = float(
    load(clip_dev_path)["threshold"]
)

print("CLIP THRESHOLD:", clip_thr)
print("FUSION THRESHOLD:", fusion_thr)

model = joblib.load(model_path)

print("\n=== 2. REPLAY HISTORICAL PRESENCE FEATURES ===")

clip_path = test / "test_clip_scores.csv"
cgd_path = test / "test_countgd_features.csv"
official_path = test / "official_test_predictions.csv"

clip = pd.read_csv(clip_path)
cgd = pd.read_csv(cgd_path)
official = pd.read_csv(official_path)

assert len(clip) == len(cgd) == len(official) == 1301

assert clip.pair_id.is_unique
assert cgd.pair_id.is_unique
assert official.pair_id.is_unique

hist = cgd.merge(
    clip[["pair_id", "clip_cosine"]],
    on="pair_id",
    validate="one_to_one"
)

assert len(hist) == 1301

X = hist[features].to_numpy(np.float64)

assert np.isfinite(X).all()

hist["fusion_score"] = model.predict_proba(X)[:, 1]

hist["fusion_keep"] = (
    hist["fusion_score"] >= fusion_thr
)

hist["clip_keep"] = (
    hist["clip_cosine"] >= clip_thr
)

replay = hist.merge(
    official[[
        "pair_id",
        "presence_score_fusion_v2",
        "presence_prediction_fusion_v2",
        "presence_prediction_clip"
    ]],
    on="pair_id",
    validate="one_to_one"
)

assert len(replay) == 1301

fusion_diff = np.max(np.abs(
    replay["fusion_score"]
    - replay["presence_score_fusion_v2"]
))

assert fusion_diff < 1e-6

assert np.array_equal(
    replay["fusion_keep"].astype(int),
    replay["presence_prediction_fusion_v2"]
)

assert np.array_equal(
    replay["clip_keep"].astype(int),
    replay["presence_prediction_clip"]
)

print("FUSION SCORE MAX DIFF:", fusion_diff)
print("HISTORICAL FROZEN REPLAY PASS")

print("\n=== 3. READ LIVE CLIP FROM R6 ===")

report = load(
    r6 / "inference_complete.json"
)

pred_path = r6 / "predictions_1301.jsonl"

assert report["status"] == "PASS_FSC1301_INFERENCE"
assert sha(pred_path) == report["predictions_sha256"]

preds = [
    json.loads(line)
    for line in pred_path.read_text().splitlines()
    if line.strip()
]

assert len(preds) == 1301

live = []

for p in preds:

    data = load(p["trace_file"])
    run = data["t11_run"]

    assert run["query_id"] == p["query_id"]
    assert run["gt_used"] is False

    c1 = run["final_candidate_pool"]["metadata"][
        "r4b_live_c1"
    ]

    cosine = float(c1["clip_cosine"])

    assert np.isfinite(cosine)
    assert -1 <= cosine <= 1

    live.append({
        "image_id": str(p["image_id"]),
        "neutral_query_id": p["query_id"],
        "baseline": p["baseline"],
        "engineering": p["engineering"],
        "query": p["query_text"],
        "live_clip": cosine
    })

live = pd.DataFrame(live)

print("LIVE CLIP SCORES:", len(live))

print("\n=== 4. JOIN ORIGINAL JOINT AND PRESENCE ===")

joint_report = load(
    v202 / "joint_transfer_report.json"
)

joint_path = v202 / "joint_predictions.csv"

assert joint_report["status"] == (
    "FROZEN_JOINT_TRANSFER_COMPLETE"
)

assert sha(joint_path) == (
    joint_report["predictions_sha256"]
)

joint = pd.read_csv(
    joint_path,
    dtype={"image_id": str}
)

df = live.merge(
    joint[[
        "image_id",
        "neutral_query_id",
        "Joint_V32"
    ]],
    on=["image_id", "neutral_query_id"],
    validate="one_to_one"
)

protocol = (
    root / "outputs/"
    "R5_NEUTRAL_PROTOCOL_20261125_020704_3369191"
)

crosswalk = pd.read_json(
    protocol / "evaluation_only/query_crosswalk.jsonl",
    lines=True,
    dtype={"image_id": str}
)

df = df.merge(
    crosswalk,
    on=["image_id", "neutral_query_id"],
    validate="one_to_one"
)

hist = hist[[
    "pair_id",
    "file_name",
    "query",
    "clip_cosine",
    "fusion_score",
    "fusion_keep",
    "clip_keep"
]].rename(columns={
    "query": "historical_query",
    "clip_cosine": "historical_clip",
    "clip_keep": "historical_clip_keep"
})

assert set(df.original_query_id) == set(hist.pair_id), (
    "Historical pair-ID mismatch. Stop for crosswalk audit."
)

df = df.merge(
    hist,
    left_on="original_query_id",
    right_on="pair_id",
    validate="one_to_one"
)

assert len(df) == 1301

assert all(
    str(Path(str(f)).stem) == str(i)
    for f, i in zip(
        df.file_name,
        df.image_id
    )
)

assert all(
    norm(a) == norm(b)
    for a, b in zip(
        df["query"],
        df["historical_query"]
    )
)

df["live_clip_keep"] = (
    df["live_clip"] >= clip_thr
)

diff = np.abs(
    df["live_clip"] - df["historical_clip"]
)

print("CLIP MAX DIFF:", float(diff.max()))
print("CLIP MEAN DIFF:", float(diff.mean()))

print(
    "CLIP GATE MISMATCH:",
    int((
        df["live_clip_keep"]
        != df["historical_clip_keep"]
    ).sum())
)

print("\n=== 5. BUILD FIXED COMBINATIONS ===")

df["baseline_clip"] = np.where(
    df.live_clip_keep,
    df.baseline,
    0
)

df["joint_clip"] = np.where(
    df.live_clip_keep,
    df.Joint_V32,
    0
)

df["joint_clip_historical"] = np.where(
    df.historical_clip_keep,
    df.Joint_V32,
    0
)

df["joint_fusion_historical"] = np.where(
    df.fusion_keep,
    df.Joint_V32,
    0
)

df["engineering_clip"] = np.where(
    df.live_clip_keep,
    df.engineering,
    0
)

pred_out = work / "presence_predictions.csv"

df.to_csv(pred_out, index=False)

pred_hash = sha(pred_out)

print("PREDICTIONS SHA256:", pred_hash)

print("\n=== 6. EVALUATION ONLY ===")

gt = pd.read_csv(
    r6 / "paired_results_1301.csv",
    dtype={"image_id": str}
)

df = df.merge(
    gt[[
        "image_id",
        "neutral_query_id",
        "gt"
    ]],
    on=["image_id", "neutral_query_id"],
    validate="one_to_one"
)

assert len(df) == 1301

y = df["gt"].to_numpy(float)

pos = y > 0
neg = y == 0

assert pos.sum() == 1190
assert neg.sum() == 111

methods = {
    "CountGD++": "baseline",
    "Engineering V1": "engineering",
    "Joint V3.2": "Joint_V32",
    "CountGD++ + CLIP": "baseline_clip",
    "Engineering + CLIP": "engineering_clip",
    "Joint + live CLIP": "joint_clip",
    "Joint + historical CLIP": "joint_clip_historical",
    "Joint + historical Fusion": "joint_fusion_historical"
}

metrics = {}

print(
    f"{'METHOD':<29}"
    f"{'MAE':>10}"
    f"{'RMSE':>10}"
    f"{'P-MAE':>10}"
    f"{'A-MAE':>10}"
    f"{'AZA%':>9}"
    f"{'FZR+%':>9}"
)

for name, field in methods.items():

    p = df[field].to_numpy(float)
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
        "AZA": float(
            (p[neg] == 0).mean()
        ),
        "FZR_positive": float(
            (p[pos] == 0).mean()
        )
    }

    metrics[name] = m

    print(
        f"{name:<29}"
        f"{m['MAE']:>10.4f}"
        f"{m['RMSE']:>10.4f}"
        f"{m['present_MAE']:>10.4f}"
        f"{m['absent_MAE']:>10.4f}"
        f"{100*m['AZA']:>9.2f}"
        f"{100*m['FZR_positive']:>9.2f}"
    )

print("\n=== 7. PRESENCE DIAGNOSTICS ===")

presence = {}

for name, score, gate in [
    ("live_clip", "live_clip", "live_clip_keep"),
    (
        "historical_clip",
        "historical_clip",
        "historical_clip_keep"
    ),
    ("historical_fusion", "fusion_score", "fusion_keep")
]:

    keep = df[gate].to_numpy(bool)
    s = df[score].to_numpy(float)

    m = {
        "ROC_AUC": float(roc_auc_score(pos, s)),
        "AP": float(average_precision_score(pos, s)),
        "present_false_rejected": int(
            (~keep & pos).sum()
        ),
        "absent_rejected": int(
            (~keep & neg).sum()
        ),
        "present_recall": float(
            keep[pos].mean()
        ),
        "absent_rejection": float(
            (~keep[neg]).mean()
        )
    }

    presence[name] = m

    print(name, json.dumps(m, indent=2))

summary = {
    "status": "FROZEN_PRESENCE_DIAGNOSTIC_COMPLETE",
    "queries": 1301,
    "thresholds": {
        "clip": clip_thr,
        "fusion": fusion_thr
    },
    "historical_replay": "PASS",
    "historical_fusion_protocol": "TEXT_ONLY_NO_EXEMPLAR",
    "live_fusion_executed": False,
    "clip_max_diff": float(diff.max()),
    "clip_mean_diff": float(diff.mean()),
    "source_hashes": {
        str(p): sha(p)
        for p in [
            model_path,
            param_path,
            manifest_path,
            clip_dev_path,
            clip_path,
            cgd_path,
            official_path
        ]
    },
    "presence": presence,
    "metrics": metrics,
    "predictions_sha256": pred_hash,
    "new_gpu_calls": 0,
    "training": False,
    "threshold_tuning": False,
    "strict_zero_certified": False,
    "dataset_status": "EXPOSED_REFERENCE",
    "g0": "HOLD"
}

(work / "presence_report.json").write_text(
    json.dumps(summary, indent=2)
)

df.to_csv(
    work / "presence_evaluation_1301.csv",
    index=False
)

print("\nNEW GPU CALLS: 0")
print("THRESHOLD TUNING: NONE")
print("V203 FROZEN PRESENCE DIAGNOSTIC COMPLETE")
