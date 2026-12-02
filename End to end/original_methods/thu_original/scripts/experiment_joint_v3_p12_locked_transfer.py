import sys
import json
import hashlib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str((ROOT / "scripts").resolve()))

from experiment_joint_v3_p11_reliability import (
    load_train,
    fit_candidate,
    candidate,
    inner_risk_examples,
    fit_reliability,
    apply_reliability,
)

# P8 is not imported: its module-level output guard has side effects.

BASE = ROOT / "outputs/joint_semantic_counting_v1"

OUT = BASE / "joint_v3_p12_locked_transfer_v1"

P8_CSV = (
    BASE / "joint_v3_p8_soft_router_v1"
    / "p8_fsc_val_predictions.csv"
)

assert not OUT.exists(), (
    f"STOP: experiment already exists: {OUT}"
)


def load_val_features():
    """Reproduce P8 VAL features without importing the P8 module."""

    val_dir = (
        BASE / "joint_v1_fsc_val_failure_audit_v1"
    )

    graph = pd.read_csv(
        val_dir / "development_graph_diagnostics.csv"
    ).sort_values("graph_id").reset_index(drop=True)

    with np.load(
        val_dir / "frozen_node_scores.npz",
        allow_pickle=False,
    ) as z:
        gid = z["node_graph_id"].astype(np.int64)
        r = z["structural_contribution"].astype(float)
        sem = z["semantic_score"].astype(float)

    G = 1286
    N = 84250

    assert len(graph) == G
    assert len(gid) == len(r) == len(sem) == N

    assert np.array_equal(
        graph["graph_id"].to_numpy(),
        np.arange(G),
    )

    assert np.all((gid >= 0) & (gid < G))
    assert np.isfinite(r).all()
    assert np.isfinite(sem).all()
    assert (r >= 0).all()

    gt = graph["gt"].to_numpy(float)
    native = graph["native"].to_numpy(float)
    v4 = graph["v4"].to_numpy(float)

    assert np.isfinite(gt).all()
    assert np.isfinite(native).all()
    assert np.isfinite(v4).all()
    assert (native >= 0).all()
    assert (v4 >= 0).all()

    reconstructed = np.bincount(
        gid, weights=r, minlength=G
    )

    assert np.max(
        np.abs(reconstructed-v4)
    ) < 1e-3

    n = np.bincount(gid, minlength=G)
    den = np.maximum(n, 1)

    def fraction(condition):
        return np.bincount(
            gid,
            weights=condition.astype(float),
            minlength=G,
        ) / den

    mean_r = v4 / den

    std_r = np.sqrt(np.maximum(
        np.bincount(
            gid, weights=r*r, minlength=G
        ) / den - mean_r**2,
        0,
    ))

    mean_s = np.bincount(
        gid, weights=sem, minlength=G
    ) / den

    std_s = np.sqrt(np.maximum(
        np.bincount(
            gid, weights=sem*sem, minlength=G
        ) / den - mean_s**2,
        0,
    ))

    weighted_s = np.bincount(
        gid, weights=sem*r, minlength=G
    ) / np.maximum(v4, 1e-8)

    Xs = np.column_stack([
        np.log1p(native),
        np.log1p(v4),
        native-v4,
        v4/(native+1),
        np.log1p(np.abs(native-v4)),
        mean_r,
        std_r,
        fraction(r < 0.5),
        fraction(r > 1.0),
    ])

    Xj = np.column_stack([
        Xs,
        mean_s,
        std_s,
        weighted_s,
        fraction(sem < 0.5),
        fraction(sem > 0.99),
    ])

    assert Xs.shape == (G, 9)
    assert Xj.shape == (G, 14)
    assert np.isfinite(Xj).all()

    groups = (
        graph["query"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .to_numpy()
    )

    return {
        "gt": gt,
        "native": native,
        "v4": v4,
        "Xs": Xs,
        "Xj": Xj,
        "groups": groups,
    }


def sha256(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

def metrics(pred, gt):
    e = pred - gt

    return {
        "mae": float(np.abs(e).mean()),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "bias": float(e.mean()),
    }

def show(name, pred, gt):
    m = metrics(pred, gt)

    print(
        f"{name:25s}"
        f" MAE={m['mae']:.6f}"
        f" RMSE={m['rmse']:.6f}"
        f" Bias={m['bias']:+.6f}"
    )

    return m

def bootstrap(delta, groups):
    uq, inv = np.unique(groups, return_inverse=True)
    k = len(uq)

    sums = np.bincount(
        inv, weights=delta, minlength=k
    )

    counts = np.bincount(inv, minlength=k)

    rng = np.random.default_rng(42)

    samples = rng.integers(
        0, k, size=(3000, k)
    )

    b = (
        sums[samples].sum(axis=1)
        / counts[samples].sum(axis=1)
    )

    return np.quantile(b, [0.025, 0.975])

print("=" * 72)
print("P12 — LOCKED JOINT V3.2 TRANSFER")
print("=" * 72)

# =====================================================
# 1. Fit using FSC TRAIN OOF only
# =====================================================

print("\n[1] FIT FULL FSC TRAIN OOF")

train = load_train()

assert len(train["gt"]) == 3659
assert train["xs"].shape == (3659, 9)
assert train["xj"].shape == (3659, 14)

all_train = np.arange(len(train["gt"]))

print("Fitting P8 candidate models...", flush=True)

candidate_models = fit_candidate(
    train, all_train
)

print(
    "Generating cross-fitted reliability examples...",
    flush=True
)

risk_examples = inner_risk_examples(
    train, all_train
)

risk_models = {}

for name in [
    "struct",
    "joint_struct",
    "joint_sem",
]:
    x, target_mae, target_mse = risk_examples[name]

    assert len(x) == len(train["gt"])
    assert np.isfinite(x).all()
    assert np.isfinite(target_mae).all()
    assert np.isfinite(target_mse).all()

    risk_models[name] = fit_reliability(
        x, target_mae, target_mse
    )

    print(
        "Fitted reliability:",
        name,
        "samples=",
        len(x),
        flush=True,
    )

# =====================================================
# 2. Freeze BEFORE reading VAL
# =====================================================

OUT.mkdir(parents=True, exist_ok=False)

model_path = OUT / "locked_p11_models.joblib"

joblib.dump(
    {
        "candidate_models": candidate_models,
        "risk_models": risk_models,
    },
    model_path
)

lock = {
    "name": "joint_v3_p12_locked_transfer_v1",
    "status": "frozen_before_val_evaluation",
    "base": "FSC_TRAIN_OOF_V4",
    "semantic": "frozen_A3",
    "candidate": "P8_soft_router",
    "reliability": "P11_semantic_risk",
    "risk_training": "4fold_query_group_crossfit",
    "router_C": 1.0,
    "ridge_alpha": 100.0,
    "max_log_correction": float(np.log(4.0)),
    "acceptance_rule":
        "predicted_mae_gain>0_and_predicted_mse_gain>0",
    "official_test_used": False,
    "nested_base_model_evaluation": False,
    "source_sha256": {
        "p11": sha256(
            ROOT / "scripts"
            / "experiment_joint_v3_p11_reliability.py"
        ),
        "p8": sha256(
            ROOT / "scripts"
            / "experiment_joint_v3_p8_soft_router.py"
        ),
    },
    "model_sha256": sha256(model_path),
}

(OUT / "lock_manifest.json").write_text(
    json.dumps(lock, indent=2),
    encoding="utf-8"
)

print("\n[2] MODEL FROZEN")
print("Model SHA256:", lock["model_sha256"])
print("Saved:", model_path)
print("No FSC VAL used during model fitting")

# =====================================================
# 3. Read FSC VAL after freeze
# =====================================================

print("\n[3] LOAD FSC VAL — DEVELOPMENT ONLY")

raw = load_val_features()

val = {
    "gt": raw["gt"],
    "v4": raw["v4"],
    "native": raw["native"],
    "xs": raw["Xs"],
    "xj": raw["Xj"],
    "groups": raw["groups"],
}

assert len(val["gt"]) == 1286
assert val["xs"].shape == (1286, 9)
assert val["xj"].shape == (1286, 14)

rows = np.arange(1286)

struct_candidate = candidate(
    val, rows, candidate_models, joint=False
)

joint_candidate = candidate(
    val, rows, candidate_models, joint=True
)

# =====================================================
# 4. P8 reproduction parity
# =====================================================

print("\n[4] P8 REPRODUCTION PARITY")

saved = pd.read_csv(P8_CSV).sort_values(
    "graph_id"
).reset_index(drop=True)

assert len(saved) == 1286
assert np.array_equal(
    saved["graph_id"].to_numpy(),
    np.arange(1286)
)

assert np.allclose(
    saved["gt_count"].to_numpy(float),
    val["gt"],
    rtol=0, atol=1e-8
)

for label, actual, column in [
    (
        "Structural",
        struct_candidate["pred"],
        "p8_struct_count",
    ),
    (
        "Joint",
        joint_candidate["pred"],
        "p8_joint_count",
    ),
]:
    expected = saved[column].to_numpy(float)

    diff = float(
        np.max(np.abs(actual - expected))
    )

    print(label, "max_diff=", diff)

    assert diff < 1e-4, (
        "STOP: P8 reproduction mismatch"
    )

print("P8 PARITY: PASS")

# =====================================================
# 5. Apply frozen reliability models
# =====================================================

print("\n[5] APPLY LOCKED RELIABILITY")

p11_struct, gate_struct = apply_reliability(
    val, rows, struct_candidate,
    risk_models["struct"],
    semantic=False,
)

p11_joint_structrisk, gate_joint_struct = (
    apply_reliability(
        val, rows, joint_candidate,
        risk_models["joint_struct"],
        semantic=False,
    )
)

p11_joint_semrisk, gate_joint_sem = (
    apply_reliability(
        val, rows, joint_candidate,
        risk_models["joint_sem"],
        semantic=True,
    )
)

preds = {
    "CountGD native": val["native"],
    "Frozen V4": val["v4"],
    "Raw P8 Joint": joint_candidate["pred"],
    "P11 Structural": p11_struct,
    "P11 Joint + Structural Risk":
        p11_joint_structrisk,
    "P11 Joint + Semantic Risk":
        p11_joint_semrisk,
}

print("\n[6] FSC VAL COUNTING RESULTS")

results = {}

for name, pred in preds.items():
    results[name] = show(
        name, pred, val["gt"]
    )

# =====================================================
# 6. Paired comparisons
# =====================================================

print("\n[7] PAIRED QUERY BOOTSTRAP")

comparisons = [
    (
        "Semantic Risk - Structural Risk",
        p11_joint_semrisk,
        p11_joint_structrisk,
    ),
    (
        "P11 Joint - P8 Joint",
        p11_joint_semrisk,
        joint_candidate["pred"],
    ),
    (
        "P11 Joint - V4",
        p11_joint_semrisk,
        val["v4"],
    ),
]

for label, a, b in comparisons:
    delta = (
        np.abs(a-val["gt"])
        - np.abs(b-val["gt"])
    )

    lo, hi = bootstrap(
        delta, val["groups"]
    )

    print(
        f"{label}:"
        f" deltaMAE={delta.mean():+.6f}"
        f" CI=[{lo:+.6f}, {hi:+.6f}]"
    )

# =====================================================
# 7. Failure behavior
# =====================================================

gt = val["gt"]
v4 = val["v4"]

print("\n[8] ACCEPTANCE AND FAILURE ANALYSIS")

under = v4 < gt - 1e-4
over = v4 > gt + 1e-4

for name, gate in [
    ("Structural", gate_struct),
    ("Joint Structural Risk", gate_joint_struct),
    ("Joint Semantic Risk", gate_joint_sem),
]:
    print(
        f"{name:23s}"
        f" accept={gate.mean():.4f}"
        f" under={gate[under].mean():.4f}"
        f" over={gate[over].mean():.4f}"
    )

for label, mask in [
    ("UNDERCOUNT", under),
    ("OVERCOUNT", over),
    ("GT > 100", gt > 100),
]:
    print(
        f"\n{label}: n={mask.sum()}"
    )

    for name, pred in [
        ("V4", v4),
        ("P8 Joint", joint_candidate["pred"]),
        ("P11 Joint", p11_joint_semrisk),
    ]:
        mae = np.abs(
            pred[mask]-gt[mask]
        ).mean()

        print(
            f"  {name:14s} MAE={mae:.6f}"
        )

# =====================================================
# 8. Save predictions and audit
# =====================================================

result = saved[["graph_id", "query"]].copy()

result["gt_count"] = gt
result["v4_count"] = v4
result["p8_joint_count"] = joint_candidate["pred"]
result["p11_struct_count"] = p11_struct
result["p11_joint_structrisk_count"] = (
    p11_joint_structrisk
)
result["p11_joint_semrisk_count"] = (
    p11_joint_semrisk
)
result["p11_joint_semrisk_accept"] = gate_joint_sem

result.to_csv(
    OUT / "p12_fsc_val_predictions.csv",
    index=False,
)

audit = {
    "status": "development_only",
    "model_frozen_before_val": True,
    "no_val_tuning": True,
    "official_test_used": False,
    "metrics": results,
}

(OUT / "development_audit.json").write_text(
    json.dumps(audit, indent=2),
    encoding="utf-8",
)

print("\nP12 COMPLETE — LOCKED DEVELOPMENT TRANSFER")
print("Saved:", OUT)
print("No official TEST / No retraining on VAL")
