import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/joint_semantic_counting_v1"

OOF = BASE / "p3_oof_v4_v1/assembled_oof_v1"
TRAIN_SEM = BASE / "joint_v2_fsc_train_features_v1"
VAL = BASE / "joint_v1_fsc_val_failure_audit_v1"

OUT = BASE / "joint_v3_p8_soft_router_v1"

SEED = 42
MAX_LOG_CORRECTION = float(np.log(4.0))
RIDGE_ALPHA = 100.0

if OUT.exists():
    raise SystemExit(f"STOP: output exists: {OUT}")


def load_data(split):
    if split == "train":
        graph = pd.read_csv(
            OOF / "oof_train_graph_predictions.csv"
        ).sort_values("graph_id").reset_index(drop=True)

        with np.load(
            OOF / "oof_train_node_contributions.npz"
        ) as z:
            ids = z["global_node_id"].astype(np.int64)
            gid = z["node_graph_id"].astype(np.int64)
            r = z["oof_structural_contribution"].astype(float)

        with np.load(
            TRAIN_SEM / "frozen_train_node_scores.npz"
        ) as z:
            assert np.array_equal(
                ids, z["global_node_id"]
            )
            assert np.array_equal(
                gid, z["node_graph_id"]
            )
            s = z["semantic_score"].astype(float)

        gt = graph.gt_count.to_numpy(float)
        native = graph.baseline_count.to_numpy(float)
        v4 = graph.oof_v4_count.to_numpy(float)

        expected_g, expected_n = 3659, 190353

    else:
        graph = pd.read_csv(
            VAL / "development_graph_diagnostics.csv"
        ).sort_values("graph_id").reset_index(drop=True)

        with np.load(
            VAL / "frozen_node_scores.npz"
        ) as z:
            gid = z["node_graph_id"].astype(np.int64)
            r = z["structural_contribution"].astype(float)
            s = z["semantic_score"].astype(float)

        gt = graph["gt"].to_numpy(float)
        native = graph["native"].to_numpy(float)
        v4 = graph["v4"].to_numpy(float)

        expected_g, expected_n = 1286, 84250

    G = len(graph)
    assert G == expected_g
    assert len(r) == len(s) == len(gid) == expected_n
    assert np.array_equal(
        graph.graph_id.to_numpy(), np.arange(G)
    )
    assert np.isfinite(r).all()
    assert np.isfinite(s).all()
    assert np.isfinite(v4).all()
    assert (r >= 0).all()
    assert (native >= 0).all()
    assert (v4 >= 0).all()

    assert np.max(np.abs(
        np.bincount(gid, weights=r, minlength=G) - v4
    )) < 1e-3

    n = np.bincount(gid, minlength=G)
    den = np.maximum(n, 1)

    mean_r = v4 / den

    std_r = np.sqrt(np.maximum(
        np.bincount(
            gid, weights=r*r, minlength=G
        ) / den - mean_r**2, 0
    ))

    frac_low_r = np.bincount(
        gid, weights=(r < 0.5).astype(float),
        minlength=G
    ) / den

    frac_high_r = np.bincount(
        gid, weights=(r > 1.0).astype(float),
        minlength=G
    ) / den

    mean_s = np.bincount(
        gid, weights=s, minlength=G
    ) / den

    std_s = np.sqrt(np.maximum(
        np.bincount(
            gid, weights=s*s, minlength=G
        ) / den - mean_s**2, 0
    ))

    weighted_s = np.bincount(
        gid, weights=s*r, minlength=G
    ) / np.maximum(v4, 1e-8)

    frac_low_s = np.bincount(
        gid, weights=(s < 0.5).astype(float),
        minlength=G
    ) / den

    frac_high_s = np.bincount(
        gid, weights=(s > 0.99).astype(float),
        minlength=G
    ) / den

    Xs = np.column_stack([
        np.log1p(native),
        np.log1p(v4),
        native-v4,
        v4/(native+1),
        np.log1p(np.abs(native-v4)),
        mean_r,
        std_r,
        frac_low_r,
        frac_high_r,
    ])

    Xj = np.column_stack([
        Xs,
        mean_s,
        std_s,
        weighted_s,
        frac_low_s,
        frac_high_s,
    ])

    assert np.isfinite(Xj).all()

    groups = (
        graph["query"].astype(str)
        .str.strip()
        .str.casefold()
        .to_numpy()
    )

    return dict(
        graph=graph, gt=gt, native=native,
        v4=v4, Xs=Xs, Xj=Xj, groups=groups
    )


def logistic():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0, max_iter=2000, random_state=SEED
        )
    )


def ridge():
    return make_pipeline(
        StandardScaler(),
        Ridge(alpha=RIDGE_ALPHA)
    )


def fit_models(data, rows):
    gt = data["gt"][rows]
    v4 = data["v4"][rows]

    valid = np.abs(v4-gt) > 1e-4
    over = v4 > gt+1e-4
    under = gt > v4+1e-4

    assert over.sum() >= 20
    assert under.sum() >= 20

    ys = over[valid].astype(int)
    assert len(np.unique(ys)) == 2

    struct_router = logistic()
    joint_router = logistic()

    struct_router.fit(
        data["Xs"][rows][valid], ys
    )
    joint_router.fit(
        data["Xj"][rows][valid], ys
    )

    # Both router variants share structural-only
    # magnitude models: controlled semantic ablation.
    up = ridge()
    down = ridge()

    up_target = np.clip(
        np.log((gt[under]+1)/(v4[under]+1)),
        0, MAX_LOG_CORRECTION
    )

    down_target = np.clip(
        np.log((v4[over]+1)/(gt[over]+1)),
        0, MAX_LOG_CORRECTION
    )

    X = data["Xs"][rows]

    up.fit(X[under], up_target)
    down.fit(X[over], down_target)

    return struct_router, joint_router, up, down


def predict(data, rows, models, joint=False):
    struct_router, joint_router, up, down = models

    Xs = data["Xs"][rows]
    Xj = data["Xj"][rows]

    router = joint_router if joint else struct_router
    Xroute = Xj if joint else Xs

    p_over = router.predict_proba(Xroute)[:, 1]

    up_magnitude = np.clip(
        up.predict(Xs), 0, MAX_LOG_CORRECTION
    )
    down_magnitude = np.clip(
        down.predict(Xs), 0, MAX_LOG_CORRECTION
    )

    # Soft routing: no hard over/under decision.
    log_delta = (
        (1-p_over)*up_magnitude
        - p_over*down_magnitude
    )

    v4 = data["v4"][rows]
    native = data["native"][rows]

    pred = (1+v4)*np.exp(log_delta)-1
    pred = np.maximum(pred, 0)

    # Cannot create detections when no native candidate exists.
    pred = np.where(native > 0, pred, 0)

    assert np.isfinite(pred).all()
    return pred, p_over


def report(name, pred, gt):
    err = pred-gt
    values = dict(
        MAE=float(np.abs(err).mean()),
        RMSE=float(np.sqrt(np.mean(err**2))),
        Bias=float(err.mean())
    )

    print(
        f"{name:22s}"
        f" MAE={values['MAE']:.6f}"
        f" RMSE={values['RMSE']:.6f}"
        f" Bias={values['Bias']:+.6f}"
    )
    return values


def group_bootstrap(delta, groups):
    unique, inverse = np.unique(groups, return_inverse=True)
    K = len(unique)

    sums = np.bincount(inverse, weights=delta, minlength=K)
    counts = np.bincount(inverse, minlength=K)

    rng = np.random.default_rng(SEED)
    sample = rng.integers(0, K, size=(3000, K))

    bootstrap = (
        sums[sample].sum(axis=1)
        / counts[sample].sum(axis=1)
    )

    return np.quantile(bootstrap, [0.025, 0.975])


def main():
    tr = load_data("train")
    va = load_data("val")

    assert tr["Xs"].shape == (3659, 9)
    assert tr["Xj"].shape == (3659, 14)
    assert va["Xs"].shape == (1286, 9)
    assert va["Xj"].shape == (1286, 14)

    assert set(tr["groups"]).isdisjoint(
        set(va["groups"])
    )

    print("="*70)
    print("P8 — JOINT V3 SOFT BIDIRECTIONAL CORRECTION")
    print("="*70)
    print("TRAIN: FSC TRAIN OOF V4")
    print("VAL: frozen full-train V4")
    print("Semantic enters router only")
    print("Shared structural magnitude heads")
    print("Max multiplicative correction: 4x")

    # Grouped CV entirely on FSC TRAIN.
    cv = GroupKFold(n_splits=5)

    cv_struct = np.full(len(tr["gt"]), np.nan)
    cv_joint = np.full(len(tr["gt"]), np.nan)

    print("\n[1] TRAIN QUERY-GROUPED CV")

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(
            tr["Xs"],
            groups=tr["groups"]
        ), 1
    ):
        assert not (
            set(tr["groups"][train_idx])
            & set(tr["groups"][val_idx])
        )

        models = fit_models(tr, train_idx)

        cv_struct[val_idx], _ = predict(
            tr, val_idx, models, joint=False
        )
        cv_joint[val_idx], _ = predict(
            tr, val_idx, models, joint=True
        )

        print(
            f"Fold {fold}:"
            f" train={len(train_idx)}"
            f" val={len(val_idx)}"
        )

    assert np.isfinite(cv_struct).all()
    assert np.isfinite(cv_joint).all()

    print("\n[2] TRAIN OOF CV DIAGNOSTIC")
    report("OOF V4", tr["v4"], tr["gt"])
    report("P8 Structural CV", cv_struct, tr["gt"])
    report("P8 Joint CV", cv_joint, tr["gt"])

    # Frozen architecture; fit using all FSC TRAIN.
    print("\n[3] FIT FULL TRAIN / EVALUATE FSC VAL")

    models = fit_models(
        tr, np.arange(len(tr["gt"]))
    )

    rows = np.arange(len(va["gt"]))

    pred_struct, prob_struct = predict(
        va, rows, models, joint=False
    )

    pred_joint, prob_joint = predict(
        va, rows, models, joint=True
    )

    metrics = {}
    metrics["native"] = report(
        "CountGD native", va["native"], va["gt"]
    )
    metrics["v4"] = report(
        "Frozen V4", va["v4"], va["gt"]
    )
    metrics["structural"] = report(
        "P8 Structural-only", pred_struct, va["gt"]
    )
    metrics["joint"] = report(
        "P8 Structural+A3", pred_joint, va["gt"]
    )

    print("\n[4] INCREMENTAL COMPARISON")

    ae_struct = np.abs(pred_struct-va["gt"])
    ae_joint = np.abs(pred_joint-va["gt"])
    ae_v4 = np.abs(va["v4"]-va["gt"])

    for name, delta in [
        ("Joint - Structural", ae_joint-ae_struct),
        ("Joint - V4", ae_joint-ae_v4),
    ]:
        lo, hi = group_bootstrap(delta, va["groups"])
        print(
            f"{name}: deltaMAE={delta.mean():+.6f}"
            f" CI=[{lo:+.6f}, {hi:+.6f}]"
        )

    print("\n[5] OVERCOUNT / UNDERCOUNT")

    for name, mask in [
        ("V4 UNDERCOUNT", va["v4"] < va["gt"]-1e-4),
        ("V4 OVERCOUNT", va["v4"] > va["gt"]+1e-4),
    ]:
        print(
            f"{name:15s} n={mask.sum()}"
            f" V4_MAE={ae_v4[mask].mean():.4f}"
            f" Struct_MAE={ae_struct[mask].mean():.4f}"
            f" Joint_MAE={ae_joint[mask].mean():.4f}"
        )

    print("\n[6] COUNT RANGES")

    gt = va["gt"]

    for name, mask in [
        ("1-10", (gt>=1)&(gt<=10)),
        ("11-50", (gt>10)&(gt<=50)),
        ("51-100", (gt>50)&(gt<=100)),
        (">100", gt>100),
    ]:
        print(
            f"{name:8s} n={mask.sum():4d}"
            f" V4={ae_v4[mask].mean():.4f}"
            f" Struct={ae_struct[mask].mean():.4f}"
            f" Joint={ae_joint[mask].mean():.4f}"
        )

    # Save only after all checks and evaluation finish.
    OUT.mkdir(parents=True, exist_ok=False)

    results = va["graph"][[
        "graph_id", "query"
    ]].copy()

    results["gt_count"] = va["gt"]
    results["native_count"] = va["native"]
    results["v4_count"] = va["v4"]
    results["p8_struct_count"] = pred_struct
    results["p8_joint_count"] = pred_joint
    results["p_over_struct"] = prob_struct
    results["p_over_joint"] = prob_joint

    results.to_csv(
        OUT / "p8_fsc_val_predictions.csv",
        index=False
    )

    joblib.dump(
        dict(
            structural_router=models[0],
            joint_router=models[1],
            increase_head=models[2],
            decrease_head=models[3],
        ),
        OUT / "p8_models.joblib"
    )

    protocol = dict(
        name="joint_v3_p8_soft_router_v1",
        status="exploratory_development",
        seed=SEED,
        magnitude_alpha=RIDGE_ALPHA,
        router_C=1.0,
        max_multiplicative_correction=4.0,
        train_source="FSC_TRAIN_5fold_OOF_V4",
        evaluation_source="FSC_VAL_frozen_V4",
        semantic_features_used_in="router_only",
        official_test_used=False,
        nested_evaluation=False,
        metrics=metrics,
    )

    (OUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2)
    )

    print("\nSAVED:", OUT)
    print("P8 COMPLETE — DEVELOPMENT ONLY / NO TEST")


if __name__ == "__main__":
    main()
