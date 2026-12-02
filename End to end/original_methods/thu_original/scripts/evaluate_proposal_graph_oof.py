#!/usr/bin/env python3
"""
Image-grouped out-of-fold diagnostic for CountGD++ proposal graph features.

DIAGNOSTIC / DEVELOPMENT ONLY.
Uses GT-derived audit statuses as supervision, but every held-out prediction is
made on images not used to fit that fold.

Two structural tasks are evaluated separately:
  1) DUPLICATE_BOX vs MATCH
  2) MERGED_BOX    vs MATCH

UNMATCHED is intentionally excluded because visual review showed that
UNMATCHED does not reliably mean "wrong target"; many are partial/GT-point-miss
target proposals.

Input:
  proposal_graph_features.csv from analyze_proposal_graph_features.py

Outputs:
  oof_predictions.csv
  cv_summary.csv
  feature_importance.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import (
        roc_auc_score,
        average_precision_score,
        balanced_accuracy_score,
        precision_recall_fscore_support,
    )
    from sklearn.model_selection import GroupKFold
except ImportError as e:
    raise SystemExit(
        "scikit-learn is required. Install it in the current environment, e.g.:\n"
        "  pip install scikit-learn\n"
        f"\nOriginal error: {e}"
    )

FEATURES = [
    "score",
    "exemplar_area_ratio",
    "normalized_area",
    "box_diag_norm",
    "max_iou",
    "sum_iou",
    "mean_iou_positive",
    "overlap_iou05",
    "overlap_iou10",
    "overlap_iou20",
    "overlap_iou30",
    "overlap_iou50",
    "nearest_center_dist_norm_img",
    "nearest_center_dist_norm_box",
    "other_centers_inside",
    "smaller_centers_inside",
    "much_smaller_centers_inside",
    "higher_score_centers_inside",
    "center_inside_larger",
    "center_inside_much_larger",
    "local_neighbor_count",
    "local_higher_score_count",
    "area_to_local_median",
]

TASKS = {
    "duplicate_vs_match": ("DUPLICATE_BOX", "MATCH"),
    "merged_vs_match": ("MERGED_BOX", "MATCH"),
}


def sanitize_matrix(df, features, medians=None):
    X = df[features].apply(pd.to_numeric, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    )
    if medians is None:
        medians = X.median(axis=0).fillna(0.0)
    X = X.fillna(medians)
    return X.to_numpy(dtype=float), medians


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", required=True)
    ap.add_argument(
        "--out",
        default="outputs/pecv_countgd_baseline/proposal_graph_cv",
    )
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--trees", type=int, default=500)
    ap.add_argument("--max_depth", type=int, default=8)
    ap.add_argument("--min_samples_leaf", type=int, default=4)
    args = ap.parse_args()

    df = pd.read_csv(args.features_csv)

    required = {"file_name", "status"} | set(FEATURES)
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_oof = []
    summaries = []
    importances = []

    print("=" * 100)
    print("COUNTGD++ IMAGE-GROUPED OOF PROPOSAL-GRAPH DIAGNOSTIC")
    print("=" * 100)

    for task_name, (positive_status, negative_status) in TASKS.items():
        d = df[df["status"].isin([positive_status, negative_status])].copy()
        d["label"] = d["status"].eq(positive_status).astype(int)

        groups = d["file_name"].astype(str).to_numpy()
        unique_groups = np.unique(groups)
        n_splits = min(args.folds, len(unique_groups))
        if n_splits < 2:
            raise SystemExit(f"Not enough image groups for {task_name}")

        y = d["label"].to_numpy(dtype=int)
        oof = np.full(len(d), np.nan, dtype=float)
        fold_ids = np.full(len(d), -1, dtype=int)
        fold_importances = []

        gkf = GroupKFold(n_splits=n_splits)

        for fold, (tr, va) in enumerate(gkf.split(d, y, groups)):
            train_df = d.iloc[tr]
            valid_df = d.iloc[va]

            Xtr, medians = sanitize_matrix(train_df, FEATURES)
            Xva, _ = sanitize_matrix(valid_df, FEATURES, medians)
            ytr = y[tr]

            clf = RandomForestClassifier(
                n_estimators=args.trees,
                max_depth=args.max_depth,
                min_samples_leaf=args.min_samples_leaf,
                class_weight="balanced_subsample",
                random_state=1000 + fold,
                n_jobs=-1,
            )
            clf.fit(Xtr, ytr)

            oof[va] = clf.predict_proba(Xva)[:, 1]
            fold_ids[va] = fold
            fold_importances.append(clf.feature_importances_)

        if not np.isfinite(oof).all():
            raise RuntimeError(f"OOF prediction missing for {task_name}")

        auc = roc_auc_score(y, oof)
        ap_score = average_precision_score(y, oof)

        # Fixed 0.5 is reported without tuning.
        pred05 = (oof >= 0.5).astype(int)
        bal_acc = balanced_accuracy_score(y, pred05)
        p, r, f1, _ = precision_recall_fscore_support(
            y, pred05, average="binary", zero_division=0
        )

        summaries.append({
            "task": task_name,
            "positive_status": positive_status,
            "negative_status": negative_status,
            "rows": len(d),
            "positive_rows": int(y.sum()),
            "negative_rows": int((1-y).sum()),
            "image_groups": len(unique_groups),
            "folds": n_splits,
            "roc_auc_oof": auc,
            "average_precision_oof": ap_score,
            "balanced_accuracy_at_0.5": bal_acc,
            "precision_at_0.5": p,
            "recall_at_0.5": r,
            "f1_at_0.5": f1,
        })

        imp = np.mean(np.stack(fold_importances, axis=0), axis=0)
        for feat_name, value in zip(FEATURES, imp):
            importances.append({
                "task": task_name,
                "feature": feat_name,
                "mean_rf_importance": float(value),
            })

        result = d[
            [c for c in [
                "file_name", "query", "pred_index", "status", "score",
                "x0", "y0", "x1", "y1"
            ] if c in d.columns]
        ].copy()
        result["task"] = task_name
        result["label"] = y
        result["oof_probability"] = oof
        result["fold"] = fold_ids
        all_oof.append(result)

        print(f"\n[{task_name}]")
        print(f"  rows / positives       : {len(d)} / {int(y.sum())}")
        print(f"  image groups / folds   : {len(unique_groups)} / {n_splits}")
        print(f"  OOF ROC-AUC            : {auc:.6f}")
        print(f"  OOF Average Precision  : {ap_score:.6f}")
        print(f"  Balanced Acc @ 0.5     : {bal_acc:.6f}")
        print(f"  Precision @ 0.5        : {p:.6f}")
        print(f"  Recall @ 0.5           : {r:.6f}")
        print(f"  F1 @ 0.5               : {f1:.6f}")

    summary_df = pd.DataFrame(summaries)
    oof_df = pd.concat(all_oof, ignore_index=True)
    imp_df = pd.DataFrame(importances).sort_values(
        ["task", "mean_rf_importance"], ascending=[True, False]
    )

    summary_df.to_csv(out / "cv_summary.csv", index=False)
    oof_df.to_csv(out / "oof_predictions.csv", index=False)
    imp_df.to_csv(out / "feature_importance.csv", index=False)

    print("\n" + "=" * 100)
    print("TOP RANDOM-FOREST FEATURES")
    print("=" * 100)
    for task_name in TASKS:
        print(f"\n[{task_name}]")
        print(
            imp_df[imp_df["task"].eq(task_name)]
            .head(10)[["feature", "mean_rf_importance"]]
            .to_string(index=False)
        )

    print("\nOutputs:")
    print(" ", out / "cv_summary.csv")
    print(" ", out / "oof_predictions.csv")
    print(" ", out / "feature_importance.csv")
    print("\nIMPORTANT:")
    print(" - This is image-grouped OOF development evidence, not final TEST performance.")
    print(" - UNMATCHED is deliberately excluded from structural training.")
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
