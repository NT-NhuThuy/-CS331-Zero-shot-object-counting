#!/usr/bin/env python3

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold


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


def prepare_X(df, medians=None):

    X = (
        df[FEATURES]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
    )

    if medians is None:
        medians = X.median().fillna(0.0)

    X = X.fillna(medians)

    return X.to_numpy(float), medians


def metrics(gt, pred):

    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)

    err = pred - gt
    ae = np.abs(err)

    return {
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Exact": int((err == 0).sum()),
        "Within1": int((ae <= 1).sum()),
        "Over": int((err > 0).sum()),
        "Under": int((err < 0).sum()),
        "MeanSignedError": float(err.mean()),
    }


def train_classifier(train, positive_status):

    d = train[
        train["status"].isin(
            ["MATCH", positive_status]
        )
    ].copy()

    y = (
        d["status"] == positive_status
    ).astype(int).to_numpy()

    X, medians = prepare_X(d)

    clf = RandomForestClassifier(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=4,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    clf.fit(X, y)

    return clf, medians


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--features_csv",
        required=True
    )

    parser.add_argument(
        "--per_image",
        required=True
    )

    parser.add_argument(
        "--out",
        default=(
            "outputs/pecv_countgd_baseline/"
            "joint_proposal_consolidation"
        )
    )

    parser.add_argument(
        "--folds",
        type=int,
        default=5
    )

    args = parser.parse_args()

    df = pd.read_csv(args.features_csv)
    img = pd.read_csv(args.per_image)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # IMAGE-GROUPED OOF
    # ============================================================

    files = df["file_name"].astype(str)

    unique_files = np.array(
        sorted(files.unique())
    )

    file_df = pd.DataFrame({
        "file_name": unique_files
    })

    gkf = GroupKFold(
        n_splits=args.folds
    )

    # Dummy groups: one row = one image
    image_groups = file_df["file_name"].to_numpy()

    all_parts = []

    for fold, (train_idx, val_idx) in enumerate(
        gkf.split(
            file_df,
            groups=image_groups
        )
    ):

        train_files = set(
            file_df.iloc[train_idx]["file_name"]
        )

        val_files = set(
            file_df.iloc[val_idx]["file_name"]
        )

        train = df[
            df["file_name"].astype(str).isin(
                train_files
            )
        ].copy()

        val = df[
            df["file_name"].astype(str).isin(
                val_files
            )
        ].copy()

        # --------------------------------------------
        # DUPLICATE CLASSIFIER
        # --------------------------------------------

        dup_clf, dup_med = train_classifier(
            train,
            "DUPLICATE_BOX"
        )

        X_val_dup, _ = prepare_X(
            val,
            dup_med
        )

        val["p_duplicate"] = (
            dup_clf.predict_proba(
                X_val_dup
            )[:, 1]
        )

        # --------------------------------------------
        # MERGED CLASSIFIER
        # --------------------------------------------

        merge_clf, merge_med = train_classifier(
            train,
            "MERGED_BOX"
        )

        X_val_merge, _ = prepare_X(
            val,
            merge_med
        )

        val["p_merged"] = (
            merge_clf.predict_proba(
                X_val_merge
            )[:, 1]
        )

        val["fold"] = fold

        all_parts.append(val)

    oof = pd.concat(
        all_parts,
        ignore_index=True
    )

    oof.to_csv(
        out / "joint_oof_scores.csv",
        index=False
    )

    print("=" * 100)
    print("JOINT OOF STRUCTURAL SCORES")
    print("=" * 100)

    print("Rows:", len(oof))

    print("\nStatus counts:")
    print(
        oof["status"]
        .value_counts()
        .to_string()
    )

    # ============================================================
    # THRESHOLD GRID
    # ============================================================

    duplicate_thresholds = [
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
    ]

    merged_gates = [
        0.20,
        0.30,
        0.40,
        0.50,
        0.60,
        0.70,
        0.80,
    ]

    rows = []

    baseline = metrics(
        img["gt_count"],
        img["pred_count"]
    )

    rows.append({
        "scenario": "BASELINE",
        "dup_threshold": np.nan,
        "merge_gate": np.nan,
        "removed_total": 0,
        **baseline
    })

    # ============================================================
    # JOINT RULE
    #
    # remove =
    #     duplicate probability high
    # AND merged probability low
    # ============================================================

    for td in duplicate_thresholds:

        for tm in merged_gates:

            work_det = oof.copy()

            work_det["remove"] = (
                (work_det["p_duplicate"] >= td)
                &
                (work_det["p_merged"] < tm)
            ).astype(int)

            removed_by_image = (
                work_det
                .groupby("file_name")["remove"]
                .sum()
            )

            work_img = img.copy()

            work_img["removed"] = (
                work_img["file_name"]
                .map(removed_by_image)
                .fillna(0)
                .astype(int)
            )

            work_img["corrected_count"] = (
                work_img["pred_count"]
                - work_img["removed"]
            ).clip(lower=0)

            m = metrics(
                work_img["gt_count"],
                work_img["corrected_count"]
            )

            # --------------------------------------------
            # Diagnostic GT breakdown only
            # --------------------------------------------

            removed = work_det[
                work_det["remove"] == 1
            ]

            status_counts = (
                removed["status"]
                .value_counts()
            )

            rows.append({
                "scenario":
                    "JOINT_DUPLICATE_PRUNING",

                "dup_threshold": td,
                "merge_gate": tm,

                "removed_total":
                    int(len(removed)),

                "removed_MATCH":
                    int(
                        status_counts.get(
                            "MATCH", 0
                        )
                    ),

                "removed_DUPLICATE":
                    int(
                        status_counts.get(
                            "DUPLICATE_BOX", 0
                        )
                    ),

                "removed_MERGED":
                    int(
                        status_counts.get(
                            "MERGED_BOX", 0
                        )
                    ),

                "removed_UNMATCHED":
                    int(
                        status_counts.get(
                            "UNMATCHED", 0
                        )
                    ),

                **m
            })

    result = pd.DataFrame(rows)

    result.to_csv(
        out / "joint_threshold_sweep.csv",
        index=False
    )

    # ============================================================
    # BEST
    # ============================================================

    dev = result[
        result["scenario"]
        == "JOINT_DUPLICATE_PRUNING"
    ].copy()

    best_mae = (
        dev
        .sort_values(
            ["MAE", "RMSE"]
        )
        .iloc[0]
    )

    best_rmse = (
        dev
        .sort_values(
            ["RMSE", "MAE"]
        )
        .iloc[0]
    )

    print("\n" + "=" * 100)
    print("BEST JOINT DEVELOPMENT POINT")
    print("=" * 100)

    cols = [
        "dup_threshold",
        "merge_gate",
        "removed_total",

        "removed_MATCH",
        "removed_DUPLICATE",
        "removed_MERGED",
        "removed_UNMATCHED",

        "MAE",
        "RMSE",
        "Exact",
        "Within1",
        "Over",
        "Under",
        "MeanSignedError",
    ]

    print("\nBest MAE:")
    print(
        best_mae[cols].to_string()
    )

    print("\nBest RMSE:")
    print(
        best_rmse[cols].to_string()
    )

    print("\n" + "=" * 100)
    print("TOP 15 BY MAE")
    print("=" * 100)

    print(
        dev
        .sort_values(
            ["MAE", "RMSE"]
        )[cols]
        .head(15)
        .to_string(index=False)
    )

    print("\nOutputs:")
    print(
        " ",
        out / "joint_oof_scores.csv"
    )

    print(
        " ",
        out / "joint_threshold_sweep.csv"
    )

    print("\nIMPORTANT:")
    print(
        "Thresholds ở đây chỉ dùng DEVELOPMENT DIAGNOSTIC."
    )

    print(
        "Không freeze threshold này cho TEST."
    )

    print("\nDONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
