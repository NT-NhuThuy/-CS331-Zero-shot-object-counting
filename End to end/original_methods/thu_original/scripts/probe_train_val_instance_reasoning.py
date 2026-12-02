#!/usr/bin/env python3

import os
import glob
import argparse

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = (
    "outputs/fsc147_instance_reasoning_features"
)

OUT_DIR = (
    "outputs/fsc147_instance_reasoning_probe"
)


# ============================================================
# LOAD SHARDED FEATURES
# ============================================================

def load_split(split):

    base = os.path.join(
        ROOT,
        split,
        "threshold_023",
    )

    meta_files = sorted(
        glob.glob(
            os.path.join(
                base,
                "shard_*_metadata.csv",
            )
        )
    )

    if not meta_files:
        raise RuntimeError(
            f"No metadata shards for {split}"
        )

    frames = []
    embeddings = []

    for meta_path in meta_files:

        emb_path = meta_path.replace(
            "_metadata.csv",
            "_embeddings.npy",
        )

        if not os.path.exists(
            emb_path
        ):
            raise RuntimeError(
                f"Missing embeddings: {emb_path}"
            )

        df = pd.read_csv(
            meta_path
        )

        emb = np.load(
            emb_path
        ).astype(
            np.float32
        )

        if len(df) != len(emb):
            raise RuntimeError(
                f"Metadata/embedding mismatch: "
                f"{meta_path}"
            )

        # Sanity: shard indices should correspond
        # directly to embedding rows.
        if "shard_embedding_index" in df:

            expected = np.arange(
                len(df)
            )

            actual = (
                df[
                    "shard_embedding_index"
                ]
                .to_numpy()
            )

            if not np.array_equal(
                actual,
                expected,
            ):
                raise RuntimeError(
                    f"Bad embedding index mapping: "
                    f"{meta_path}"
                )

        frames.append(
            df
        )

        embeddings.append(
            emb
        )

    df = pd.concat(
        frames,
        ignore_index=True,
    )

    emb = np.concatenate(
        embeddings,
        axis=0,
    )

    print(
        f"{split.upper():5s} "
        f"rows={len(df):7d} "
        f"images={df['file_name'].nunique():4d} "
        f"classes={df['query'].nunique():3d} "
        f"emb={emb.shape}"
    )

    return (
        df,
        emb,
    )


# ============================================================
# INFERENCE-AVAILABLE NEIGHBORHOOD FEATURES
# ============================================================

RELATION_COLUMNS = [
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


def relation_features_for_image(
    g,
):

    cx = (
        g["cx_norm"]
        .to_numpy(
            np.float32
        )
    )

    cy = (
        g["cy_norm"]
        .to_numpy(
            np.float32
        )
    )

    w = np.maximum(
        g["w_norm"]
        .to_numpy(
            np.float32
        ),
        1e-6,
    )

    h = np.maximum(
        g["h_norm"]
        .to_numpy(
            np.float32
        ),
        1e-6,
    )

    score = (
        g["score"]
        .to_numpy(
            np.float32
        )
    )

    n = len(g)

    area = (
        w * h
    )

    diag = np.sqrt(
        w * w
        +
        h * h
    )

    x0 = cx - w / 2.0
    y0 = cy - h / 2.0

    x1 = cx + w / 2.0
    y1 = cy + h / 2.0

    # --------------------------------------------------------
    # Pairwise center distance
    # --------------------------------------------------------

    dx = (
        cx[:, None]
        -
        cx[None, :]
    )

    dy = (
        cy[:, None]
        -
        cy[None, :]
    )

    center_dist = np.sqrt(
        dx * dx
        +
        dy * dy
    )

    # --------------------------------------------------------
    # Pairwise IoU
    #
    # row i against column j
    # --------------------------------------------------------

    inter_x0 = np.maximum(
        x0[:, None],
        x0[None, :],
    )

    inter_y0 = np.maximum(
        y0[:, None],
        y0[None, :],
    )

    inter_x1 = np.minimum(
        x1[:, None],
        x1[None, :],
    )

    inter_y1 = np.minimum(
        y1[:, None],
        y1[None, :],
    )

    inter_w = np.maximum(
        0.0,
        inter_x1 - inter_x0,
    )

    inter_h = np.maximum(
        0.0,
        inter_y1 - inter_y0,
    )

    inter = (
        inter_w
        *
        inter_h
    )

    union = (
        area[:, None]
        +
        area[None, :]
        -
        inter
    )

    iou = (
        inter
        /
        np.maximum(
            union,
            1e-8,
        )
    )

    # Remove self-relations.
    np.fill_diagonal(
        iou,
        0.0,
    )

    center_dist_no_self = (
        center_dist.copy()
    )

    np.fill_diagonal(
        center_dist_no_self,
        np.inf,
    )

    # --------------------------------------------------------
    # Is center of j inside box i?
    # --------------------------------------------------------

    center_j_inside_i = (
        (cx[None, :] >= x0[:, None])
        &
        (cx[None, :] <= x1[:, None])
        &
        (cy[None, :] >= y0[:, None])
        &
        (cy[None, :] <= y1[:, None])
    )

    np.fill_diagonal(
        center_j_inside_i,
        False,
    )

    # --------------------------------------------------------
    # Basic overlap features
    # --------------------------------------------------------

    max_iou = (
        iou.max(
            axis=1
        )
        if n > 1
        else np.zeros(
            n,
            dtype=np.float32,
        )
    )

    sum_iou = (
        iou.sum(
            axis=1
        )
    )

    positive_iou = (
        iou > 0
    )

    positive_count = (
        positive_iou.sum(
            axis=1
        )
    )

    mean_iou_positive = (
        sum_iou
        /
        np.maximum(
            positive_count,
            1,
        )
    )

    overlap_iou05 = (
        (iou >= 0.05)
        .sum(axis=1)
    )

    overlap_iou10 = (
        (iou >= 0.10)
        .sum(axis=1)
    )

    overlap_iou20 = (
        (iou >= 0.20)
        .sum(axis=1)
    )

    overlap_iou30 = (
        (iou >= 0.30)
        .sum(axis=1)
    )

    overlap_iou50 = (
        (iou >= 0.50)
        .sum(axis=1)
    )

    # --------------------------------------------------------
    # Nearest-neighbor distances
    # --------------------------------------------------------

    if n > 1:

        nearest = (
            center_dist_no_self
            .min(
                axis=1
            )
        )

    else:

        nearest = np.ones(
            n,
            dtype=np.float32,
        )

    nearest_norm_box = (
        nearest
        /
        np.maximum(
            diag,
            1e-6,
        )
    )

    # --------------------------------------------------------
    # Containment structure
    # --------------------------------------------------------

    other_centers_inside = (
        center_j_inside_i
        .sum(
            axis=1
        )
    )

    smaller = (
        area[None, :]
        <
        area[:, None]
    )

    much_smaller = (
        area[None, :]
        <
        0.5
        *
        area[:, None]
    )

    higher_score = (
        score[None, :]
        >
        score[:, None]
    )

    smaller_centers_inside = (
        (
            center_j_inside_i
            &
            smaller
        )
        .sum(
            axis=1
        )
    )

    much_smaller_centers_inside = (
        (
            center_j_inside_i
            &
            much_smaller
        )
        .sum(
            axis=1
        )
    )

    higher_score_centers_inside = (
        (
            center_j_inside_i
            &
            higher_score
        )
        .sum(
            axis=1
        )
    )

    # center i inside box j:
    center_i_inside_j = (
        center_j_inside_i.T
    )

    larger = (
        area[None, :]
        >
        area[:, None]
    )

    much_larger = (
        area[None, :]
        >
        2.0
        *
        area[:, None]
    )

    center_inside_larger = (
        (
            center_i_inside_j
            &
            larger
        )
        .sum(
            axis=1
        )
    )

    center_inside_much_larger = (
        (
            center_i_inside_j
            &
            much_larger
        )
        .sum(
            axis=1
        )
    )

    # --------------------------------------------------------
    # Local neighborhood
    #
    # A local neighbor is within 2 proposal diagonals
    # of the current proposal center.
    # --------------------------------------------------------

    local_radius = (
        2.0
        *
        diag[:, None]
    )

    local = (
        center_dist
        <=
        local_radius
    )

    np.fill_diagonal(
        local,
        False,
    )

    local_neighbor_count = (
        local.sum(
            axis=1
        )
    )

    local_higher_score_count = (
        (
            local
            &
            higher_score
        )
        .sum(
            axis=1
        )
    )

    area_to_local_median = np.ones(
        n,
        dtype=np.float32,
    )

    for i in range(n):

        local_idx = np.where(
            local[i]
        )[0]

        if len(local_idx) == 0:
            continue

        median_area = float(
            np.median(
                area[
                    local_idx
                ]
            )
        )

        if median_area > 1e-8:

            area_to_local_median[
                i
            ] = (
                area[i]
                /
                median_area
            )

    result = np.column_stack(
        [
            area,
            diag,

            max_iou,
            sum_iou,
            mean_iou_positive,

            overlap_iou05,
            overlap_iou10,
            overlap_iou20,
            overlap_iou30,
            overlap_iou50,

            nearest,
            nearest_norm_box,

            other_centers_inside,
            smaller_centers_inside,
            much_smaller_centers_inside,
            higher_score_centers_inside,

            center_inside_larger,
            center_inside_much_larger,

            local_neighbor_count,
            local_higher_score_count,

            area_to_local_median,
        ]
    ).astype(
        np.float32
    )

    return result


def build_relation_matrix(
    df,
):

    X = np.zeros(
        (
            len(df),
            len(
                RELATION_COLUMNS
            ),
        ),
        dtype=np.float32,
    )

    print()
    print(
        "Building inference-only "
        "neighborhood features..."
    )

    groups = list(
        df.groupby(
            "file_name",
            sort=False,
        )
    )

    for k, (_, g) in enumerate(
        groups
    ):

        idx = (
            g.index
            .to_numpy()
        )

        X[idx] = (
            relation_features_for_image(
                g
            )
        )

        if (
            (k + 1) % 500 == 0
            or
            k + 1 == len(groups)
        ):

            print(
                f"  images "
                f"{k + 1}/"
                f"{len(groups)}"
            )

    if not np.isfinite(
        X
    ).all():

        raise RuntimeError(
            "Non-finite relation features"
        )

    return X


# ============================================================
# TRAIN SAMPLING
# ============================================================

def make_task(
    df,
    embeddings,
    relations,
    positive_label,
    negative_label="ATOMIC",
):

    mask = (
        df[
            "instance_label"
        ]
        .isin(
            [
                positive_label,
                negative_label,
            ]
        )
        .to_numpy()
    )

    task_df = (
        df.loc[
            mask
        ]
        .copy()
        .reset_index(
            drop=True
        )
    )

    task_emb = (
        embeddings[
            mask
        ]
    )

    task_rel = (
        relations[
            mask
        ]
    )

    y = (
        (
            task_df[
                "instance_label"
            ]
            ==
            positive_label
        )
        .astype(
            np.int32
        )
        .to_numpy()
    )

    return (
        task_df,
        task_emb,
        task_rel,
        y,
    )


def sample_train_indices(
    y,
    neg_ratio,
    seed=42,
):

    rng = np.random.default_rng(
        seed
    )

    pos = np.where(
        y == 1
    )[0]

    neg = np.where(
        y == 0
    )[0]

    max_neg = int(
        len(pos)
        *
        neg_ratio
    )

    if len(neg) > max_neg:

        neg = rng.choice(
            neg,
            size=max_neg,
            replace=False,
        )

    idx = np.concatenate(
        [
            pos,
            neg,
        ]
    )

    rng.shuffle(
        idx
    )

    return idx


# ============================================================
# MODELS
# ============================================================

def make_logistic():

    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=700,
                    class_weight="balanced",
                    solver="lbfgs",
                ),
            ),
        ]
    )


def make_rf():

    return RandomForestClassifier(
        n_estimators=100,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


# ============================================================
# EVALUATE ONE TASK
# ============================================================

def evaluate_task(
    task_name,
    positive_label,
    train_df,
    train_emb,
    train_rel,
    val_df,
    val_emb,
    val_rel,
    neg_ratio,
):

    print()
    print("=" * 100)
    print(task_name)
    print("=" * 100)

    (
        tr_df,
        tr_hs,
        tr_relation,
        y_train,
    ) = make_task(
        train_df,
        train_emb,
        train_rel,
        positive_label,
    )

    (
        va_df,
        va_hs,
        va_relation,
        y_val,
    ) = make_task(
        val_df,
        val_emb,
        val_rel,
        positive_label,
    )

    train_idx = (
        sample_train_indices(
            y_train,
            neg_ratio=neg_ratio,
        )
    )

    print(
        "TRAIN full:",
        len(y_train),
        "| positives:",
        int(y_train.sum()),
        "| negatives:",
        int(
            (y_train == 0).sum()
        ),
    )

    print(
        "TRAIN sampled:",
        len(train_idx),
        "| positives:",
        int(
            y_train[
                train_idx
            ].sum()
        ),
        "| negatives:",
        int(
            (
                y_train[
                    train_idx
                ]
                ==
                0
            ).sum()
        ),
    )

    print(
        "VAL full:",
        len(y_val),
        "| positives:",
        int(y_val.sum()),
        "| negatives:",
        int(
            (y_val == 0).sum()
        ),
    )

    tr_score = (
        tr_df[
            ["score"]
        ]
        .to_numpy(
            np.float32
        )
    )

    va_score = (
        va_df[
            ["score"]
        ]
        .to_numpy(
            np.float32
        )
    )

    feature_sets = {
        "SCORE": (
            tr_score,
            va_score,
        ),

        "HS": (
            tr_hs,
            va_hs,
        ),

        "RELATION": (
            tr_relation,
            va_relation,
        ),

        "HS+RELATION": (
            np.concatenate(
                [
                    tr_hs,
                    tr_relation,
                ],
                axis=1,
            ),
            np.concatenate(
                [
                    va_hs,
                    va_relation,
                ],
                axis=1,
            ),
        ),

        "HS+RELATION+SCORE": (
            np.concatenate(
                [
                    tr_hs,
                    tr_relation,
                    tr_score,
                ],
                axis=1,
            ),
            np.concatenate(
                [
                    va_hs,
                    va_relation,
                    va_score,
                ],
                axis=1,
            ),
        ),
    }

    rows = []
    pred_rows = []

    for model_name in [
        "Logistic",
        "RandomForest",
    ]:

        for feature_name, (
            X_train,
            X_val,
        ) in feature_sets.items():

            print(
                f"  {model_name:12s} "
                f"{feature_name:20s}",
                flush=True,
            )

            if model_name == "Logistic":

                model = (
                    make_logistic()
                )

            else:

                model = (
                    make_rf()
                )

            model.fit(
                X_train[
                    train_idx
                ],
                y_train[
                    train_idx
                ],
            )

            prob = (
                model.predict_proba(
                    X_val
                )[:, 1]
            )

            auc = roc_auc_score(
                y_val,
                prob,
            )

            ap = average_precision_score(
                y_val,
                prob,
            )

            rows.append(
                {
                    "task":
                        task_name,

                    "model":
                        model_name,

                    "features":
                        feature_name,

                    "ROC_AUC":
                        auc,

                    "AP":
                        ap,

                    "train_positive":
                        int(
                            y_train.sum()
                        ),

                    "train_negative":
                        int(
                            (
                                y_train
                                ==
                                0
                            ).sum()
                        ),

                    "train_sampled":
                        len(
                            train_idx
                        ),

                    "val_positive":
                        int(
                            y_val.sum()
                        ),

                    "val_negative":
                        int(
                            (
                                y_val
                                ==
                                0
                            ).sum()
                        ),
                }
            )

            for i in range(
                len(va_df)
            ):

                pred_rows.append(
                    {
                        "task":
                            task_name,

                        "model":
                            model_name,

                        "features":
                            feature_name,

                        "file_name":
                            va_df.iloc[
                                i
                            ][
                                "file_name"
                            ],

                        "query":
                            va_df.iloc[
                                i
                            ][
                                "query"
                            ],

                        "instance_label":
                            va_df.iloc[
                                i
                            ][
                                "instance_label"
                            ],

                        "y_true":
                            int(
                                y_val[i]
                            ),

                        "prob":
                            float(
                                prob[i]
                            ),
                    }
                )

    result = (
        pd.DataFrame(
            rows
        )
        .sort_values(
            [
                "ROC_AUC",
                "AP",
            ],
            ascending=False,
        )
    )

    print()
    print(
        result[
            [
                "task",
                "model",
                "features",
                "ROC_AUC",
                "AP",
            ]
        ]
        .to_string(
            index=False
        )
    )

    return (
        result,
        pd.DataFrame(
            pred_rows
        ),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=5.0,
        help=(
            "Maximum number of sampled "
            "ATOMIC train negatives per positive. "
            "VAL is never sampled."
        ),
    )

    args = parser.parse_args()

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "OFFICIAL FSC147 TRAIN -> VAL "
        "INSTANCE-REASONING PROBE"
    )
    print("=" * 100)

    train_df, train_emb = (
        load_split(
            "train"
        )
    )

    val_df, val_emb = (
        load_split(
            "val"
        )
    )

    # --------------------------------------------------------
    # Verify class-disjoint protocol
    # --------------------------------------------------------

    train_classes = set(
        train_df[
            "query"
        ]
    )

    val_classes = set(
        val_df[
            "query"
        ]
    )

    overlap = (
        train_classes
        &
        val_classes
    )

    print()
    print(
        "TRAIN classes:",
        len(train_classes),
    )

    print(
        "VAL classes:",
        len(val_classes),
    )

    print(
        "Class overlap:",
        len(overlap),
    )

    if overlap:
        raise RuntimeError(
            f"TRAIN/VAL class leakage: "
            f"{sorted(overlap)}"
        )

    # --------------------------------------------------------
    # Relation features
    # --------------------------------------------------------

    train_relation = (
        build_relation_matrix(
            train_df
        )
    )

    val_relation = (
        build_relation_matrix(
            val_df
        )
    )

    np.save(
        os.path.join(
            OUT_DIR,
            "train_relation_features.npy",
        ),
        train_relation,
    )

    np.save(
        os.path.join(
            OUT_DIR,
            "val_relation_features.npy",
        ),
        val_relation,
    )

    pd.DataFrame(
        {
            "feature":
                RELATION_COLUMNS
        }
    ).to_csv(
        os.path.join(
            OUT_DIR,
            "relation_feature_names.csv",
        ),
        index=False,
    )

    # --------------------------------------------------------
    # Task 1: MERGED
    # --------------------------------------------------------

    merged_results, merged_pred = (
        evaluate_task(
            task_name=
                "MERGED vs ATOMIC",

            positive_label=
                "MERGED",

            train_df=
                train_df,

            train_emb=
                train_emb,

            train_rel=
                train_relation,

            val_df=
                val_df,

            val_emb=
                val_emb,

            val_rel=
                val_relation,

            neg_ratio=
                args.neg_ratio,
        )
    )

    # --------------------------------------------------------
    # Task 2: DUPLICATE
    # --------------------------------------------------------

    duplicate_results, duplicate_pred = (
        evaluate_task(
            task_name=
                "DUPLICATE vs ATOMIC",

            positive_label=
                "DUPLICATE",

            train_df=
                train_df,

            train_emb=
                train_emb,

            train_rel=
                train_relation,

            val_df=
                val_df,

            val_emb=
                val_emb,

            val_rel=
                val_relation,

            neg_ratio=
                args.neg_ratio,
        )
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    results = pd.concat(
        [
            merged_results,
            duplicate_results,
        ],
        ignore_index=True,
    )

    predictions = pd.concat(
        [
            merged_pred,
            duplicate_pred,
        ],
        ignore_index=True,
    )

    result_path = os.path.join(
        OUT_DIR,
        "train_to_val_feature_comparison.csv",
    )

    pred_path = os.path.join(
        OUT_DIR,
        "train_to_val_predictions.csv",
    )

    results.to_csv(
        result_path,
        index=False,
    )

    predictions.to_csv(
        pred_path,
        index=False,
    )

    print()
    print("=" * 100)
    print("FINAL TRAIN -> VAL RESULTS")
    print("=" * 100)

    print(
        results[
            [
                "task",
                "model",
                "features",
                "ROC_AUC",
                "AP",
            ]
        ]
        .sort_values(
            [
                "task",
                "ROC_AUC",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .to_string(
            index=False
        )
    )

    print()
    print("Saved:")
    print(result_path)
    print(pred_path)

    print()
    print("TEST split was not accessed.")
    print("DONE")


if __name__ == "__main__":
    main()
