#!/usr/bin/env python3

import os
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


META_PATH = (
    "outputs/pecv_countgd_baseline/"
    "decoder_embedding_audit/pecv/"
    "decoder_embedding_metadata.csv"
)

EMB_PATH = (
    "outputs/pecv_countgd_baseline/"
    "decoder_embedding_audit/pecv/"
    "decoder_embeddings.npy"
)

GRAPH_PATH = (
    "outputs/pecv_countgd_baseline/"
    "proposal_graph_audit/"
    "proposal_graph_features.csv"
)

OUT_DIR = (
    "outputs/pecv_countgd_baseline/"
    "hs_relation_oof"
)


# ============================================================
# IMPORTANT:
#
# Only inference-available structural features.
#
# DO NOT use:
#   inside_gt_count
#   inside_gt_indices
#   assigned_gt_index
#   center_distance_to_gt_px
#   status
#
# because those use ground truth.
# ============================================================

RELATION_FEATURES = [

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


def match_decoder_to_graph(meta, graph):

    # Graph audit contains positive samples @0.40.
    dec = meta[
        (meta["gt_presence"] == 1)
        &
        (meta["pos_official_score"] > 0.40)
    ].copy()

    rows = []

    for (file_name, query), bg in graph.groupby(
        ["file_name", "query"],
        sort=False,
    ):

        ag = dec[
            (dec["file_name"] == file_name)
            &
            (dec["query"] == query)
        ].copy()

        if len(ag) != len(bg):

            raise RuntimeError(
                f"Count mismatch: "
                f"{file_name} / {query}: "
                f"decoder={len(ag)}, graph={len(bg)}"
            )

        a_scores = (
            ag["pos_official_score"]
            .to_numpy(float)
        )

        b_scores = (
            bg["score"]
            .to_numpy(float)
        )

        cost = np.abs(
            a_scores[:, None]
            -
            b_scores[None, :]
        )

        ia, ib = linear_sum_assignment(
            cost
        )

        for x, y in zip(ia, ib):

            ar = ag.iloc[x]
            br = bg.iloc[y]

            diff = abs(
                float(ar["pos_official_score"])
                -
                float(br["score"])
            )

            if diff > 1e-6:

                raise RuntimeError(
                    f"Score mismatch "
                    f"{file_name} / {query}: "
                    f"{diff}"
                )

            row = br.to_dict()

            row[
                "embedding_index"
            ] = int(
                ar["embedding_index"]
            )

            row[
                "decoder_query_index"
            ] = int(
                ar["query_index"]
            )

            row[
                "decoder_score"
            ] = float(
                ar["pos_content_score"]
            )

            rows.append(row)

    merged = pd.DataFrame(rows)

    if len(merged) != len(graph):

        raise RuntimeError(
            f"Final mapping mismatch: "
            f"{len(merged)} vs {len(graph)}"
        )

    return merged


def make_linear_model():

    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    C=1.0,
                    random_state=42,
                ),
            ),
        ]
    )


def make_rf_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def oof_predict(
    X,
    y,
    groups,
    model_type,
):

    X = np.asarray(
        X,
        dtype=np.float32,
    )

    y = np.asarray(
        y,
        dtype=int,
    )

    groups = np.asarray(
        groups,
    )

    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    prob = np.zeros(
        len(y),
        dtype=float,
    )

    fold_ids = np.full(
        len(y),
        -1,
        dtype=int,
    )

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        splitter.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        if model_type == "linear":

            model = (
                make_linear_model()
            )

        elif model_type == "rf":

            model = (
                make_rf_model()
            )

        else:

            raise ValueError(
                model_type
            )

        model.fit(
            X[train_idx],
            y[train_idx],
        )

        prob[test_idx] = (
            model.predict_proba(
                X[test_idx]
            )[:, 1]
        )

        fold_ids[
            test_idx
        ] = fold

    auc = roc_auc_score(
        y,
        prob,
    )

    ap = average_precision_score(
        y,
        prob,
    )

    return (
        prob,
        auc,
        ap,
        fold_ids,
    )


def evaluate_task(
    name,
    df,
    embeddings,
    positive_status,
):

    # --------------------------------------------------------
    # Same exact comparison population:
    #
    # MATCH vs error type
    # --------------------------------------------------------

    sub = df[
        df["status"].isin(
            [
                "MATCH",
                positive_status,
            ]
        )
    ].copy()

    sub["label"] = (
        sub["status"]
        ==
        positive_status
    ).astype(int)

    y = (
        sub["label"]
        .to_numpy(int)
    )

    groups = (
        sub["file_name"]
        .to_numpy()
    )

    emb_indices = (
        sub[
            "embedding_index"
        ]
        .to_numpy(int)
    )

    H = embeddings[
        emb_indices
    ].astype(
        np.float32
    )

    score = (
        sub["score"]
        .to_numpy(
            dtype=np.float32
        )[:, None]
    )

    R = (
        sub[
            RELATION_FEATURES
        ]
        .replace(
            [np.inf, -np.inf],
            np.nan,
        )
        .fillna(0.0)
        .to_numpy(
            dtype=np.float32
        )
    )

    feature_sets = {

        "SCORE":
            score,

        "HS":
            H,

        "RELATION":
            R,

        "HS+RELATION":
            np.concatenate(
                [
                    H,
                    R,
                ],
                axis=1,
            ),

        "HS+RELATION+SCORE":
            np.concatenate(
                [
                    H,
                    R,
                    score,
                ],
                axis=1,
            ),
    }

    print()
    print("=" * 100)
    print(name)
    print("=" * 100)

    print(
        "Rows:",
        len(sub),
    )

    print(
        "MATCH:",
        int(
            (
                sub["status"]
                ==
                "MATCH"
            ).sum()
        ),
    )

    print(
        positive_status + ":",
        int(
            (
                sub["status"]
                ==
                positive_status
            ).sum()
        ),
    )

    print(
        "Unique images:",
        sub[
            "file_name"
        ].nunique(),
    )

    results = []

    saved_probs = (
        sub[
            [
                "index",
                "file_name",
                "query",
                "status",
                "embedding_index",
            ]
        ]
        .copy()
    )

    # --------------------------------------------------------
    # Linear probe
    # --------------------------------------------------------

    for feature_name, X in (
        feature_sets.items()
    ):

        prob, auc, ap, folds = (
            oof_predict(
                X,
                y,
                groups,
                "linear",
            )
        )

        results.append(
            {
                "task":
                    name,

                "model":
                    "Logistic",

                "features":
                    feature_name,

                "ROC_AUC":
                    auc,

                "AP":
                    ap,
            }
        )

        saved_probs[
            "linear_"
            +
            feature_name
            .lower()
            .replace("+", "_")
        ] = prob

        saved_probs[
            "fold"
        ] = folds

    # --------------------------------------------------------
    # Nonlinear probe
    #
    # Useful because structural relations need not combine
    # linearly.
    # --------------------------------------------------------

    for feature_name, X in (
        feature_sets.items()
    ):

        prob, auc, ap, _ = (
            oof_predict(
                X,
                y,
                groups,
                "rf",
            )
        )

        results.append(
            {
                "task":
                    name,

                "model":
                    "RandomForest",

                "features":
                    feature_name,

                "ROC_AUC":
                    auc,

                "AP":
                    ap,
            }
        )

        saved_probs[
            "rf_"
            +
            feature_name
            .lower()
            .replace("+", "_")
        ] = prob

    result_df = (
        pd.DataFrame(
            results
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
        result_df.to_string(
            index=False,
        )
    )

    return (
        result_df,
        saved_probs,
    )


def main():

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "COUNTGD++ HS + RELATIONAL "
        "INSTANCE REASONING AUDIT"
    )
    print("=" * 100)

    meta = pd.read_csv(
        META_PATH
    )

    graph = pd.read_csv(
        GRAPH_PATH
    )

    embeddings = np.load(
        EMB_PATH
    )

    print(
        "Decoder metadata:",
        meta.shape,
    )

    print(
        "Embeddings:",
        embeddings.shape,
    )

    print(
        "Graph:",
        graph.shape,
    )

    # ========================================================
    # MATCH
    # ========================================================

    merged = (
        match_decoder_to_graph(
            meta,
            graph,
        )
    )

    print()
    print(
        "Mapped proposals:",
        len(merged),
    )

    print(
        "Statuses:"
    )

    print(
        merged[
            "status"
        ]
        .value_counts()
        .to_string()
    )

    mapping_path = os.path.join(
        OUT_DIR,
        "decoder_graph_mapping.csv",
    )

    merged.to_csv(
        mapping_path,
        index=False,
    )

    # ========================================================
    # TASK 1: MERGED
    # ========================================================

    merged_results, merged_probs = (
        evaluate_task(
            name="MERGED vs MATCH",
            df=merged,
            embeddings=embeddings,
            positive_status="MERGED_BOX",
        )
    )

    # ========================================================
    # TASK 2: DUPLICATE
    # ========================================================

    duplicate_results, duplicate_probs = (
        evaluate_task(
            name="DUPLICATE vs MATCH",
            df=merged,
            embeddings=embeddings,
            positive_status="DUPLICATE_BOX",
        )
    )

    # ========================================================
    # SAVE
    # ========================================================

    all_results = pd.concat(
        [
            merged_results,
            duplicate_results,
        ],
        ignore_index=True,
    )

    result_path = os.path.join(
        OUT_DIR,
        "feature_comparison.csv",
    )

    all_results.to_csv(
        result_path,
        index=False,
    )

    merged_probs.to_csv(
        os.path.join(
            OUT_DIR,
            "merged_oof_predictions.csv",
        ),
        index=False,
    )

    duplicate_probs.to_csv(
        os.path.join(
            OUT_DIR,
            "duplicate_oof_predictions.csv",
        ),
        index=False,
    )

    print()
    print("=" * 100)
    print("SUMMARY")
    print("=" * 100)

    for task in [
        "MERGED vs MATCH",
        "DUPLICATE vs MATCH",
    ]:

        print()
        print(task)

        t = all_results[
            all_results["task"] == task
        ].sort_values(
            "ROC_AUC",
            ascending=False,
        )

        print(
            t.to_string(
                index=False,
            )
        )

    print()
    print("=" * 100)
    print("OUTPUTS")
    print("=" * 100)

    print(mapping_path)
    print(result_path)

    print()
    print("DONE")


if __name__ == "__main__":
    main()
