#!/usr/bin/env python3

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


FEATURES = [
    "max_pos_content",
    "top5_pos_content",
    "top10_pos_content",
    "max_margin_content",
    "top5_margin_content",
]

SINGLE_FEATURE = "top5_margin_content"


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return float(
        np.sqrt(
            np.mean(
                (y_true - y_pred) ** 2
            )
        )
    )


def find_best_threshold(
    y_true,
    score,
):
    """
    Threshold selected ONLY on training fold.

    Objective:
    maximize balanced accuracy.

    Balanced accuracy gives equal importance to:
      - detecting PRESENT
      - rejecting ABSENT
    """

    y_true = np.asarray(y_true, dtype=int)
    score = np.asarray(score, dtype=float)

    unique_scores = np.unique(score)

    if len(unique_scores) > 400:
        thresholds = np.quantile(
            unique_scores,
            np.linspace(0.01, 0.99, 300),
        )
    else:
        thresholds = unique_scores

    # Add edge cases
    thresholds = np.unique(
        np.concatenate(
            [
                thresholds,
                [
                    score.min() - 1e-8,
                    score.max() + 1e-8,
                ],
            ]
        )
    )

    best_t = None
    best_bacc = -1.0

    for t in thresholds:

        pred = (
            score >= t
        ).astype(int)

        bacc = balanced_accuracy_score(
            y_true,
            pred,
        )

        if bacc > best_bacc:
            best_bacc = bacc
            best_t = float(t)

    return (
        best_t,
        best_bacc,
    )


def print_presence_metrics(
    name,
    y,
    score,
    pred,
):

    print()
    print("=" * 90)
    print(name)
    print("=" * 90)

    print(
        "ROC-AUC:",
        round(
            roc_auc_score(
                y,
                score,
            ),
            6,
        ),
    )

    print(
        "Average Precision:",
        round(
            average_precision_score(
                y,
                score,
            ),
            6,
        ),
    )

    print(
        "Accuracy:",
        round(
            accuracy_score(
                y,
                pred,
            ),
            6,
        ),
    )

    print(
        "Balanced Accuracy:",
        round(
            balanced_accuracy_score(
                y,
                pred,
            ),
            6,
        ),
    )

    print(
        "Precision:",
        round(
            precision_score(
                y,
                pred,
                zero_division=0,
            ),
            6,
        ),
    )

    print(
        "Recall / Present accuracy:",
        round(
            recall_score(
                y,
                pred,
                zero_division=0,
            ),
            6,
        ),
    )

    print(
        "F1:",
        round(
            f1_score(
                y,
                pred,
                zero_division=0,
            ),
            6,
        ),
    )

    neg_mask = (
        y == 0
    )

    pos_mask = (
        y == 1
    )

    specificity = float(
        (
            pred[
                neg_mask
            ] == 0
        ).mean()
    )

    false_negative_rate = float(
        (
            pred[
                pos_mask
            ] == 0
        ).mean()
    )

    print(
        "Absent rejection accuracy:",
        round(
            specificity,
            6,
        ),
    )

    print(
        "False-negative PRESENT rate:",
        round(
            false_negative_rate,
            6,
        ),
    )


def print_count_metrics(
    name,
    df,
    pred_col,
):

    gt = (
        df["gt_count"]
        .to_numpy(float)
    )

    pred = (
        df[pred_col]
        .to_numpy(float)
    )

    abs_err = np.abs(
        pred - gt
    )

    pos = (
        df["gt_presence"]
        .to_numpy(int)
        == 1
    )

    neg = ~pos

    print()
    print("=" * 90)
    print(name)
    print("=" * 90)

    print(
        "Overall MAE:",
        round(
            float(
                abs_err.mean()
            ),
            6,
        ),
    )

    print(
        "Overall RMSE:",
        round(
            rmse(
                gt,
                pred,
            ),
            6,
        ),
    )

    print()
    print("POSITIVE ONLY")

    print(
        "MAE:",
        round(
            float(
                abs_err[
                    pos
                ].mean()
            ),
            6,
        ),
    )

    print(
        "RMSE:",
        round(
            rmse(
                gt[pos],
                pred[pos],
            ),
            6,
        ),
    )

    print()
    print("ABSENT ONLY")

    print(
        "Mean false count:",
        round(
            float(
                pred[
                    neg
                ].mean()
            ),
            6,
        ),
    )

    print(
        "Zero-count accuracy:",
        round(
            float(
                (
                    pred[
                        neg
                    ] == 0
                ).mean()
            ),
            6,
        ),
    )

    print(
        "Total false objects:",
        int(
            pred[
                neg
            ].sum()
        ),
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--text_only",
        default=(
            "outputs/"
            "pecv_countgd_baseline/"
            "raw_semantic_audit/"
            "text_only/"
            "per_sample_presence.csv"
        ),
    )

    parser.add_argument(
        "--pecv",
        default=(
            "outputs/"
            "pecv_countgd_baseline/"
            "raw_semantic_audit/"
            "pecv/"
            "per_sample_presence.csv"
        ),
    )

    parser.add_argument(
        "--out",
        default=(
            "outputs/"
            "pecv_countgd_baseline/"
            "internal_presence_oof"
        ),
    )

    args = parser.parse_args()

    out_dir = Path(
        args.out
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LOAD PRESENCE FEATURES
    #
    # IMPORTANT:
    # Presence features come from TEXT-ONLY protocol.
    #
    # Why?
    # Positive and negative samples must use the same
    # input protocol for a fair presence test.
    # ========================================================

    presence = pd.read_csv(
        args.text_only
    )

    count_df = pd.read_csv(
        args.pecv
    )

    keys = [
        "file_name",
        "query",
        "gt_presence",
    ]

    presence_cols = (
        keys
        +
        FEATURES
    )

    presence = presence[
        presence_cols
    ].copy()

    # ========================================================
    # CountGD++ counts come from PECV protocol:
    #
    # positive:
    #   3 FSC147 exemplars
    #
    # negative:
    #   no target exemplar
    #
    # This reproduces the current PECV counting pipeline.
    # ========================================================

    count_cols = [
        "file_name",
        "query",
        "gt_presence",
        "gt_count",
        "count_final_023",
        "count_final_040",
    ]

    count_df = count_df[
        count_cols
    ].copy()

    df = presence.merge(
        count_df,
        on=keys,
        how="inner",
        validate="one_to_one",
    )

    if len(df) != len(presence):

        raise RuntimeError(
            f"Merge mismatch: "
            f"{len(presence)} presence rows "
            f"vs {len(df)} merged rows."
        )

    print("=" * 100)
    print(
        "INTERNAL COUNTGD++ PRESENCE CALIBRATION"
    )
    print("=" * 100)

    print(
        "Samples:",
        len(df),
    )

    print(
        "Unique images:",
        df[
            "file_name"
        ].nunique(),
    )

    print(
        "Positive:",
        int(
            (
                df[
                    "gt_presence"
                ] == 1
            ).sum()
        ),
    )

    print(
        "Negative:",
        int(
            (
                df[
                    "gt_presence"
                ] == 0
            ).sum()
        ),
    )

    # ========================================================
    # OOF setup
    #
    # Group by FILE NAME:
    #
    # Positive and negative query for the same image
    # must stay in the same fold.
    # ========================================================

    y = (
        df[
            "gt_presence"
        ]
        .to_numpy(int)
    )

    groups = (
        df[
            "file_name"
        ]
        .to_numpy()
    )

    X = (
        df[
            FEATURES
        ]
        .to_numpy(float)
    )

    single_score = (
        df[
            SINGLE_FEATURE
        ]
        .to_numpy(float)
    )

    gkf = GroupKFold(
        n_splits=5
    )

    # Logistic calibration output
    oof_prob = np.zeros(
        len(df),
        dtype=float,
    )

    oof_pred = np.zeros(
        len(df),
        dtype=int,
    )

    # Simple single-feature gate
    oof_single_pred = np.zeros(
        len(df),
        dtype=int,
    )

    single_thresholds = []
    logistic_thresholds = []

    fold_ids = np.full(
        len(df),
        -1,
        dtype=int,
    )

    # ========================================================
    # OOF
    # ========================================================

    for fold, (
        train_idx,
        test_idx,
    ) in enumerate(
        gkf.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        print()
        print(
            "-" * 100
        )

        print(
            f"FOLD {fold}"
        )

        print(
            "Train:",
            len(train_idx),
            "| Test:",
            len(test_idx),
        )

        # ----------------------------------------------------
        # A) Simple top-5 margin threshold
        # ----------------------------------------------------

        simple_t, simple_train_bacc = (
            find_best_threshold(
                y[
                    train_idx
                ],
                single_score[
                    train_idx
                ],
            )
        )

        oof_single_pred[
            test_idx
        ] = (
            single_score[
                test_idx
            ]
            >= simple_t
        ).astype(int)

        single_thresholds.append(
            simple_t
        )

        # ----------------------------------------------------
        # B) Logistic calibration head
        # ----------------------------------------------------

        model = Pipeline(
            [
                (
                    "scaler",
                    StandardScaler(),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        random_state=42,
                    ),
                ),
            ]
        )

        model.fit(
            X[
                train_idx
            ],
            y[
                train_idx
            ],
        )

        train_prob = (
            model.predict_proba(
                X[
                    train_idx
                ]
            )[:, 1]
        )

        test_prob = (
            model.predict_proba(
                X[
                    test_idx
                ]
            )[:, 1]
        )

        # Threshold chosen only using TRAIN predictions.
        logistic_t, logistic_train_bacc = (
            find_best_threshold(
                y[
                    train_idx
                ],
                train_prob,
            )
        )

        oof_prob[
            test_idx
        ] = test_prob

        oof_pred[
            test_idx
        ] = (
            test_prob
            >= logistic_t
        ).astype(int)

        logistic_thresholds.append(
            logistic_t
        )

        fold_ids[
            test_idx
        ] = fold

        print(
            "Simple threshold:",
            round(
                simple_t,
                6,
            ),
            "| train BAcc:",
            round(
                simple_train_bacc,
                4,
            ),
        )

        print(
            "Logistic threshold:",
            round(
                logistic_t,
                6,
            ),
            "| train BAcc:",
            round(
                logistic_train_bacc,
                4,
            ),
        )

    # ========================================================
    # Presence results
    # ========================================================

    print_presence_metrics(
        "SIMPLE OOF GATE — top5_margin_content",
        y,
        single_score,
        oof_single_pred,
    )

    print_presence_metrics(
        "LOGISTIC OOF CALIBRATION HEAD",
        y,
        oof_prob,
        oof_pred,
    )

    # ========================================================
    # Integrate gate with CountGD++ counting
    #
    # Gate only decides:
    #
    # absent  -> count 0
    # present -> preserve CountGD++ count
    #
    # So it does NOT directly modify positive counting.
    # ========================================================

    df[
        "fold"
    ] = fold_ids

    df[
        "single_presence_pred"
    ] = oof_single_pred

    df[
        "logistic_presence_probability"
    ] = oof_prob

    df[
        "logistic_presence_pred"
    ] = oof_pred

    # CountGD++ diagnostic threshold 0.40
    df[
        "raw_count_040"
    ] = (
        df[
            "count_final_040"
        ].astype(int)
    )

    df[
        "single_gated_count_040"
    ] = np.where(
        df[
            "single_presence_pred"
        ] == 1,
        df[
            "raw_count_040"
        ],
        0,
    )

    df[
        "logistic_gated_count_040"
    ] = np.where(
        df[
            "logistic_presence_pred"
        ] == 1,
        df[
            "raw_count_040"
        ],
        0,
    )

    # ========================================================
    # Count metrics
    # ========================================================

    print_count_metrics(
        "RAW COUNTGD++ @0.40",
        df,
        "raw_count_040",
    )

    print_count_metrics(
        "SIMPLE INTERNAL GATE + COUNTGD++ @0.40",
        df,
        "single_gated_count_040",
    )

    print_count_metrics(
        "LOGISTIC INTERNAL GATE + COUNTGD++ @0.40",
        df,
        "logistic_gated_count_040",
    )

    # ========================================================
    # Important false-negative cases
    # ========================================================

    fn = df[
        (
            df[
                "gt_presence"
            ] == 1
        )
        &
        (
            df[
                "logistic_presence_pred"
            ] == 0
        )
    ].copy()

    print()
    print("=" * 100)
    print(
        "FALSE-NEGATIVE POSITIVE IMAGES "
        "— LOGISTIC GATE"
    )
    print("=" * 100)

    if len(fn) == 0:

        print(
            "None."
        )

    else:

        fn[
            "lost_count_error"
        ] = (
            fn[
                "gt_count"
            ]
            .abs()
        )

        cols = [
            "file_name",
            "query",
            "gt_count",
            "raw_count_040",
            "logistic_presence_probability",
            "fold",
        ]

        print(
            fn[
                cols
            ]
            .sort_values(
                "gt_count",
                ascending=False,
            )
            .to_string(
                index=False
            )
        )

    # ========================================================
    # Save
    # ========================================================

    out_csv = (
        out_dir
        /
        "oof_internal_presence_results.csv"
    )

    df.to_csv(
        out_csv,
        index=False,
    )

    thresholds_df = pd.DataFrame(
        {
            "fold":
                np.arange(
                    1,
                    len(
                        single_thresholds
                    ) + 1,
                ),

            "single_threshold":
                single_thresholds,

            "logistic_threshold":
                logistic_thresholds,
        }
    )

    threshold_csv = (
        out_dir
        /
        "fold_thresholds.csv"
    )

    thresholds_df.to_csv(
        threshold_csv,
        index=False,
    )

    print()
    print("=" * 100)
    print("THRESHOLDS")
    print("=" * 100)

    print(
        thresholds_df.to_string(
            index=False
        )
    )

    print()
    print(
        "Simple threshold mean:",
        round(
            float(
                np.mean(
                    single_thresholds
                )
            ),
            6,
        ),
    )

    print(
        "Logistic threshold mean:",
        round(
            float(
                np.mean(
                    logistic_thresholds
                )
            ),
            6,
        ),
    )

    print()
    print("=" * 100)
    print("OUTPUT")
    print("=" * 100)

    print(
        out_csv
    )

    print(
        threshold_csv
    )

    print()
    print("DONE")


if __name__ == "__main__":
    main()
