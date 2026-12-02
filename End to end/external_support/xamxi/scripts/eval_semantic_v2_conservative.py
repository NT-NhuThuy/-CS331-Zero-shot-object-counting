#!/usr/bin/env python3

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(".")

TRAIN_QUERY = (
    ROOT /
    "generated/query_semantic_v2/clip/"
    "train_queries_clip.csv"
)

VAL_QUERY_PRED = (
    ROOT /
    "generated/query_semantic_v2/train_val_probe/"
    "val_query_predictions.csv"
)

VAL_PAIRS = (
    ROOT /
    "generated/query_semantic_v2/val_pairs.csv"
)

VAL_SUMMARY = (
    ROOT /
    "generated/query_semantic_v2/countgd_text_only/"
    "val_pair_summary.csv"
)

MODEL_PATH = (
    ROOT /
    "generated/query_semantic_v2/train_val_probe/"
    "SCORE_CLIP_model.joblib"
)

OUT = (
    ROOT /
    "generated/query_semantic_v2/train_val_probe/"
    "conservative_semantic_results.csv"
)


def rmse(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return float(
        np.sqrt(
            np.mean((y - p) ** 2)
        )
    )


def metrics(pairs, col):

    gt = pairs["gt_count"].to_numpy(float)
    pred = pairs[col].to_numpy(float)

    positive = (
        pairs["semantic_label_proxy"]
        .to_numpy(int)
        == 1
    )

    negative = ~positive

    return {
        "method": col,

        "positive_mae":
            float(
                np.abs(
                    pred[positive]
                    -
                    gt[positive]
                ).mean()
            ),

        "positive_rmse":
            rmse(
                gt[positive],
                pred[positive],
            ),

        "positive_signed_error":
            float(
                (
                    pred[positive]
                    -
                    gt[positive]
                ).mean()
            ),

        "constructed_negative_mean_mass":
            float(
                pred[negative].mean()
            ),

        "constructed_negative_zero_rate":
            float(
                (
                    pred[negative] == 0
                ).mean()
            ),
    }


def threshold_for_recall(
    positive_prob,
    target_recall,
):
    """
    Smallest threshold that retains approximately
    target_recall fraction of TRAIN positive queries.

    keep iff p >= threshold
    """

    positive_prob = np.sort(
        np.asarray(
            positive_prob,
            dtype=float,
        )
    )

    q = max(
        0.0,
        1.0 - target_recall,
    )

    return float(
        np.quantile(
            positive_prob,
            q,
            method="lower",
        )
    )


def main():

    pack = joblib.load(
        MODEL_PATH
    )

    model = pack["model"]

    columns = pack[
        "feature_columns"
    ]

    print("=" * 100)
    print(
        "SEMANTIC V2 — CONSERVATIVE "
        "TRAIN-ONLY OPERATING POINT"
    )
    print("=" * 100)

    print(
        "Features:",
        columns,
    )

    print(
        "TEST split was NOT accessed."
    )

    # ---------------------------------------------------------
    # TRAIN probabilities
    # ---------------------------------------------------------

    train = pd.read_csv(
        TRAIN_QUERY
    )

    clean_train = (
        train[
            train["semantic_label"]
            .isin([0, 1])
        ]
        .copy()
    )

    X_train = (
        clean_train[
            columns
        ]
        .to_numpy(float)
    )

    train_prob = (
        model.predict_proba(
            X_train
        )[:, 1]
    )

    pos_train_prob = (
        train_prob[
            clean_train[
                "semantic_label"
            ].to_numpy(int)
            == 1
        ]
    )

    # Primary operating point:
    # retain 99% TRAIN positives.
    primary_recall = 0.99

    threshold = (
        threshold_for_recall(
            pos_train_prob,
            primary_recall,
        )
    )

    actual_train_recall = float(
        (
            pos_train_prob
            >= threshold
        ).mean()
    )

    print()
    print(
        "Primary TRAIN target recall:",
        primary_recall,
    )

    print(
        "Frozen threshold:",
        threshold,
    )

    print(
        "Actual TRAIN target recall:",
        actual_train_recall,
    )

    # ---------------------------------------------------------
    # VAL all retained queries
    # ---------------------------------------------------------

    val = pd.read_csv(
        VAL_QUERY_PRED
    )

    # Recompute from frozen model to avoid relying
    # on any previous probability column.
    X_val = (
        val[
            columns
        ]
        .to_numpy(float)
    )

    prob = (
        model.predict_proba(
            X_val
        )[:, 1]
    )

    # Conservative hard gate.
    hard = (
        prob >= threshold
    ).astype(np.float32)

    # Conservative soft attenuation.
    # p >= threshold => untouched
    # p < threshold  => smoothly reduced
    soft = np.minimum(
        1.0,
        prob /
        max(threshold, 1e-8),
    ).astype(np.float32)

    val[
        "CONS_HARD"
    ] = hard

    val[
        "CONS_SOFT"
    ] = soft

    # ---------------------------------------------------------
    # VAL query-level diagnostic
    # ---------------------------------------------------------

    clean = (
        val["semantic_label"]
        .isin([0, 1])
    )

    y = (
        val.loc[
            clean,
            "semantic_label",
        ]
        .to_numpy(int)
    )

    p = prob[clean.to_numpy()]

    pred = (
        p >= threshold
    ).astype(int)

    target_recall = float(
        pred[y == 1].mean()
    )

    neg_rejection = float(
        (
            pred[y == 0]
            == 0
        ).mean()
    )

    print()
    print(
        "VAL target recall:",
        target_recall,
    )

    print(
        "VAL constructed-negative rejection:",
        neg_rejection,
    )

    # ---------------------------------------------------------
    # Pair-level counting
    # ---------------------------------------------------------

    pairs = pd.read_csv(
        VAL_PAIRS
    ).reset_index(drop=True)

    pairs["pair_id"] = [
        f"val_{i:06d}"
        for i in range(len(pairs))
    ]

    summary = pd.read_csv(
        VAL_SUMMARY
    )

    pairs = pairs.merge(
        summary[
            [
                "pair_id",
                "retained_queries",
            ]
        ],
        on="pair_id",
        how="left",
        validate="one_to_one",
    )

    pairs["RAW"] = (
        pairs[
            "retained_queries"
        ]
        .fillna(0)
        .astype(float)
    )

    for col in [
        "CONS_HARD",
        "CONS_SOFT",
    ]:

        agg = (
            val.groupby(
                "pair_id"
            )[col]
            .sum()
            .reset_index()
        )

        pairs = pairs.merge(
            agg,
            on="pair_id",
            how="left",
        )

        pairs[col] = (
            pairs[col]
            .fillna(0.0)
        )

    results = pd.DataFrame([
        metrics(
            pairs,
            "RAW",
        ),

        metrics(
            pairs,
            "CONS_HARD",
        ),

        metrics(
            pairs,
            "CONS_SOFT",
        ),
    ])

    print()
    print("=" * 100)
    print(
        "CONSERVATIVE VAL COUNT IMPACT"
    )
    print("=" * 100)

    print(
        results.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}",
        )
    )

    results[
        "train_target_recall_constraint"
    ] = primary_recall

    results[
        "threshold_from_train"
    ] = threshold

    results[
        "val_query_target_recall"
    ] = target_recall

    results[
        "val_proxy_negative_rejection"
    ] = neg_rejection

    results.to_csv(
        OUT,
        index=False,
    )

    print()
    print(
        "Saved:",
        OUT,
    )

    print()
    print(
        "Threshold was selected from TRAIN "
        "positive queries only."
    )

    print(
        "VAL was not used for threshold tuning."
    )

    print(
        "Constructed negatives remain "
        "UNVERIFIED proxy negatives."
    )

    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
