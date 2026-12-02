#!/usr/bin/env python3

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
)


ROOT = Path(".")

CLIP_DIR = (
    ROOT /
    "generated/query_semantic_v2/clip"
)

PAIR_DIR = (
    ROOT /
    "generated/query_semantic_v2"
)

COUNTGD_DIR = (
    ROOT /
    "generated/query_semantic_v2/countgd_text_only"
)

OUT_DIR = (
    ROOT /
    "generated/query_semantic_v2/train_val_probe"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


TRAIN_QUERY = (
    CLIP_DIR /
    "train_queries_clip.csv"
)

VAL_QUERY = (
    CLIP_DIR /
    "val_queries_clip.csv"
)

VAL_PAIRS = (
    PAIR_DIR /
    "val_pairs.csv"
)

VAL_SUMMARY = (
    COUNTGD_DIR /
    "val_pair_summary.csv"
)


FEATURE_SETS = {
    "SCORE": [
        "pos_official_score",
    ],

    "CLIP": [
        "clip_target_similarity",
    ],

    "SCORE+CLIP": [
        "pos_official_score",
        "clip_target_similarity",
    ],
}


def choose_train_threshold(
    y,
    prob,
):
    """
    Threshold chosen on TRAIN only.

    Maximizes Youden's J:
        TPR - FPR

    Equivalent to maximizing
    balanced accuracy.
    """

    fpr, tpr, thresholds = (
        roc_curve(
            y,
            prob,
        )
    )

    j = (
        tpr
        -
        fpr
    )

    best = int(
        np.argmax(j)
    )

    threshold = float(
        thresholds[best]
    )

    return threshold


def query_metrics(
    y,
    prob,
    threshold,
):

    pred = (
        prob >= threshold
    ).astype(int)

    tn, fp, fn, tp = (
        confusion_matrix(
            y,
            pred,
            labels=[0, 1],
        )
        .ravel()
    )

    specificity = (
        tn /
        (tn + fp)
        if (tn + fp)
        else 0.0
    )

    return {
        "roc_auc":
            float(
                roc_auc_score(
                    y,
                    prob,
                )
            ),

        "average_precision":
            float(
                average_precision_score(
                    y,
                    prob,
                )
            ),

        "balanced_accuracy":
            float(
                balanced_accuracy_score(
                    y,
                    pred,
                )
            ),

        "precision":
            float(
                precision_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "target_recall":
            float(
                recall_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "constructed_negative_rejection":
            float(
                specificity
            ),

        "f1":
            float(
                f1_score(
                    y,
                    pred,
                    zero_division=0,
                )
            ),

        "threshold":
            float(
                threshold
            ),

        "tp":
            int(tp),

        "fp":
            int(fp),

        "tn":
            int(tn),

        "fn":
            int(fn),
    }


def rmse(
    y,
    pred,
):

    y = np.asarray(
        y,
        dtype=float,
    )

    pred = np.asarray(
        pred,
        dtype=float,
    )

    return float(
        np.sqrt(
            np.mean(
                (
                    y
                    -
                    pred
                ) ** 2
            )
        )
    )


def count_metrics(
    pairs,
    pred_col,
):

    gt = (
        pairs[
            "gt_count"
        ]
        .to_numpy(
            dtype=float
        )
    )

    pred = (
        pairs[
            pred_col
        ]
        .to_numpy(
            dtype=float
        )
    )

    positive = (
        pairs[
            "semantic_label_proxy"
        ]
        .to_numpy(int)
        == 1
    )

    constructed_negative = (
        ~positive
    )

    ae = np.abs(
        pred - gt
    )

    pos_gt = (
        gt[positive]
    )

    pos_pred = (
        pred[positive]
    )

    neg_pred = (
        pred[
            constructed_negative
        ]
    )

    return {
        "method":
            pred_col,

        # This mixes native positive GT with
        # constructed-negative proxy zero labels.
        # Therefore explicitly call it PROXY.
        "proxy_overall_mae":
            float(
                ae.mean()
            ),

        "proxy_overall_rmse":
            rmse(
                gt,
                pred,
            ),

        # Reliable FSC147 counting metric.
        "positive_mae":
            float(
                np.abs(
                    pos_pred
                    -
                    pos_gt
                ).mean()
            ),

        "positive_rmse":
            rmse(
                pos_gt,
                pos_pred,
            ),

        "positive_signed_error":
            float(
                (
                    pos_pred
                    -
                    pos_gt
                ).mean()
            ),

        # Do NOT call this verified absent false count.
        "constructed_negative_mean_mass":
            float(
                neg_pred.mean()
            ),

        "constructed_negative_zero_rate":
            float(
                (
                    neg_pred
                    == 0
                ).mean()
            ),

        "positive_zero_output_rate":
            float(
                (
                    pos_pred
                    == 0
                ).mean()
            ),
    }


def build_pair_balanced_weights(
    df,
):
    """
    Avoid a dense image/pair contributing hundreds
    of times more training weight than a sparse pair.
    """

    sizes = (
        df.groupby(
            "pair_id"
        )
        .size()
    )

    w = (
        df[
            "pair_id"
        ]
        .map(
            1.0 / sizes
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    # Normalize mean weight to 1.
    w = (
        w
        *
        (
            len(w)
            /
            w.sum()
        )
    )

    return w


def main():

    print("=" * 110)
    print(
        "SEMANTIC V2 — TRAIN 89 CLASSES -> "
        "VAL 29 UNSEEN CLASSES"
    )
    print("=" * 110)

    print(
        "VAL is evaluation-only."
    )

    print(
        "No feature selection or threshold "
        "tuning is performed on VAL."
    )

    print(
        "TEST split is NOT accessed."
    )

    print()

    train_all = pd.read_csv(
        TRAIN_QUERY
    )

    val_all = pd.read_csv(
        VAL_QUERY
    )

    # ---------------------------------------------------------
    # CLEAN QUERY SUPERVISION
    # ---------------------------------------------------------

    train = (
        train_all[
            train_all[
                "semantic_label"
            ].isin([0, 1])
        ]
        .copy()
        .reset_index(drop=True)
    )

    val = (
        val_all[
            val_all[
                "semantic_label"
            ].isin([0, 1])
        ]
        .copy()
        .reset_index(drop=True)
    )

    y_train = (
        train[
            "semantic_label"
        ]
        .to_numpy(int)
    )

    y_val = (
        val[
            "semantic_label"
        ]
        .to_numpy(int)
    )

    print(
        "TRAIN clean query rows:",
        len(train),
    )

    print(
        "  positive:",
        int(
            (y_train == 1).sum()
        ),
    )

    print(
        "  constructed negative:",
        int(
            (y_train == 0).sum()
        ),
    )

    print()

    print(
        "VAL clean query rows:",
        len(val),
    )

    print(
        "  positive:",
        int(
            (y_val == 1).sum()
        ),
    )

    print(
        "  constructed negative:",
        int(
            (y_val == 0).sum()
        ),
    )

    print()

    # ---------------------------------------------------------
    # Pair-balanced TRAIN weighting
    # ---------------------------------------------------------

    sample_weight = (
        build_pair_balanced_weights(
            train
        )
    )

    print(
        "Training weight mean:",
        float(
            sample_weight.mean()
        ),
    )

    print(
        "Training weight min/max:",
        float(
            sample_weight.min()
        ),
        "/",
        float(
            sample_weight.max()
        ),
    )

    print()

    query_results = []
    count_results = []

    # ---------------------------------------------------------
    # VAL PAIR TABLE
    # ---------------------------------------------------------

    val_pairs = pd.read_csv(
        VAL_PAIRS
    ).reset_index(
        drop=True
    )

    val_pairs[
        "pair_id"
    ] = [
        f"val_{i:06d}"
        for i
        in range(
            len(val_pairs)
        )
    ]

    val_summary = pd.read_csv(
        VAL_SUMMARY
    )

    pair_table = (
        val_pairs.merge(
            val_summary[
                [
                    "pair_id",
                    "retained_queries",
                ]
            ],
            on="pair_id",
            how="left",
            validate="one_to_one",
        )
    )

    if (
        pair_table[
            "retained_queries"
        ]
        .isna()
        .any()
    ):

        raise RuntimeError(
            "Missing VAL pair summaries."
        )

    pair_table[
        "RAW"
    ] = (
        pair_table[
            "retained_queries"
        ]
        .astype(float)
    )

    raw_count = (
        count_metrics(
            pair_table,
            "RAW",
        )
    )

    count_results.append(
        raw_count
    )

    # ---------------------------------------------------------
    # FIT EACH FEATURE SET ON TRAIN ONLY
    # ---------------------------------------------------------

    for name, columns in (
        FEATURE_SETS.items()
    ):

        print("=" * 110)
        print(name)
        print("=" * 110)

        X_train = (
            train[
                columns
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        X_val = (
            val[
                columns
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        # Also need ALL VAL rows at inference,
        # including UNCERTAIN_ZERO_POINT.
        X_val_all = (
            val_all[
                columns
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        model = Pipeline([
            (
                "scaler",
                StandardScaler(),
            ),

            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    max_iter=5000,
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ])

        # TRAIN ONLY.
        model.fit(
            X_train,
            y_train,
            clf__sample_weight=
                sample_weight,
        )

        train_prob = (
            model.predict_proba(
                X_train
            )[:, 1]
        )

        # Threshold frozen using TRAIN.
        threshold = (
            choose_train_threshold(
                y_train,
                train_prob,
            )
        )

        val_prob = (
            model.predict_proba(
                X_val
            )[:, 1]
        )

        train_m = (
            query_metrics(
                y_train,
                train_prob,
                threshold,
            )
        )

        val_m = (
            query_metrics(
                y_val,
                val_prob,
                threshold,
            )
        )

        row = {
            "feature_set":
                name,

            "threshold_from_train":
                threshold,
        }

        for k, v in (
            train_m.items()
        ):
            row[
                f"train_{k}"
            ] = v

        for k, v in (
            val_m.items()
        ):
            row[
                f"val_{k}"
            ] = v

        query_results.append(
            row
        )

        print(
            "TRAIN AUC       :",
            f"{train_m['roc_auc']:.6f}",
        )

        print(
            "TRAIN AP        :",
            f"{train_m['average_precision']:.6f}",
        )

        print(
            "Frozen threshold:",
            f"{threshold:.6f}",
        )

        print()

        print(
            "VAL AUC         :",
            f"{val_m['roc_auc']:.6f}",
        )

        print(
            "VAL AP          :",
            f"{val_m['average_precision']:.6f}",
        )

        print(
            "VAL BalancedAcc :",
            f"{val_m['balanced_accuracy']:.6f}",
        )

        print(
            "VAL target recall:",
            f"{val_m['target_recall']:.6f}",
        )

        print(
            "VAL proxy-neg rejection:",
            f"{val_m['constructed_negative_rejection']:.6f}",
        )

        print()

        # -----------------------------------------------------
        # COUNT IMPACT ON ALL RETAINED VAL QUERIES
        # -----------------------------------------------------

        all_prob = (
            model.predict_proba(
                X_val_all
            )[:, 1]
        )

        hard = (
            all_prob
            >=
            threshold
        ).astype(
            np.float32
        )

        soft = (
            np.minimum(
                1.0,
                all_prob
                /
                max(
                    threshold,
                    1e-8,
                ),
            )
            .astype(
                np.float32
            )
        )

        val_all[
            f"{name}_prob"
        ] = all_prob

        val_all[
            f"{name}_hard"
        ] = hard

        val_all[
            f"{name}_soft"
        ] = soft

        hard_pair = (
            val_all.groupby(
                "pair_id"
            )[
                f"{name}_hard"
            ]
            .sum()
            .rename(
                f"{name}_HARD"
            )
            .reset_index()
        )

        soft_pair = (
            val_all.groupby(
                "pair_id"
            )[
                f"{name}_soft"
            ]
            .sum()
            .rename(
                f"{name}_SOFT"
            )
            .reset_index()
        )

        pair_table = (
            pair_table.merge(
                hard_pair,
                on="pair_id",
                how="left",
            )
        )

        pair_table = (
            pair_table.merge(
                soft_pair,
                on="pair_id",
                how="left",
            )
        )

        pair_table[
            f"{name}_HARD"
        ] = (
            pair_table[
                f"{name}_HARD"
            ]
            .fillna(0.0)
        )

        pair_table[
            f"{name}_SOFT"
        ] = (
            pair_table[
                f"{name}_SOFT"
            ]
            .fillna(0.0)
        )

        count_results.append(
            count_metrics(
                pair_table,
                f"{name}_HARD",
            )
        )

        count_results.append(
            count_metrics(
                pair_table,
                f"{name}_SOFT",
            )
        )

        model_path = (
            OUT_DIR /
            (
                name
                .replace("+", "_")
                +
                "_model.joblib"
            )
        )

        joblib.dump(
            {
                "model":
                    model,

                "feature_columns":
                    columns,

                "threshold":
                    threshold,

                "threshold_source":
                    "TRAIN_ONLY",

                "negative_label_status":
                    "UNVERIFIED_CONSTRUCTED",
            },
            model_path,
        )

    # ---------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------

    query_df = pd.DataFrame(
        query_results
    )

    count_df = pd.DataFrame(
        count_results
    )

    query_out = (
        OUT_DIR /
        "query_level_train_to_val_results.csv"
    )

    count_out = (
        OUT_DIR /
        "count_impact_val_results.csv"
    )

    pair_out = (
        OUT_DIR /
        "val_pair_predictions.csv"
    )

    val_query_out = (
        OUT_DIR /
        "val_query_predictions.csv"
    )

    query_df.to_csv(
        query_out,
        index=False,
    )

    count_df.to_csv(
        count_out,
        index=False,
    )

    pair_table.to_csv(
        pair_out,
        index=False,
    )

    val_all.to_csv(
        val_query_out,
        index=False,
    )

    print()
    print("=" * 110)
    print(
        "QUERY-LEVEL TRAIN -> VAL RESULTS"
    )
    print("=" * 110)

    display_cols = [
        "feature_set",
        "threshold_from_train",
        "train_roc_auc",
        "val_roc_auc",
        "val_average_precision",
        "val_balanced_accuracy",
        "val_target_recall",
        "val_constructed_negative_rejection",
        "val_f1",
    ]

    print(
        query_df[
            display_cols
        ].to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}",
        )
    )

    print()
    print("=" * 110)
    print(
        "VAL COUNT IMPACT"
    )
    print("=" * 110)

    print(
        count_df.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}",
        )
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "- Thresholds were selected on TRAIN only."
    )

    print(
        "- VAL classes are unseen during fitting."
    )

    print(
        "- Constructed-negative metrics use "
        "UNVERIFIED proxy negatives."
    )

    print(
        "- positive_mae / positive_rmse use "
        "native FSC147 ground-truth counts."
    )

    print(
        "- proxy_overall_mae must NOT be "
        "reported as verified absent-object MAE."
    )

    print(
        "- TEST split was NOT accessed."
    )

    print()
    print("Saved:", query_out)
    print("Saved:", count_out)
    print("Saved:", pair_out)


if __name__ == "__main__":
    main()
