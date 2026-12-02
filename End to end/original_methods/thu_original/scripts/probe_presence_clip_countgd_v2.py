#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(".").resolve()

CGD = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "countgd_textonly_v2"
)

CLIP = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_baseline_v1"
)

OUT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "presence_probe_v2"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# Fixed before TEST.
# No feature search / C tuning here.
# ============================================================

COUNTGD_FEATURES = [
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
    "margin_top5_mean",
]

TRAIN_POSITIVE_RECALL_TARGET = 0.99

MIN_VAL_POSITIVE_RECALL = 0.98

MIN_VAL_HARD_REJECTION = 0.51


def safe_auc(y, s):

    return float(
        roc_auc_score(
            y,
            s,
        )
    )


def safe_ap(y, s):

    return float(
        average_precision_score(
            y,
            s,
        )
    )


def load_split(split):

    cgd = pd.read_csv(
        CGD /
        f"{split}_features.csv"
    )

    clip = pd.read_csv(
        CLIP /
        f"{split}_clip_scores.csv"
    )

    clip = clip[
        clip["pair_type"].isin(
            [
                "POSITIVE",
                "PROXY_HARD_ABSENT",
            ]
        )
    ].copy()

    keep = [
        "pair_id",
        "clip_cosine",
    ]

    clip = clip[
        keep
    ].copy()

    if cgd["pair_id"].duplicated().any():
        raise RuntimeError(
            f"{split}: duplicate CountGD pair_id"
        )

    if clip["pair_id"].duplicated().any():
        raise RuntimeError(
            f"{split}: duplicate CLIP pair_id"
        )

    df = cgd.merge(
        clip,
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )

    if len(df) != len(cgd):

        missing = sorted(
            set(cgd["pair_id"])
            -
            set(df["pair_id"])
        )

        raise RuntimeError(
            f"{split}: CLIP merge mismatch. "
            f"missing={missing[:10]}"
        )

    if not np.isfinite(
        df[
            COUNTGD_FEATURES
            +
            ["clip_cosine"]
        ]
        .to_numpy(
            dtype=float
        )
    ).all():

        raise RuntimeError(
            f"{split}: non-finite feature"
        )

    df["y"] = (
        df[
            "presence_label"
        ]
        .astype(int)
    )

    return df


def make_model():

    return Pipeline(
        [
            (
                "scale",
                StandardScaler(),
            ),
            (
                "lr",
                LogisticRegression(
                    C=1.0,
                    penalty="l2",
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_threshold(
    train_df,
    train_scores,
):

    positive = (
        train_scores[
            train_df[
                "y"
            ].to_numpy()
            ==
            1
        ]
    )

    return float(
        np.quantile(
            positive,
            1.0
            -
            TRAIN_POSITIVE_RECALL_TARGET,
        )
    )


def threshold_metrics(
    df,
    scores,
    threshold,
):

    y = (
        df["y"]
        .to_numpy(
            dtype=int
        )
    )

    pos = (
        y == 1
    )

    neg = (
        y == 0
    )

    return {
        "positive_recall":
            float(
                np.mean(
                    scores[pos]
                    >=
                    threshold
                )
            ),

        "hard_negative_rejection":
            float(
                np.mean(
                    scores[neg]
                    <
                    threshold
                )
            ),

        "hard_negative_pass_rate":
            float(
                np.mean(
                    scores[neg]
                    >=
                    threshold
                )
            ),
    }


def rank_metrics(
    df,
    scores,
):

    y = (
        df["y"]
        .to_numpy(
            dtype=int
        )
    )

    return {
        "auc":
            safe_auc(
                y,
                scores,
            ),

        "ap":
            safe_ap(
                y,
                scores,
            ),
    }


def evaluate_model(
    name,
    train,
    val,
    features,
):

    print()
    print("=" * 100)
    print(name)
    print("=" * 100)

    model = make_model()

    X_train = (
        train[
            features
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    X_val = (
        val[
            features
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    y_train = (
        train["y"]
        .to_numpy(
            dtype=int
        )
    )

    model.fit(
        X_train,
        y_train,
    )

    train_score = (
        model.predict_proba(
            X_train
        )[:, 1]
    )

    val_score = (
        model.predict_proba(
            X_val
        )[:, 1]
    )

    train_rank = (
        rank_metrics(
            train,
            train_score,
        )
    )

    val_rank = (
        rank_metrics(
            val,
            val_score,
        )
    )

    threshold = (
        train_threshold(
            train,
            train_score,
        )
    )

    train_op = (
        threshold_metrics(
            train,
            train_score,
            threshold,
        )
    )

    val_op = (
        threshold_metrics(
            val,
            val_score,
            threshold,
        )
    )

    accepted = (
        val_op[
            "positive_recall"
        ]
        >=
        MIN_VAL_POSITIVE_RECALL
        and
        val_op[
            "hard_negative_rejection"
        ]
        >=
        MIN_VAL_HARD_REJECTION
    )

    print(
        "features:",
        len(features),
    )

    print(
        "TRAIN AUC:",
        f"{train_rank['auc']:.6f}",
    )

    print(
        "VAL AUC  :",
        f"{val_rank['auc']:.6f}",
    )

    print(
        "VAL AP   :",
        f"{val_rank['ap']:.6f}",
    )

    print(
        "Threshold:",
        f"{threshold:.8f}",
    )

    print(
        "TRAIN positive recall:",
        f"{100*train_op['positive_recall']:.3f}%",
    )

    print(
        "VAL positive recall  :",
        f"{100*val_op['positive_recall']:.3f}%",
    )

    print(
        "VAL hard rejection   :",
        f"{100*val_op['hard_negative_rejection']:.3f}%",
    )

    print(
        "ACCEPTANCE:",
        "PASS"
        if accepted
        else
        "FAIL",
    )

    val_out = (
        val[
            [
                "pair_id",
                "file_name",
                "source_class",
                "query",
                "pair_type",
                "presence_label",
            ]
        ]
        .copy()
    )

    val_out[
        f"{name}_score"
    ] = val_score

    val_out.to_csv(
        OUT /
        f"{name}_val_predictions.csv",
        index=False,
    )

    return {
        "name":
            name,

        "features":
            features,

        "train_auc":
            train_rank[
                "auc"
            ],

        "val_auc":
            val_rank[
                "auc"
            ],

        "val_ap":
            val_rank[
                "ap"
            ],

        "threshold":
            threshold,

        "train_positive_recall":
            train_op[
                "positive_recall"
            ],

        "val_positive_recall":
            val_op[
                "positive_recall"
            ],

        "val_hard_rejection":
            val_op[
                "hard_negative_rejection"
            ],

        "accepted":
            bool(
                accepted
            ),
    }


def individual_feature_audit(
    train,
    val,
):

    rows = []

    all_features = (
        ["clip_cosine"]
        +
        COUNTGD_FEATURES
    )

    for feature in all_features:

        train_x = (
            train[
                feature
            ]
            .to_numpy(
                dtype=float
            )
        )

        val_x = (
            val[
                feature
            ]
            .to_numpy(
                dtype=float
            )
        )

        y_train = (
            train["y"]
            .to_numpy(
                dtype=int
            )
        )

        y_val = (
            val["y"]
            .to_numpy(
                dtype=int
            )
        )

        train_auc = (
            safe_auc(
                y_train,
                train_x,
            )
        )

        val_auc = (
            safe_auc(
                y_val,
                val_x,
            )
        )

        # If a feature happened to be inverted,
        # expose it rather than silently changing it.
        rows.append({
            "feature":
                feature,

            "train_auc_raw":
                train_auc,

            "val_auc_raw":
                val_auc,

            "val_separation":
                max(
                    val_auc,
                    1.0 - val_auc,
                ),
        })

    result = (
        pd.DataFrame(
            rows
        )
        .sort_values(
            "val_separation",
            ascending=False,
        )
    )

    result.to_csv(
        OUT /
        "individual_feature_auc.csv",
        index=False,
    )

    print()
    print("=" * 100)
    print(
        "INDIVIDUAL FEATURE AUC"
    )
    print("=" * 100)

    print(
        result.to_string(
            index=False,
            float_format=
                lambda x:
                    f"{x:.6f}",
        )
    )


def main():

    train = load_split(
        "train"
    )

    val = load_split(
        "val"
    )

    print("=" * 100)
    print(
        "PRESENCE V2 — CLIP / COUNTGD / FUSION"
    )
    print("=" * 100)

    print(
        "TRAIN:",
        len(train),
    )

    print(
        "VAL  :",
        len(val),
    )

    print(
        "TRAIN positives:",
        int(
            (
                train["y"]
                ==
                1
            ).sum()
        ),
    )

    print(
        "TRAIN hard negatives:",
        int(
            (
                train["y"]
                ==
                0
            ).sum()
        ),
    )

    print(
        "VAL positives:",
        int(
            (
                val["y"]
                ==
                1
            ).sum()
        ),
    )

    print(
        "VAL hard negatives:",
        int(
            (
                val["y"]
                ==
                0
            ).sum()
        ),
    )

    individual_feature_audit(
        train,
        val,
    )

    results = []

    # --------------------------------------------------------
    # A — CLIP only
    # --------------------------------------------------------

    results.append(
        evaluate_model(
            "clip_lr",
            train,
            val,
            [
                "clip_cosine",
            ],
        )
    )

    # --------------------------------------------------------
    # B — CountGD scalar evidence only
    # --------------------------------------------------------

    results.append(
        evaluate_model(
            "countgd_lr",
            train,
            val,
            COUNTGD_FEATURES,
        )
    )

    # --------------------------------------------------------
    # C — Fusion
    # --------------------------------------------------------

    results.append(
        evaluate_model(
            "fusion_lr",
            train,
            val,
            [
                "clip_cosine",
            ]
            +
            COUNTGD_FEATURES,
        )
    )

    result_df = pd.DataFrame(
        [
            {
                k: v
                for k, v in row.items()
                if k != "features"
            }
            for row in results
        ]
    )

    result_df.to_csv(
        OUT /
        "model_comparison.csv",
        index=False,
    )

    print()
    print("=" * 100)
    print(
        "MODEL COMPARISON"
    )
    print("=" * 100)

    print(
        result_df.to_string(
            index=False,
            float_format=
                lambda x:
                    f"{x:.6f}",
        )
    )

    accepted = [
        x
        for x in results
        if x[
            "accepted"
        ]
    ]

    if accepted:

        best = sorted(
            accepted,
            key=lambda x:
                (
                    x[
                        "val_hard_rejection"
                    ],
                    x[
                        "val_auc"
                    ],
                ),
            reverse=True,
        )[0]

        decision = {
            "status":
                "PASS",

            "selected_candidate":
                best[
                    "name"
                ],

            "reason":
                (
                    "Meets precommitted "
                    "VAL positive-recall "
                    "and hard-negative "
                    "rejection criteria."
                ),
        }

    else:

        best_auc = max(
            results,
            key=lambda x:
                x[
                    "val_auc"
                ],
        )

        decision = {
            "status":
                "FAIL",

            "selected_candidate":
                None,

            "best_val_auc_model":
                best_auc[
                    "name"
                ],

            "reason":
                (
                    "No candidate meets "
                    "precommitted safe-gate "
                    "criteria."
                ),
        }

    summary = {
        "protocol": {
            "training":
                (
                    "FSC147 TRAIN "
                    "positive + "
                    "proxy-hard absent"
                ),

            "validation":
                (
                    "class-disjoint "
                    "FSC147 VAL"
                ),

            "classifier":
                (
                    "StandardScaler + "
                    "LogisticRegression"
                ),

            "C":
                1.0,

            "threshold":
                (
                    "1st percentile of "
                    "TRAIN positive scores"
                ),

            "train_positive_recall_target":
                TRAIN_POSITIVE_RECALL_TARGET,

            "min_val_positive_recall":
                MIN_VAL_POSITIVE_RECALL,

            "min_val_hard_rejection":
                MIN_VAL_HARD_REJECTION,

            "test_used":
                False,
        },

        "results":
            results,

        "decision":
            decision,
    }

    (
        OUT /
        "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("=" * 100)
    print("DECISION")
    print("=" * 100)

    print(
        json.dumps(
            decision,
            indent=2,
        )
    )

    print()
    print(
        "TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
