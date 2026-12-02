#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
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


TRAIN_RECALL_TARGETS = [
    0.9900,
    0.9950,
    0.9975,
    0.9990,
    0.9995,
    0.99975,
    0.99990,
]


MIN_VAL_POS_RECALL = 0.980

MIN_VAL_HARD_REJECTION = 0.510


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
    ][
        [
            "pair_id",
            "clip_cosine",
        ]
    ].copy()

    df = cgd.merge(
        clip,
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )

    if len(df) != len(cgd):
        raise RuntimeError(
            f"{split}: merge mismatch"
        )

    df["y"] = (
        df["presence_label"]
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
                    solver="lbfgs",
                    max_iter=5000,
                    random_state=42,
                ),
            ),
        ]
    )


def fit_scores(
    train,
    val,
    features,
):

    model = make_model()

    X_train = (
        train[features]
        .to_numpy(
            dtype=np.float64
        )
    )

    X_val = (
        val[features]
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

    return (
        model,
        train_score,
        val_score,
    )


def threshold_from_train(
    train,
    score,
    target,
):

    pos = score[
        train["y"]
        .to_numpy(
            dtype=int
        )
        ==
        1
    ]

    return float(
        np.quantile(
            pos,
            1.0 - target,
        )
    )


def metrics(
    df,
    score,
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
                    score[pos]
                    >=
                    threshold
                )
            ),

        "hard_rejection":
            float(
                np.mean(
                    score[neg]
                    <
                    threshold
                )
            ),

        "hard_pass_rate":
            float(
                np.mean(
                    score[neg]
                    >=
                    threshold
                )
            ),
    }


def evaluate(
    name,
    train,
    val,
    features,
):

    (
        model,
        train_score,
        val_score,
    ) = fit_scores(
        train,
        val,
        features,
    )

    rows = []

    for target in TRAIN_RECALL_TARGETS:

        threshold = (
            threshold_from_train(
                train,
                train_score,
                target,
            )
        )

        tm = metrics(
            train,
            train_score,
            threshold,
        )

        vm = metrics(
            val,
            val_score,
            threshold,
        )

        safe = (
            vm[
                "positive_recall"
            ]
            >=
            MIN_VAL_POS_RECALL
            and
            vm[
                "hard_rejection"
            ]
            >=
            MIN_VAL_HARD_REJECTION
        )

        rows.append({
            "model":
                name,

            "train_target":
                target,

            "threshold":
                threshold,

            "train_positive_recall":
                tm[
                    "positive_recall"
                ],

            "val_positive_recall":
                vm[
                    "positive_recall"
                ],

            "val_hard_rejection":
                vm[
                    "hard_rejection"
                ],

            "val_hard_pass_rate":
                vm[
                    "hard_pass_rate"
                ],

            "safe":
                safe,
        })

    return pd.DataFrame(
        rows
    )


def main():

    train = load_split(
        "train"
    )

    val = load_split(
        "val"
    )

    print("=" * 110)
    print(
        "PRESENCE V2 — OPERATING POINT SWEEP"
    )
    print("=" * 110)

    print(
        "Safety rule:"
    )

    print(
        "VAL positive recall >=",
        MIN_VAL_POS_RECALL,
    )

    print(
        "VAL hard rejection >=",
        MIN_VAL_HARD_REJECTION,
    )

    results = []

    results.append(
        evaluate(
            "clip_lr",
            train,
            val,
            [
                "clip_cosine",
            ],
        )
    )

    results.append(
        evaluate(
            "countgd_lr",
            train,
            val,
            COUNTGD_FEATURES,
        )
    )

    results.append(
        evaluate(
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

    result = pd.concat(
        results,
        ignore_index=True,
    )

    result.to_csv(
        OUT /
        "operating_point_sweep.csv",
        index=False,
    )

    for model_name in [
        "clip_lr",
        "countgd_lr",
        "fusion_lr",
    ]:

        g = result[
            result[
                "model"
            ]
            ==
            model_name
        ].copy()

        print()
        print("=" * 110)
        print(
            model_name
        )
        print("=" * 110)

        print(
            g.to_string(
                index=False,
                float_format=
                    lambda x:
                        f"{x:.6f}",
            )
        )

    safe = result[
        result["safe"]
    ].copy()

    print()
    print("=" * 110)
    print(
        "SAFE OPERATING POINTS"
    )
    print("=" * 110)

    if len(safe) == 0:

        print(
            "NONE"
        )

        print()
        print(
            "DECISION: "
            "PRESENCE V2 FAILS SAFE-GATE CRITERION"
        )

        print(
            "Do not tune further."
        )

    else:

        print(
            safe.to_string(
                index=False,
                float_format=
                    lambda x:
                        f"{x:.6f}",
            )
        )

        # Prefer largest hard-negative rejection.
        # Positive-recall safety has already been enforced.
        best = (
            safe.sort_values(
                [
                    "val_hard_rejection",
                    "val_positive_recall",
                ],
                ascending=[
                    False,
                    False,
                ],
            )
            .iloc[0]
        )

        print()
        print("=" * 110)
        print(
            "BEST SAFE OPERATING POINT"
        )
        print("=" * 110)

        print(
            "model                :",
            best["model"],
        )

        print(
            "TRAIN recall target  :",
            f"{best['train_target']:.6f}",
        )

        print(
            "threshold            :",
            f"{best['threshold']:.8f}",
        )

        print(
            "VAL positive recall  :",
            f"{100*best['val_positive_recall']:.3f}%",
        )

        print(
            "VAL hard rejection   :",
            f"{100*best['val_hard_rejection']:.3f}%",
        )

        if (
            best["model"]
            ==
            "fusion_lr"
        ):

            print()
            print(
                "DECISION: "
                "FUSION V2 PASSES SAFE-GATE CRITERION"
            )

            print(
                "Candidate may now be frozen "
                "before TEST."
            )

        else:

            print()
            print(
                "DECISION: "
                "A SAFE POINT EXISTS, "
                "but fusion is not selected."
            )

    print()
    print(
        "TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
