#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

V1 = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "presence_verifier_v1"
)

CLIP_SUMMARY = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_baseline_v1/summary.json"
)

OUT = (
    V1 /
    "operating_point_analysis.csv"
)

SEEDS = [
    42,
    13,
    101,
    202,
]

# Predefined before inspecting TEST.
TRAIN_POSITIVE_RECALL_TARGETS = [
    0.9900,
    0.9950,
    0.9975,
    0.9990,
    0.9995,
]

# Safety rule for accepting V1 as a gate.
MIN_MEAN_VAL_POS_RECALL = 0.980
MIN_WORST_SEED_VAL_POS_RECALL = 0.970


def threshold_from_train(
    train,
    target_recall,
):

    positive = (
        train.loc[
            train["presence_label"] == 1,
            "presence_score_v1",
        ]
        .to_numpy(
            dtype=float
        )
    )

    return float(
        np.quantile(
            positive,
            1.0 - target_recall,
        )
    )


def metrics(
    df,
    threshold,
):

    score = (
        df[
            "presence_score_v1"
        ]
        .to_numpy(
            dtype=float
        )
    )

    pair_type = (
        df[
            "pair_type"
        ]
        .astype(str)
        .to_numpy()
    )

    pos = (
        pair_type
        ==
        "POSITIVE"
    )

    hard = (
        pair_type
        ==
        "PROXY_HARD_ABSENT"
    )

    easy = (
        pair_type
        ==
        "PROXY_EASY_ABSENT"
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
                    score[hard]
                    <
                    threshold
                )
            ),

        "easy_rejection":
            float(
                np.mean(
                    score[easy]
                    <
                    threshold
                )
            ),
    }


rows = []

for target in (
    TRAIN_POSITIVE_RECALL_TARGETS
):

    for seed in SEEDS:

        train = pd.read_csv(
            V1 /
            f"seed{seed}_train_predictions.csv"
        )

        val = pd.read_csv(
            V1 /
            f"seed{seed}_val_predictions.csv"
        )

        threshold = (
            threshold_from_train(
                train,
                target,
            )
        )

        train_m = metrics(
            train,
            threshold,
        )

        val_m = metrics(
            val,
            threshold,
        )

        rows.append({
            "train_positive_recall_target":
                target,

            "seed":
                seed,

            "threshold":
                threshold,

            "train_positive_recall":
                train_m[
                    "positive_recall"
                ],

            "val_positive_recall":
                val_m[
                    "positive_recall"
                ],

            "val_hard_rejection":
                val_m[
                    "hard_rejection"
                ],

            "val_easy_rejection":
                val_m[
                    "easy_rejection"
                ],
        })


raw = pd.DataFrame(
    rows
)

raw.to_csv(
    OUT,
    index=False,
)


summary_rows = []

for target, g in raw.groupby(
    "train_positive_recall_target"
):

    summary_rows.append({
        "train_target":
            float(target),

        "val_positive_recall_mean":
            float(
                g[
                    "val_positive_recall"
                ].mean()
            ),

        "val_positive_recall_std":
            float(
                g[
                    "val_positive_recall"
                ].std(
                    ddof=1
                )
            ),

        "val_positive_recall_min":
            float(
                g[
                    "val_positive_recall"
                ].min()
            ),

        "val_hard_rejection_mean":
            float(
                g[
                    "val_hard_rejection"
                ].mean()
            ),

        "val_hard_rejection_std":
            float(
                g[
                    "val_hard_rejection"
                ].std(
                    ddof=1
                )
            ),

        "val_easy_rejection_mean":
            float(
                g[
                    "val_easy_rejection"
                ].mean()
            ),
    })


summary = pd.DataFrame(
    summary_rows
)

summary["safe"] = (
    (
        summary[
            "val_positive_recall_mean"
        ]
        >=
        MIN_MEAN_VAL_POS_RECALL
    )
    &
    (
        summary[
            "val_positive_recall_min"
        ]
        >=
        MIN_WORST_SEED_VAL_POS_RECALL
    )
)

summary_path = (
    V1 /
    "operating_point_summary.csv"
)

summary.to_csv(
    summary_path,
    index=False,
)


print("=" * 110)
print("PRESENCE V1 — TRAIN-DERIVED OPERATING POINTS")
print("=" * 110)

print(
    summary.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


print()
print("=" * 110)
print("CORRECTED CLIP REFERENCE")
print("=" * 110)

clip = json.loads(
    CLIP_SUMMARY.read_text()
)

cm = (
    clip[
        "val_threshold_metrics"
    ]
)

print(
    "CLIP VAL positive recall :",
    f"{cm['positive_recall']:.6f}",
)

print(
    "CLIP VAL hard rejection :",
    f"{cm['hard_negative_rejection']:.6f}",
)

print(
    "CLIP VAL easy rejection :",
    f"{cm['easy_negative_rejection']:.6f}",
)


safe = summary[
    summary["safe"]
].copy()

print()
print("=" * 110)
print("PRECOMMITTED SAFETY RULE")
print("=" * 110)

print(
    "Require:"
)

print(
    "mean VAL positive recall >=",
    MIN_MEAN_VAL_POS_RECALL,
)

print(
    "worst-seed VAL positive recall >=",
    MIN_WORST_SEED_VAL_POS_RECALL,
)


if len(safe) == 0:

    print()
    print(
        "DECISION: V1 FAILS SAFE-GATE CRITERION"
    )

    print(
        "Do NOT freeze V1 as final presence gate."
    )

else:

    best = (
        safe.sort_values(
            "val_hard_rejection_mean",
            ascending=False,
        )
        .iloc[0]
    )

    print()
    print(
        "BEST SAFE TRAIN TARGET:",
        f"{best['train_target']:.6f}",
    )

    print(
        "VAL positive recall mean:",
        f"{best['val_positive_recall_mean']:.6f}",
    )

    print(
        "VAL positive recall min :",
        f"{best['val_positive_recall_min']:.6f}",
    )

    print(
        "VAL hard rejection mean:",
        f"{best['val_hard_rejection_mean']:.6f}",
    )

    clip_hard = float(
        cm[
            "hard_negative_rejection"
        ]
    )

    gain = (
        best[
            "val_hard_rejection_mean"
        ]
        -
        clip_hard
    )

    print(
        "Hard rejection gain vs CLIP:",
        f"{gain:+.6f}",
    )

    if gain > 0:

        print(
            "DECISION: V1 HAS A SAFE OPERATING POINT"
        )

    else:

        print(
            "DECISION: CLIP REMAINS PREFERRED"
        )


print()
print("TEST ACCESSED: NO")
print()
print("Saved:")
print(OUT)
print(summary_path)
