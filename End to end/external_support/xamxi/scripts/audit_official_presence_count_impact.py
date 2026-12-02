#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

PRED = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "official_test_v2/"
    "official_test_predictions.csv"
)

TEST_META = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "test_pairs_1301.csv"
)

ABSENT_GT = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "verified_absent_hard_111.csv"
)


pred = pd.read_csv(PRED)

meta = pd.read_csv(TEST_META)

neg = pd.read_csv(ABSENT_GT)


# ============================================================
# ALIGN OFFICIAL TEST
# ============================================================

df = pred.merge(
    meta[
        [
            "pair_id",
            "count_target",
        ]
    ],
    on="pair_id",
    how="left",
    validate="one_to_one",
)

assert len(df) == 1301

assert df["count_target"].notna().all()


# ============================================================
# HARD-ABSENT COUNT IMPACT
# ============================================================

absent = df[
    df["presence_label"] == 0
].copy()

absent = absent.merge(
    neg[
        [
            "pair_id",
            "countgdpp_pred",
        ]
    ],
    on="pair_id",
    how="left",
    validate="one_to_one",
)

assert len(absent) == 111

assert absent[
    "countgdpp_pred"
].notna().all()


base_count = (
    absent[
        "countgdpp_pred"
    ]
    .to_numpy(
        dtype=float
    )
)

fusion_pass = (
    absent[
        "presence_prediction_fusion_v2"
    ]
    .to_numpy(
        dtype=int
    )
)

clip_pass = (
    absent[
        "presence_prediction_clip"
    ]
    .to_numpy(
        dtype=int
    )
)


fusion_count = (
    base_count *
    fusion_pass
)

clip_count = (
    base_count *
    clip_pass
)


def count_metrics(
    name,
    x,
):

    x = np.asarray(
        x,
        dtype=float,
    )

    print()
    print(name)
    print("-" * 72)

    print(
        "Mean False Count :",
        f"{x.mean():.6f}",
    )

    print(
        "Median False Count:",
        f"{np.median(x):.6f}",
    )

    print(
        "RMSE to zero     :",
        f"{np.sqrt(np.mean(x**2)):.6f}",
    )

    print(
        "Zero Accuracy    :",
        f"{100*np.mean(x == 0):.3f}%",
    )

    print(
        "False Positive % :",
        f"{100*np.mean(x > 0):.3f}%",
    )

    print(
        "Total false count:",
        f"{x.sum():.3f}",
    )


print("=" * 100)
print("OFFICIAL HARD-ABSENT COUNT IMPACT")
print("=" * 100)

count_metrics(
    "NO PRESENCE GATE",
    base_count,
)

count_metrics(
    "FROZEN FUSION V2 GATE",
    fusion_count,
)

count_metrics(
    "FROZEN CLIP GATE",
    clip_count,
)


# ============================================================
# POSITIVE DAMAGE CAUSED BY GATING
# ============================================================

pos = df[
    df["presence_label"] == 1
].copy()

assert len(pos) == 1190


print()
print("=" * 100)
print("POSITIVE ZERO-OUT DAMAGE")
print("=" * 100)


for col, name in [
    (
        "presence_prediction_fusion_v2",
        "Fusion V2",
    ),
    (
        "presence_prediction_clip",
        "CLIP",
    ),
]:

    rejected = pos[
        pos[col] == 0
    ].copy()

    gt = (
        rejected[
            "count_target"
        ]
        .to_numpy(
            dtype=float
        )
    )

    print()
    print(name)
    print("-" * 72)

    print(
        "Rejected present images:",
        len(rejected),
    )

    print(
        "Positive recall       :",
        f"{100*(1-len(rejected)/len(pos)):.3f}%",
    )

    if len(rejected):

        print(
            "GT count mass zeroed :",
            f"{gt.sum():.3f}",
        )

        print(
            "Mean GT when rejected:",
            f"{gt.mean():.3f}",
        )

        print(
            "Max GT when rejected :",
            f"{gt.max():.3f}",
        )


fusion_bad = set(
    pos.loc[
        pos[
            "presence_prediction_fusion_v2"
        ]
        ==
        0,
        "pair_id",
    ]
)

clip_bad = set(
    pos.loc[
        pos[
            "presence_prediction_clip"
        ]
        ==
        0,
        "pair_id",
    ]
)

print()
print(
    "Positive FN overlap:",
    len(
        fusion_bad &
        clip_bad
    ),
    "/",
    len(
        fusion_bad |
        clip_bad
    ),
)

print()
print(
    "DIAGNOSTIC ONLY — NO POST-TEST TUNING"
)
