#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

FEATURES = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "official_test_v2/"
    "test_countgd_features.csv"
)

ABSENT = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "verified_absent_hard_111.csv"
)


feat = pd.read_csv(FEATURES)

absent = pd.read_csv(ABSENT)


feat = feat[
    feat["presence_label"] == 0
][
    [
        "pair_id",
        "file_name",
        "query",
        "native_count",
        "stage1_count",
    ]
].copy()


df = absent[
    [
        "pair_id",
        "file_name",
        "query",
        "countgdpp_pred",
    ]
].merge(
    feat,
    on=[
        "pair_id",
        "file_name",
        "query",
    ],
    how="inner",
    validate="one_to_one",
)


assert len(df) == 111


ref = (
    df["countgdpp_pred"]
    .to_numpy(
        dtype=float
    )
)

native = (
    df["native_count"]
    .to_numpy(
        dtype=float
    )
)

stage1 = (
    df["stage1_count"]
    .to_numpy(
        dtype=float
    )
)


def report(
    name,
    x,
):

    diff = x - ref

    print()
    print(name)
    print("-" * 90)

    print(
        "Exact matches :",
        int(
            np.sum(
                diff == 0
            )
        ),
        "/",
        len(diff),
    )

    print(
        "Exact rate    :",
        f"{100*np.mean(diff == 0):.3f}%",
    )

    print(
        "MAE diff      :",
        f"{np.mean(np.abs(diff)):.6f}",
    )

    print(
        "RMSE diff     :",
        f"{np.sqrt(np.mean(diff**2)):.6f}",
    )

    print(
        "Mean signed   :",
        f"{np.mean(diff):+.6f}",
    )

    print(
        "Max abs diff  :",
        f"{np.max(np.abs(diff)):.6f}",
    )

    if np.std(x) > 0 and np.std(ref) > 0:

        corr = np.corrcoef(
            x,
            ref,
        )[0, 1]

        print(
            "Pearson corr  :",
            f"{corr:.6f}",
        )


print("=" * 100)
print("ABSENT111 COUNTGD PROTOCOL MATCH")
print("=" * 100)

print(
    "Reference mean false count:",
    f"{ref.mean():.6f}",
)

print(
    "Text-only native mean      :",
    f"{native.mean():.6f}",
)

print(
    "Text-only stage1 mean      :",
    f"{stage1.mean():.6f}",
)


report(
    "native_count vs countgdpp_pred",
    native,
)

report(
    "stage1_count vs countgdpp_pred",
    stage1,
)


df[
    "native_diff"
] = (
    df["native_count"]
    -
    df["countgdpp_pred"]
)

df[
    "stage1_diff"
] = (
    df["stage1_count"]
    -
    df["countgdpp_pred"]
)


bad = (
    df.assign(
        abs_diff=
            np.abs(
                df[
                    "native_diff"
                ]
            )
    )
    .sort_values(
        "abs_diff",
        ascending=False,
    )
)


print()
print("=" * 100)
print("TOP 15 NATIVE COUNT DISAGREEMENTS")
print("=" * 100)

print(
    bad[
        [
            "pair_id",
            "file_name",
            "query",
            "countgdpp_pred",
            "native_count",
            "native_diff",
        ]
    ]
    .head(15)
    .to_string(
        index=False
    )
)


out = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "official_test_v2/"
    "absent111_countgd_protocol_match.csv"
)

df.to_csv(
    out,
    index=False,
)


print()
print(
    "Saved:",
    out,
)

print()
print(
    "AUDIT COMPLETE — NO MODEL TUNING"
)
