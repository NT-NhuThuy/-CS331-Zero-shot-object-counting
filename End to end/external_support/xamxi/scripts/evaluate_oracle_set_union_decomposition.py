#!/usr/bin/env python3

import glob
import os

import numpy as np
import pandas as pd


META_BASE = (
    "outputs/fsc147_instance_reasoning_features/"
    "val/threshold_023"
)

ORACLE_FILE = (
    "outputs/fsc147_instance_reasoning_oracle/"
    "val_oracle_instance_resolution.csv"
)

OUT = (
    "outputs/fsc147_instance_reasoning_oracle/"
    "val_set_union_decomposition.csv"
)


def metrics(name, gt, pred):

    gt = np.asarray(gt, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)

    err = pred - gt
    ae = np.abs(err)

    return {
        "method": name,
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Exact": int((ae == 0).sum()),
        "Within1": int((ae <= 1).sum()),
        "MeanSignedError": float(err.mean()),
        "TotalPred": int(pred.sum()),
        "TotalGT": int(gt.sum()),
    }


# ============================================================
# LOAD
# ============================================================

meta_files = sorted(
    glob.glob(
        META_BASE + "/shard_*_metadata.csv"
    )
)

if not meta_files:
    raise RuntimeError(
        "No VAL metadata found."
    )

df = pd.concat(
    [
        pd.read_csv(x)
        for x in meta_files
    ],
    ignore_index=True,
)

oracle = pd.read_csv(
    ORACLE_FILE
)

oracle_by_file = (
    oracle
    .set_index("file_name")
)


# ============================================================
# IMAGE-LEVEL DECOMPOSITION
# ============================================================

rows = []

for file_name, g in df.groupby(
    "file_name",
    sort=False,
):

    o = oracle_by_file.loc[
        file_name
    ]

    gt = int(
        o["gt_count"]
    )

    baseline = len(g)

    n_dup = int(
        (
            g["instance_label"]
            ==
            "DUPLICATE"
        ).sum()
    )

    n_merged = int(
        (
            g["instance_label"]
            ==
            "MERGED"
        ).sum()
    )

    n_ambiguous = int(
        (
            g["instance_label"]
            ==
            "AMBIGUOUS"
        ).sum()
    )

    merged = g[
        g["instance_label"]
        ==
        "MERGED"
    ]

    # Perfect per-box merged cardinality,
    # BUT no overlap/set-union reasoning.
    merged_cardinality_sum = int(
        merged[
            "inside_gt_count"
        ].sum()
    )

    # --------------------------------------------------------
    # 1. Perfect cardinality only:
    # Replace each merged query's +1 contribution
    # with its GT-derived cardinality.
    # Everything else unchanged.
    # --------------------------------------------------------

    naive_merged_cardinality = (
        baseline
        -
        n_merged
        +
        merged_cardinality_sum
    )

    # --------------------------------------------------------
    # 2. Remove known duplicate singleton queries,
    # then apply perfect merged cardinality independently.
    #
    # Still NO overlap reasoning between merged and atomic
    # or among merged queries.
    # --------------------------------------------------------

    dup_plus_naive_cardinality = (
        baseline
        -
        n_dup
        -
        n_merged
        +
        merged_cardinality_sum
    )

    # --------------------------------------------------------
    # 3. Perfect set resolution for all target-bearing
    # proposals, but KEEP ambiguous proposals exactly as
    # CountGD++ currently counts them.
    #
    # This isolates STRUCTURAL headroom without assuming
    # zero-point / ambiguous proposals are false positives.
    # --------------------------------------------------------

    structural_keep_ambiguous = (
        int(
            o["oracle_resolved"]
        )
        +
        n_ambiguous
    )

    # --------------------------------------------------------
    # 4. Full point-derived union oracle.
    #
    # This additionally assigns zero contribution to
    # zero-point proposals. Upper-bound diagnostic only.
    # --------------------------------------------------------

    full_point_union = int(
        o["oracle_resolved"]
    )

    rows.append(
        {
            "file_name":
                file_name,

            "query":
                o["query"],

            "gt_count":
                gt,

            "baseline":
                baseline,

            "n_duplicate":
                n_dup,

            "n_merged":
                n_merged,

            "n_ambiguous":
                n_ambiguous,

            "merged_cardinality_sum":
                merged_cardinality_sum,

            "naive_merged_cardinality":
                naive_merged_cardinality,

            "dup_plus_naive_cardinality":
                dup_plus_naive_cardinality,

            "structural_keep_ambiguous":
                structural_keep_ambiguous,

            "full_point_union":
                full_point_union,
        }
    )


res = pd.DataFrame(
    rows
)

gt = res[
    "gt_count"
].to_numpy()


# ============================================================
# METRICS
# ============================================================

methods = {
    "BASELINE":
        res["baseline"].to_numpy(),

    "ORACLE_REMOVE_DUPLICATE":
        (
            res["baseline"]
            -
            res["n_duplicate"]
        ).to_numpy(),

    "PERFECT_MERGED_CARDINALITY_NO_UNION":
        res[
            "naive_merged_cardinality"
        ].to_numpy(),

    "REMOVE_DUP_PLUS_PERFECT_CARDINALITY_NO_UNION":
        res[
            "dup_plus_naive_cardinality"
        ].to_numpy(),

    "ORACLE_SET_UNION_KEEP_AMBIGUOUS":
        res[
            "structural_keep_ambiguous"
        ].to_numpy(),

    "FULL_POINT_DERIVED_UNION":
        res[
            "full_point_union"
        ].to_numpy(),
}


summary = pd.DataFrame(
    [
        metrics(
            name,
            gt,
            pred,
        )
        for name, pred
        in methods.items()
    ]
)


print("=" * 110)
print("VAL — SET-UNION ORACLE DECOMPOSITION")
print("=" * 110)

print(
    summary.to_string(
        index=False
    )
)

print()
print("=" * 110)
print("INTERPRETATION NUMBERS")
print("=" * 110)

print(
    "Total merged queries:",
    int(
        res["n_merged"].sum()
    )
)

print(
    "Sum of perfect raw merged cardinalities:",
    int(
        res[
            "merged_cardinality_sum"
        ].sum()
    )
)

print(
    "Extra count caused by blindly expanding merged:",
    int(
        (
            res[
                "merged_cardinality_sum"
            ]
            -
            res[
                "n_merged"
            ]
        ).sum()
    )
)

print(
    "Ambiguous proposals retained:",
    int(
        res[
            "n_ambiguous"
        ].sum()
    )
)

print()
print(
    "If perfect cardinality is much worse than "
    "set-union oracle, overlap/context reasoning "
    "is necessary."
)

os.makedirs(
    os.path.dirname(
        OUT
    ),
    exist_ok=True,
)

summary.to_csv(
    OUT,
    index=False,
)

print()
print("Saved:", OUT)
print("TEST split was NOT accessed.")
