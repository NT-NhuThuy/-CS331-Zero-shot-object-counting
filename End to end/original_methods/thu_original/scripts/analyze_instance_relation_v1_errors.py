#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(
    "generated/fsc147_instance_set_supervision/val"
)

PRED = Path(
    "outputs/instance_relation_encoder_v1/"
    "final_best_val_predictions.csv"
)

OUT = Path(
    "outputs/instance_relation_encoder_v1/"
    "error_analysis"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD
# ============================================================

pred = pd.read_csv(
    PRED
)

graphs = pd.read_csv(
    ROOT / "relation_graph_images.csv"
)

nodes = pd.read_csv(
    ROOT / "nodes.csv"
)

contrib = pd.read_csv(
    ROOT / "node_instance_contribution_targets.csv"
)


df = pred.merge(
    graphs[
        [
            "file_name",
            "num_nodes",
            "covered_gt_count",
            "uncertain_nodes",
            "structural_delta_target",
            "unreachable_gt_count",
        ]
    ],
    on="file_name",
    how="left",
    validate="one_to_one",
)


# ============================================================
# BASIC ERRORS
# ============================================================

df["baseline_error"] = (
    df["baseline_count"]
    -
    df["gt_count"]
)

df["model_error"] = (
    df["prediction"]
    -
    df["gt_count"]
)

df["baseline_abs_error"] = (
    df["baseline_error"].abs()
)

df["model_abs_error"] = (
    df["model_error"].abs()
)

df["improvement"] = (
    df["baseline_abs_error"]
    -
    df["model_abs_error"]
)

df["predicted_delta"] = (
    df["prediction"]
    -
    df["baseline_count"]
)

df["delta_error"] = (
    df["predicted_delta"]
    -
    df["structural_delta_target"]
)


# ============================================================
# TRUE STRUCTURAL ACTION
# ============================================================

df["structural_action"] = np.select(
    [
        df["structural_delta_target"] < 0,
        df["structural_delta_target"] > 0,
    ],
    [
        "REDUCE",
        "EXPAND",
    ],
    default="KEEP",
)


# ============================================================
# COUNT BINS
# ============================================================

df["gt_bin"] = pd.cut(
    df["gt_count"],
    bins=[
        -np.inf,
        10,
        30,
        100,
        300,
        np.inf,
    ],
    labels=[
        "<=10",
        "11-30",
        "31-100",
        "101-300",
        ">300",
    ],
)


# ============================================================
# NODE-LEVEL ACTION MIX PER IMAGE
# ============================================================

node_actions = (
    contrib
    .groupby(
        "file_name"
    )[
        "contribution_action"
    ]
    .value_counts()
    .unstack(
        fill_value=0
    )
    .reset_index()
)

for c in [
    "KEEP",
    "REDUCE",
    "EXPAND",
    "UNSUPERVISED",
]:

    if c not in node_actions.columns:
        node_actions[c] = 0


df = df.merge(
    node_actions,
    on="file_name",
    how="left",
)


# ============================================================
# SUMMARY FUNCTION
# ============================================================

def summarize(
    x,
):

    return pd.Series(
        {
            "images":
                len(x),

            "baseline_MAE":
                x[
                    "baseline_abs_error"
                ].mean(),

            "model_MAE":
                x[
                    "model_abs_error"
                ].mean(),

            "MAE_gain":
                (
                    x[
                        "baseline_abs_error"
                    ].mean()
                    -
                    x[
                        "model_abs_error"
                    ].mean()
                ),

            "mean_true_delta":
                x[
                    "structural_delta_target"
                ].mean(),

            "mean_pred_delta":
                x[
                    "predicted_delta"
                ].mean(),

            "delta_MAE":
                x[
                    "delta_error"
                ].abs().mean(),

            "mean_GT":
                x[
                    "gt_count"
                ].mean(),
        }
    )


# ============================================================
# GROUP REPORTS
# ============================================================

by_action = (
    df
    .groupby(
        "structural_action",
        observed=True,
    )
    .apply(
        summarize,
        include_groups=False,
    )
)

by_gt_bin = (
    df
    .groupby(
        "gt_bin",
        observed=True,
    )
    .apply(
        summarize,
        include_groups=False,
    )
)

by_uncertain = (
    df.assign(
        uncertain_bin=pd.cut(
            df[
                "uncertain_nodes"
            ],
            bins=[
                -1,
                0,
                2,
                5,
                10,
                np.inf,
            ],
            labels=[
                "0",
                "1-2",
                "3-5",
                "6-10",
                ">10",
            ],
        )
    )
    .groupby(
        "uncertain_bin",
        observed=True,
    )
    .apply(
        summarize,
        include_groups=False,
    )
)


# ============================================================
# SIGN ACCURACY
# ============================================================

true_sign = np.sign(
    df[
        "structural_delta_target"
    ].to_numpy()
)

pred_sign = np.sign(
    df[
        "predicted_delta"
    ].to_numpy()
)

nonzero = (
    true_sign != 0
)

sign_acc_nonzero = (
    (
        true_sign[nonzero]
        ==
        pred_sign[nonzero]
    ).mean()
    if nonzero.any()
    else np.nan
)


# ============================================================
# WORST CASES
# ============================================================

worst_harmed = (
    df.sort_values(
        "improvement",
        ascending=True,
    )
    .head(30)
)

best_helped = (
    df.sort_values(
        "improvement",
        ascending=False,
    )
    .head(30)
)

largest_delta_miss = (
    df.assign(
        abs_delta_error=
            df[
                "delta_error"
            ].abs()
    )
    .sort_values(
        "abs_delta_error",
        ascending=False,
    )
    .head(30)
)


# ============================================================
# PRINT
# ============================================================

print("=" * 110)
print("V1 ERROR DECOMPOSITION")
print("=" * 110)

print(
    "Overall baseline MAE:",
    df[
        "baseline_abs_error"
    ].mean()
)

print(
    "Overall model MAE:",
    df[
        "model_abs_error"
    ].mean()
)

print(
    "Mean predicted delta:",
    df[
        "predicted_delta"
    ].mean()
)

print(
    "Mean true structural delta:",
    df[
        "structural_delta_target"
    ].mean()
)

print(
    "Non-zero structural-delta sign accuracy:",
    sign_acc_nonzero
)

print()
print("=" * 110)
print("BY TRUE STRUCTURAL ACTION")
print("=" * 110)
print(by_action)

print()
print("=" * 110)
print("BY GT COUNT")
print("=" * 110)
print(by_gt_bin)

print()
print("=" * 110)
print("BY UNCERTAIN NODE COUNT")
print("=" * 110)
print(by_uncertain)


# ============================================================
# SAVE
# ============================================================

df.to_csv(
    OUT / "per_image.csv",
    index=False,
)

by_action.to_csv(
    OUT / "by_structural_action.csv"
)

by_gt_bin.to_csv(
    OUT / "by_gt_count.csv"
)

by_uncertain.to_csv(
    OUT / "by_uncertain_count.csv"
)

worst_harmed.to_csv(
    OUT / "worst_harmed.csv",
    index=False,
)

best_helped.to_csv(
    OUT / "best_helped.csv",
    index=False,
)

largest_delta_miss.to_csv(
    OUT / "largest_delta_miss.csv",
    index=False,
)

print()
print("=" * 110)
print("SAVED")
print("=" * 110)

for p in sorted(
    OUT.glob("*.csv")
):
    print(p)
