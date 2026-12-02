#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    "generated/fsc147_instance_set_supervision"
)

V4_ROOT = Path(
    "outputs/instance_relation_encoder_v4"
)


# ============================================================
# LOAD
# ============================================================

train = pd.read_csv(
    ROOT
    /
    "train"
    /
    "relation_graph_images.csv"
)

val = pd.read_csv(
    ROOT
    /
    "val"
    /
    "relation_graph_images.csv"
)


required = [
    "file_name",
    "baseline_count",
    "gt_count",
    "structural_target_keep_uncertain",
]

for split_name, df in [
    ("TRAIN", train),
    ("VAL", val),
]:
    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"{split_name} missing columns: {missing}"
        )


# ============================================================
# TRAIN-ONLY CALIBRATION
# ============================================================

x_train = train[
    "baseline_count"
].to_numpy(
    dtype=np.float64
)

y_train = train[
    "gt_count"
].to_numpy(
    dtype=np.float64
)


residual_train = (
    y_train
    -
    x_train
)

# L1-optimal constant correction.
constant_median = float(
    np.median(
        residual_train
    )
)

# L2-optimal constant correction.
constant_mean = float(
    np.mean(
        residual_train
    )
)

# Affine least-squares calibration:
#
# y = a*x + b
#
A = np.column_stack(
    [
        x_train,
        np.ones_like(
            x_train
        ),
    ]
)

coef, _, _, _ = np.linalg.lstsq(
    A,
    y_train,
    rcond=None,
)

affine_a = float(
    coef[0]
)

affine_b = float(
    coef[1]
)


print("=" * 110)
print("TRAIN-ONLY CALIBRATION PARAMETERS")
print("=" * 110)

print(
    "TRAIN images:",
    len(train)
)

print(
    "Constant median residual:",
    constant_median
)

print(
    "Constant mean residual:",
    constant_mean
)

print(
    "Affine:",
    f"GT ≈ {affine_a:.8f} * baseline "
    f"+ {affine_b:.8f}"
)


# ============================================================
# VAL TARGETS
# ============================================================

baseline = val[
    "baseline_count"
].to_numpy(
    dtype=np.float64
)

gt = val[
    "gt_count"
].to_numpy(
    dtype=np.float64
)

safe = val[
    "structural_target_keep_uncertain"
].to_numpy(
    dtype=np.float64
)

true_structural_delta = (
    safe
    -
    baseline
)

nonzero_structural = (
    true_structural_delta
    !=
    0
)


# ============================================================
# METRICS
# ============================================================

def evaluate_prediction(
    name,
    prediction,
):

    prediction = np.asarray(
        prediction,
        dtype=np.float64,
    )

    # Count cannot be negative.
    prediction = np.maximum(
        prediction,
        0.0,
    )

    error = (
        prediction
        -
        gt
    )

    safe_error = (
        prediction
        -
        safe
    )

    pred_delta = (
        prediction
        -
        baseline
    )

    if nonzero_structural.any():

        sign_accuracy = float(
            (
                np.sign(
                    pred_delta[
                        nonzero_structural
                    ]
                )
                ==
                np.sign(
                    true_structural_delta[
                        nonzero_structural
                    ]
                )
            ).mean()
        )

    else:

        sign_accuracy = np.nan

    return {
        "method":
            name,

        "MAE":
            float(
                np.abs(
                    error
                ).mean()
            ),

        "RMSE":
            float(
                np.sqrt(
                    np.mean(
                        error ** 2
                    )
                )
            ),

        "safe_MAE":
            float(
                np.abs(
                    safe_error
                ).mean()
            ),

        "mean_pred_delta":
            float(
                pred_delta.mean()
            ),

        "mean_signed_GT_error":
            float(
                error.mean()
            ),

        "structural_sign_accuracy":
            sign_accuracy,
    }


rows = []


# ============================================================
# RAW COUNTGD++
# ============================================================

rows.append(
    evaluate_prediction(
        "RAW_COUNTGD",
        baseline,
    )
)


# ============================================================
# CONSTANT CALIBRATORS
# ============================================================

rows.append(
    evaluate_prediction(
        "TRAIN_CONST_MEDIAN",
        baseline
        +
        constant_median,
    )
)

rows.append(
    evaluate_prediction(
        "TRAIN_CONST_MEAN",
        baseline
        +
        constant_mean,
    )
)


# ============================================================
# AFFINE CALIBRATION
# ============================================================

rows.append(
    evaluate_prediction(
        "TRAIN_AFFINE_OLS",
        affine_a
        *
        baseline
        +
        affine_b,
    )
)


# ============================================================
# V4 CHECKPOINTS
# ============================================================

for label, filename in [
    (
        "V4_BEST_COUNT",
        "best_count_final_predictions.csv",
    ),
    (
        "V4_BEST_STRUCTURAL",
        "best_structural_final_predictions.csv",
    ),
]:

    path = (
        V4_ROOT
        /
        filename
    )

    if not path.exists():

        print(
            "WARNING: missing",
            path
        )

        continue

    p = pd.read_csv(
        path
    )

    merged = val[
        ["file_name"]
    ].merge(
        p[
            [
                "file_name",
                "prediction",
            ]
        ],
        on="file_name",
        how="left",
        validate="one_to_one",
    )

    if merged[
        "prediction"
    ].isna().any():

        raise RuntimeError(
            f"Missing predictions for {label}"
        )

    rows.append(
        evaluate_prediction(
            label,
            merged[
                "prediction"
            ].to_numpy(
                dtype=np.float64
            ),
        )
    )


# ============================================================
# REPORT
# ============================================================

result = pd.DataFrame(
    rows
)

print()
print("=" * 110)
print("CLASS-DISJOINT VAL — CALIBRATION CONTROL")
print("=" * 110)

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.6f}",
    )
)


# ============================================================
# ALWAYS-REDUCE SIGN CONTROL
# ============================================================

reduce_images = int(
    (
        true_structural_delta
        <
        0
    ).sum()
)

expand_images = int(
    (
        true_structural_delta
        >
        0
    ).sum()
)

nonzero_images = (
    reduce_images
    +
    expand_images
)

always_reduce_sign_acc = (
    reduce_images
    /
    nonzero_images
)

always_expand_sign_acc = (
    expand_images
    /
    nonzero_images
)

print()
print("=" * 110)
print("STRUCTURAL SIGN CONTROLS")
print("=" * 110)

print(
    "REDUCE images:",
    reduce_images
)

print(
    "EXPAND images:",
    expand_images
)

print(
    "Always-REDUCE sign accuracy:",
    always_reduce_sign_acc
)

print(
    "Always-EXPAND sign accuracy:",
    always_expand_sign_acc
)


# ============================================================
# SAVE
# ============================================================

out = (
    V4_ROOT
    /
    "count_calibration_controls.csv"
)

result.to_csv(
    out,
    index=False,
)

print()
print(
    "Saved:",
    out
)

print(
    "TEST was NOT accessed."
)
