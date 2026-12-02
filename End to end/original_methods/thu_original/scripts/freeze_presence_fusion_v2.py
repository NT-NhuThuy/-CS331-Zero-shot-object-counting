#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import joblib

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
    "frozen_fusion_v2"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


FEATURES = [
    "clip_cosine",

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


TRAIN_RECALL_TARGET = 0.9975

EXPECTED_THRESHOLD = 0.06150316

EXPECTED_VAL_AUC = 0.935085

EXPECTED_VAL_AP = 0.925443

EXPECTED_VAL_RECALL = 0.989891

EXPECTED_VAL_HARD_REJECTION = 0.552100


def sha256(path):

    path = Path(path)

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(
            lambda:
                f.read(1024 * 1024),
            b"",
        ):

            h.update(block)

    return h.hexdigest()


def load_split(split):

    cgd_path = (
        CGD /
        f"{split}_features.csv"
    )

    clip_path = (
        CLIP /
        f"{split}_clip_scores.csv"
    )

    cgd = pd.read_csv(
        cgd_path
    )

    clip = pd.read_csv(
        clip_path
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
        df[
            "presence_label"
        ]
        .astype(int)
    )

    return (
        df,
        cgd_path,
        clip_path,
    )


def metrics(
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
        "auc":
            float(
                roc_auc_score(
                    y,
                    scores,
                )
            ),

        "ap":
            float(
                average_precision_score(
                    y,
                    scores,
                )
            ),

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
    }


def check_close(
    name,
    actual,
    expected,
    tol=1e-4,
):

    diff = abs(
        actual -
        expected
    )

    print(
        f"{name:28s}: "
        f"{actual:.8f} "
        f"(expected ~{expected:.8f})"
    )

    if diff > tol:

        raise RuntimeError(
            f"{name} reproduction "
            f"failed: diff={diff}"
        )


def main():

    print("=" * 100)
    print(
        "FREEZE PRESENCE FUSION V2"
    )
    print("=" * 100)

    print(
        "TEST ACCESSED: NO"
    )

    train, train_cgd, train_clip = (
        load_split(
            "train"
        )
    )

    val, val_cgd, val_clip = (
        load_split(
            "val"
        )
    )

    X_train = (
        train[
            FEATURES
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    X_val = (
        val[
            FEATURES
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

    model = Pipeline(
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

    model.fit(
        X_train,
        y_train,
    )

    train_scores = (
        model.predict_proba(
            X_train
        )[:, 1]
    )

    val_scores = (
        model.predict_proba(
            X_val
        )[:, 1]
    )

    train_pos_scores = (
        train_scores[
            y_train == 1
        ]
    )

    threshold = float(
        np.quantile(
            train_pos_scores,
            1.0 -
            TRAIN_RECALL_TARGET,
        )
    )

    val_m = metrics(
        val,
        val_scores,
        threshold,
    )

    print()
    print(
        "Reproducing selected "
        "VAL operating point..."
    )
    print()

    check_close(
        "threshold",
        threshold,
        EXPECTED_THRESHOLD,
    )

    check_close(
        "VAL AUC",
        val_m["auc"],
        EXPECTED_VAL_AUC,
    )

    check_close(
        "VAL AP",
        val_m["ap"],
        EXPECTED_VAL_AP,
    )

    check_close(
        "VAL positive recall",
        val_m[
            "positive_recall"
        ],
        EXPECTED_VAL_RECALL,
    )

    check_close(
        "VAL hard rejection",
        val_m[
            "hard_negative_rejection"
        ],
        EXPECTED_VAL_HARD_REJECTION,
    )

    # ========================================================
    # SAVE EXACT MODEL
    # ========================================================

    model_path = (
        OUT /
        "presence_fusion_v2.joblib"
    )

    joblib.dump(
        model,
        model_path,
    )

    scaler = (
        model.named_steps[
            "scale"
        ]
    )

    lr = (
        model.named_steps[
            "lr"
        ]
    )

    np.savez(
        OUT /
        "presence_fusion_v2_parameters.npz",

        feature_names=
            np.asarray(
                FEATURES
            ),

        scaler_mean=
            scaler.mean_,

        scaler_scale=
            scaler.scale_,

        coef=
            lr.coef_,

        intercept=
            lr.intercept_,

        threshold=
            np.asarray(
                [threshold],
                dtype=np.float64,
            ),
    )

    # ========================================================
    # VALIDATION PREDICTIONS
    # ========================================================

    val_out = val[
        [
            "pair_id",
            "file_name",
            "source_class",
            "query",
            "pair_type",
            "presence_label",
        ]
    ].copy()

    val_out[
        "presence_score_fusion_v2"
    ] = val_scores

    val_out[
        "decision_present"
    ] = (
        val_scores
        >=
        threshold
    ).astype(int)

    val_out.to_csv(
        OUT /
        "val_predictions_frozen.csv",
        index=False,
    )

    # ========================================================
    # MANIFEST
    # ========================================================

    source_files = {
        "train_countgd":
            train_cgd,

        "train_clip":
            train_clip,

        "val_countgd":
            val_cgd,

        "val_clip":
            val_clip,

        "probe_script":
            ROOT /
            "scripts/"
            "probe_presence_clip_countgd_v2.py",

        "operating_point_script":
            ROOT /
            "scripts/"
            "analyze_presence_v2_operating_points.py",

        "freeze_script":
            ROOT /
            "scripts/"
            "freeze_presence_fusion_v2.py",
    }

    source_hashes = {}

    for name, path in (
        source_files.items()
    ):

        source_hashes[
            name
        ] = {
            "path":
                str(
                    Path(path)
                    .resolve()
                ),

            "sha256":
                sha256(
                    path
                ),
        }

    manifest = {
        "method_name":
            "Presence Fusion V2",

        "status":
            "FROZEN_BEFORE_TEST",

        "test_accessed":
            False,

        "feature_order":
            FEATURES,

        "classifier":
            {
                "scaler":
                    "StandardScaler",

                "model":
                    "LogisticRegression",

                "C":
                    1.0,

                "solver":
                    "lbfgs",

                "max_iter":
                    5000,

                "random_state":
                    42,
            },

        "operating_point":
            {
                "selection_split":
                    "VAL",

                "train_positive_recall_target":
                    TRAIN_RECALL_TARGET,

                "threshold":
                    threshold,

                "threshold_source":
                    (
                        "TRAIN positive "
                        "score quantile only"
                    ),
            },

        "precommitted_acceptance_rule":
            {
                "min_val_positive_recall":
                    0.98,

                "min_val_hard_negative_rejection":
                    0.51,
            },

        "frozen_validation_metrics":
            val_m,

        "comparison":
            {
                "clip_val_auc":
                    0.908252,

                "clip_val_positive_recall":
                    0.982893,

                "clip_val_hard_rejection":
                    0.460342,

                "fusion_val_auc":
                    val_m[
                        "auc"
                    ],

                "fusion_val_positive_recall":
                    val_m[
                        "positive_recall"
                    ],

                "fusion_val_hard_rejection":
                    val_m[
                        "hard_negative_rejection"
                    ],
            },

        "source_hashes":
            source_hashes,
    }

    manifest_path = (
        OUT /
        "manifest.json"
    )

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
        )
    )

    freeze_note = (
        "PRESENCE FUSION V2 FROZEN BEFORE TEST\n"
        "\n"
        "No architecture, feature, classifier, "
        "threshold, or calibration changes are "
        "permitted after TEST evaluation begins.\n"
        "\n"
        f"threshold={threshold:.12f}\n"
        f"train_recall_target="
        f"{TRAIN_RECALL_TARGET}\n"
        f"val_auc={val_m['auc']:.12f}\n"
        f"val_positive_recall="
        f"{val_m['positive_recall']:.12f}\n"
        f"val_hard_rejection="
        f"{val_m['hard_negative_rejection']:.12f}\n"
        "test_accessed=false\n"
    )

    freeze_path = (
        OUT /
        "FREEZE.txt"
    )

    freeze_path.write_text(
        freeze_note
    )

    # Model hash can only be computed
    # after serialization.
    model_hash = sha256(
        model_path
    )

    param_hash = sha256(
        OUT /
        "presence_fusion_v2_parameters.npz"
    )

    manifest_hash = sha256(
        manifest_path
    )

    print()
    print("=" * 100)
    print(
        "FROZEN ARTIFACTS"
    )
    print("=" * 100)

    print(
        "Model    :",
        model_path
    )

    print(
        "SHA256   :",
        model_hash
    )

    print()

    print(
        "Parameters:",
        OUT /
        "presence_fusion_v2_parameters.npz"
    )

    print(
        "SHA256   :",
        param_hash
    )

    print()

    print(
        "Manifest :",
        manifest_path
    )

    print(
        "SHA256   :",
        manifest_hash
    )

    print()

    print(
        "FREEZE STATUS: PASS"
    )

    print(
        "TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
