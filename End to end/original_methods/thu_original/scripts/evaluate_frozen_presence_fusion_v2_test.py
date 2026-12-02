#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


ROOT = Path(".").resolve()

FROZEN = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "frozen_fusion_v2"
)

TEST = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "official_test_v2"
)

CLIP_DEV_SUMMARY = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_baseline_v1/"
    "summary.json"
)

MODEL_PATH = (
    FROZEN /
    "presence_fusion_v2.joblib"
)

PARAM_PATH = (
    FROZEN /
    "presence_fusion_v2_parameters.npz"
)

MANIFEST_PATH = (
    FROZEN /
    "manifest.json"
)

SEAL_PATH = (
    TEST /
    "PRE_TEST_SEAL.json"
)

CLIP_TEST_PATH = (
    TEST /
    "test_clip_scores.csv"
)

COUNTGD_TEST_PATH = (
    TEST /
    "test_countgd_features.csv"
)


# ============================================================
# FROZEN HASHES
# ============================================================

EXPECTED_MODEL_SHA = (
    "3e73e5fff4fbf1cac6806bb99cca94fcbc52fc287e36702794c2724e8041a22a"
)

EXPECTED_PARAM_SHA = (
    "6e57929b92b4e4b9e618237057cb7f34a5e18f1b4585f946edc4e43d64c8a906"
)

EXPECTED_MANIFEST_SHA = (
    "9764293cea331498933df7576615fbcd29bbfae182ce6cfe0c0abb294bba400b"
)

EXPECTED_TEST_DATASET_SHA = (
    "7bc6800d0d9a7a06ad332e69f5381cd88c9e3bd436fa0b8ea94d28f628437509"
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


def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def check_file(path, name):

    if not Path(path).is_file():

        raise FileNotFoundError(
            f"Missing {name}: {path}"
        )


def main():

    print("=" * 105)
    print(
        "OFFICIAL TEST — FROZEN PRESENCE FUSION V2"
    )
    print("=" * 105)

    # ========================================================
    # INPUT EXISTENCE
    # ========================================================

    for path, name in [
        (
            MODEL_PATH,
            "frozen model",
        ),
        (
            PARAM_PATH,
            "frozen parameters",
        ),
        (
            MANIFEST_PATH,
            "frozen manifest",
        ),
        (
            SEAL_PATH,
            "pre-test seal",
        ),
        (
            CLIP_DEV_SUMMARY,
            "CLIP development summary",
        ),
        (
            CLIP_TEST_PATH,
            "TEST CLIP features",
        ),
        (
            COUNTGD_TEST_PATH,
            "TEST CountGD features",
        ),
    ]:

        check_file(
            path,
            name,
        )

    # ========================================================
    # VERIFY FROZEN ARTIFACTS
    # ========================================================

    actual_model_sha = sha256(
        MODEL_PATH
    )

    actual_param_sha = sha256(
        PARAM_PATH
    )

    actual_manifest_sha = sha256(
        MANIFEST_PATH
    )

    print()
    print("Frozen artifact verification")

    print(
        " model SHA    :",
        actual_model_sha,
    )

    print(
        " params SHA   :",
        actual_param_sha,
    )

    print(
        " manifest SHA :",
        actual_manifest_sha,
    )

    assert (
        actual_model_sha
        ==
        EXPECTED_MODEL_SHA
    ), "Frozen model SHA mismatch"

    assert (
        actual_param_sha
        ==
        EXPECTED_PARAM_SHA
    ), "Frozen parameter SHA mismatch"

    assert (
        actual_manifest_sha
        ==
        EXPECTED_MANIFEST_SHA
    ), "Frozen manifest SHA mismatch"

    manifest = json.loads(
        MANIFEST_PATH.read_text()
    )

    if (
        manifest.get("status")
        !=
        "FROZEN_BEFORE_TEST"
    ):

        raise RuntimeError(
            "Manifest is not FROZEN_BEFORE_TEST"
        )

    # ========================================================
    # VERIFY PRE-TEST SEAL
    # ========================================================

    seal = json.loads(
        SEAL_PATH.read_text()
    )

    if (
        seal.get(
            "test_dataset_sha256"
        )
        !=
        EXPECTED_TEST_DATASET_SHA
    ):

        raise RuntimeError(
            "TEST dataset SHA in seal mismatch"
        )

    print()
    print(
        "Pre-test seal          : PASS"
    )

    print(
        "TEST dataset SHA256    :",
        seal[
            "test_dataset_sha256"
        ],
    )

    # ========================================================
    # LOAD FROZEN PARAMETERS
    # ========================================================

    params = np.load(
        PARAM_PATH,
        allow_pickle=False,
    )

    frozen_features = [
        str(x)
        for x in params[
            "feature_names"
        ].tolist()
    ]

    if (
        frozen_features
        !=
        FEATURES
    ):

        raise RuntimeError(
            "Frozen feature order mismatch"
        )

    threshold = float(
        params[
            "threshold"
        ][0]
    )

    manifest_threshold = float(
        manifest[
            "operating_point"
        ][
            "threshold"
        ]
    )

    if not np.isclose(
        threshold,
        manifest_threshold,
        rtol=0.0,
        atol=1e-12,
    ):

        raise RuntimeError(
            "Threshold mismatch between "
            "NPZ and manifest"
        )

    print()
    print(
        "Frozen Fusion threshold:",
        f"{threshold:.12f}",
    )

    # ========================================================
    # LOAD EXACT FROZEN CLIP DEVELOPMENT THRESHOLD
    # ========================================================

    clip_dev = json.loads(
        CLIP_DEV_SUMMARY.read_text()
    )

    clip_threshold = float(
        clip_dev[
            "threshold"
        ]
    )

    print(
        "Frozen CLIP threshold  :",
        f"{clip_threshold:.12f}",
    )

    # ========================================================
    # LOAD OFFICIAL TEST FEATURES
    # ========================================================

    clip = pd.read_csv(
        CLIP_TEST_PATH
    )

    cgd = pd.read_csv(
        COUNTGD_TEST_PATH
    )

    if len(clip) != 1301:

        raise RuntimeError(
            f"CLIP rows={len(clip)}, "
            "expected 1301"
        )

    if len(cgd) != 1301:

        raise RuntimeError(
            f"CountGD rows={len(cgd)}, "
            "expected 1301"
        )

    if clip[
        "pair_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate pair_id in CLIP TEST"
        )

    if cgd[
        "pair_id"
    ].duplicated().any():

        raise RuntimeError(
            "Duplicate pair_id in CountGD TEST"
        )

    clip_small = clip[
        [
            "pair_id",
            "clip_cosine",
        ]
    ].copy()

    df = cgd.merge(
        clip_small,
        on="pair_id",
        how="inner",
        validate="one_to_one",
    )

    if len(df) != 1301:

        raise RuntimeError(
            f"Merged TEST rows={len(df)}, "
            "expected 1301"
        )

    y = (
        df[
            "presence_label"
        ]
        .astype(int)
        .to_numpy()
    )

    n_pos = int(
        np.sum(
            y == 1
        )
    )

    n_neg = int(
        np.sum(
            y == 0
        )
    )

    if n_pos != 1190:

        raise RuntimeError(
            f"Expected 1190 present, "
            f"got {n_pos}"
        )

    if n_neg != 111:

        raise RuntimeError(
            f"Expected 111 absent, "
            f"got {n_neg}"
        )

    X = (
        df[
            FEATURES
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    if not np.isfinite(X).all():

        raise RuntimeError(
            "Non-finite TEST features"
        )

    print()
    print(
        "TEST pairs              :",
        len(df),
    )

    print(
        "Verified present        :",
        n_pos,
    )

    print(
        "Verified hard absent    :",
        n_neg,
    )

    # ========================================================
    # LOAD FROZEN MODEL
    #
    # IMPORTANT:
    # NO fit()
    # NO calibration
    # NO threshold selection
    # ========================================================

    model = joblib.load(
        MODEL_PATH
    )

    fusion_score = (
        model.predict_proba(
            X
        )[:, 1]
    )

    fusion_pred = (
        fusion_score
        >=
        threshold
    ).astype(
        np.int64
    )

    # ========================================================
    # FUSION V2 METRICS
    # ========================================================

    pos = (
        y == 1
    )

    neg = (
        y == 0
    )

    fusion_auc = float(
        roc_auc_score(
            y,
            fusion_score,
        )
    )

    fusion_ap = float(
        average_precision_score(
            y,
            fusion_score,
        )
    )

    fusion_positive_recall = float(
        np.mean(
            fusion_pred[
                pos
            ]
            ==
            1
        )
    )

    fusion_absent_rejection = float(
        np.mean(
            fusion_pred[
                neg
            ]
            ==
            0
        )
    )

    fusion_absent_fpr = float(
        np.mean(
            fusion_pred[
                neg
            ]
            ==
            1
        )
    )

    (
        tn,
        fp,
        fn,
        tp,
    ) = confusion_matrix(
        y,
        fusion_pred,
        labels=[
            0,
            1,
        ],
    ).ravel()

    print()
    print("=" * 105)
    print(
        "PRESENCE FUSION V2 — OFFICIAL TEST"
    )
    print("=" * 105)

    print(
        "ROC-AUC                :",
        f"{fusion_auc:.6f}",
    )

    print(
        "AP                     :",
        f"{fusion_ap:.6f}",
    )

    print(
        "Positive recall        :",
        f"{100*fusion_positive_recall:.3f}%",
    )

    print(
        "Hard-absent rejection  :",
        f"{100*fusion_absent_rejection:.3f}%",
    )

    print(
        "Hard-absent pass/FPR   :",
        f"{100*fusion_absent_fpr:.3f}%",
    )

    print(
        "TN / FP / FN / TP      :",
        int(tn),
        int(fp),
        int(fn),
        int(tp),
    )

    # ========================================================
    # FROZEN CLIP REFERENCE
    # ========================================================

    clip_score = (
        df[
            "clip_cosine"
        ]
        .to_numpy(
            dtype=np.float64
        )
    )

    clip_pred = (
        clip_score
        >=
        clip_threshold
    ).astype(
        np.int64
    )

    clip_auc = float(
        roc_auc_score(
            y,
            clip_score,
        )
    )

    clip_ap = float(
        average_precision_score(
            y,
            clip_score,
        )
    )

    clip_positive_recall = float(
        np.mean(
            clip_pred[
                pos
            ]
            ==
            1
        )
    )

    clip_absent_rejection = float(
        np.mean(
            clip_pred[
                neg
            ]
            ==
            0
        )
    )

    clip_absent_fpr = float(
        np.mean(
            clip_pred[
                neg
            ]
            ==
            1
        )
    )

    (
        clip_tn,
        clip_fp,
        clip_fn,
        clip_tp,
    ) = confusion_matrix(
        y,
        clip_pred,
        labels=[
            0,
            1,
        ],
    ).ravel()

    print()
    print("=" * 105)
    print(
        "FROZEN CLIP REFERENCE — OFFICIAL TEST"
    )
    print("=" * 105)

    print(
        "ROC-AUC                :",
        f"{clip_auc:.6f}",
    )

    print(
        "AP                     :",
        f"{clip_ap:.6f}",
    )

    print(
        "Positive recall        :",
        f"{100*clip_positive_recall:.3f}%",
    )

    print(
        "Hard-absent rejection  :",
        f"{100*clip_absent_rejection:.3f}%",
    )

    print(
        "Hard-absent pass/FPR   :",
        f"{100*clip_absent_fpr:.3f}%",
    )

    print(
        "TN / FP / FN / TP      :",
        int(clip_tn),
        int(clip_fp),
        int(clip_fn),
        int(clip_tp),
    )

    # ========================================================
    # DELTA VS CLIP
    # ========================================================

    print()
    print("=" * 105)
    print(
        "FUSION V2 DELTA VS FROZEN CLIP"
    )
    print("=" * 105)

    print(
        "Δ ROC-AUC              :",
        f"{fusion_auc - clip_auc:+.6f}",
    )

    print(
        "Δ Positive recall (pp) :",
        f"{100*(fusion_positive_recall - clip_positive_recall):+.3f}",
    )

    print(
        "Δ Hard rejection (pp)  :",
        f"{100*(fusion_absent_rejection - clip_absent_rejection):+.3f}",
    )

    # ========================================================
    # SAVE OFFICIAL TEST PREDICTIONS
    # ========================================================

    out = df.copy()

    out[
        "presence_score_fusion_v2"
    ] = fusion_score

    out[
        "presence_prediction_fusion_v2"
    ] = fusion_pred

    out[
        "presence_prediction_clip"
    ] = clip_pred

    prediction_path = (
        TEST /
        "official_test_predictions.csv"
    )

    out.to_csv(
        prediction_path,
        index=False,
    )

    summary = {
        "status":
            "OFFICIAL_TEST_COMPLETED",

        "protocol":
            {
                "post_test_fit":
                    False,

                "post_test_calibration":
                    False,

                "post_test_threshold_selection":
                    False,

                "fusion_threshold":
                    threshold,

                "clip_threshold":
                    clip_threshold,
            },

        "dataset":
            {
                "pairs":
                    1301,

                "verified_present":
                    1190,

                "verified_hard_absent":
                    111,

                "test_dataset_sha256":
                    EXPECTED_TEST_DATASET_SHA,
            },

        "fusion_v2":
            {
                "roc_auc":
                    fusion_auc,

                "ap":
                    fusion_ap,

                "positive_recall":
                    fusion_positive_recall,

                "hard_absent_rejection":
                    fusion_absent_rejection,

                "hard_absent_fpr":
                    fusion_absent_fpr,

                "tn":
                    int(tn),

                "fp":
                    int(fp),

                "fn":
                    int(fn),

                "tp":
                    int(tp),
            },

        "clip_reference":
            {
                "roc_auc":
                    clip_auc,

                "ap":
                    clip_ap,

                "positive_recall":
                    clip_positive_recall,

                "hard_absent_rejection":
                    clip_absent_rejection,

                "hard_absent_fpr":
                    clip_absent_fpr,

                "tn":
                    int(clip_tn),

                "fp":
                    int(clip_fp),

                "fn":
                    int(clip_fn),

                "tp":
                    int(clip_tp),
            },

        "delta_fusion_minus_clip":
            {
                "roc_auc":
                    fusion_auc
                    -
                    clip_auc,

                "positive_recall":
                    fusion_positive_recall
                    -
                    clip_positive_recall,

                "hard_absent_rejection":
                    fusion_absent_rejection
                    -
                    clip_absent_rejection,
            },

        "important_note":
            (
                "The 111 absent pairs are "
                "human-verified hard-mined "
                "challenge negatives. "
                "Hard-absent FPR/rejection "
                "must not be interpreted as "
                "an unbiased estimate over "
                "random absent queries."
            ),

        "post_test_tuning_allowed":
            False,
    }

    summary_path = (
        TEST /
        "official_test_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("=" * 105)
    print(
        "OFFICIAL TEST COMPLETE"
    )
    print("=" * 105)

    print(
        "Predictions:",
        prediction_path,
    )

    print(
        "Summary    :",
        summary_path,
    )

    print()

    print(
        "POST-TEST TUNING: FORBIDDEN"
    )


if __name__ == "__main__":
    main()
