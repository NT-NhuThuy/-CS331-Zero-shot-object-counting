#!/usr/bin/env python3

from pathlib import Path
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd

from PIL import Image

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = Path(__file__).resolve().parents[1]

COUNTGD_ROOT = (
    ROOT
    / "third_party"
    / "CountGDPlusPlus"
)

META = (
    ROOT
    / "generated"
    / "joint_semantic_counting_v1"
    / "lvis_semantic_dev_pairs_v1.csv"
)

IMAGE_ROOT = (
    ROOT
    / "data"
    / "lvis_v1"
    / "images"
    / "semantic_v1"
    / "val"
)


LVIS_ANN = (
    ROOT
    / "data"
    / "lvis_v1"
    / "annotations"
    / "lvis_v1_val.json"
)

FROZEN_SPLIT_MANIFEST = (
    ROOT
    / "generated"
    / "joint_semantic_counting_v1"
    / "lvis_semantic_dev_test_v1_manifest.json"
)

EXPECTED_SPLIT_MANIFEST_SHA = (
    "ba8318da534edf41bf7d9c47ff1e6bca"
    "c3180b7e6fd84ed26c82beec8b3550ba"
)

OUT_ROOT = (
    ROOT
    / "outputs"
    / "joint_semantic_counting_v1"
    / "s0_countgd_dev_v1"
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            x = f.read(
                1024 * 1024
            )

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def safe_auc(y, score):

    y = np.asarray(y)
    score = np.asarray(score)

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(
        roc_auc_score(
            y,
            score,
        )
    )


def safe_ap(y, score):

    y = np.asarray(y)
    score = np.asarray(score)

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(
        average_precision_score(
            y,
            score,
        )
    )


def load_countgd():

    sys.path.insert(
        0,
        str(COUNTGD_ROOT),
    )

    import app as countgd_app

    args = (
        countgd_app
        .get_args_parser()
        .parse_args([])
    )

    device = (
        countgd_app
        .get_device()
    )

    old_cwd = os.getcwd()

    try:

        os.chdir(
            COUNTGD_ROOT
        )

        args.pretrain_model_path = (
            str(
                COUNTGD_ROOT
                / "checkpoints"
                / "countgd_plusplus.pth"
            )
        )

        args.device = (
            "cuda"
            if device.type == "cuda"
            else
            "cpu"
        )

        model, transform = (
            countgd_app
            .build_model_and_transforms(
                args
            )
        )

    finally:

        os.chdir(
            old_cwd
        )

    model = model.to(
        device
    )

    model.eval()

    return (
        countgd_app,
        model,
        transform,
        device,
    )


def evaluate_metrics(df):

    work = df.copy()

    work[
        "error"
    ] = (
        work["pred_count"]
        -
        work["gt_count"]
    )

    work[
        "abs_error"
    ] = (
        work[
            "error"
        ]
        .abs()
    )

    # --------------------------------------------------------
    # Presence task:
    # ALL 2000 semantic DEV pairs remain valid.
    # --------------------------------------------------------

    pos_all = work[
        work[
            "label_present"
        ]
        ==
        1
    ].copy()

    neg = work[
        work[
            "label_present"
        ]
        ==
        0
    ].copy()

    # --------------------------------------------------------
    # Count task:
    #
    # LVIS categories listed in not_exhaustive_category_ids
    # confirm presence but do NOT provide an exact instance
    # count. Therefore those positive pairs are excluded ONLY
    # from count-error metrics.
    #
    # Verified negatives remain exact GT=0.
    # --------------------------------------------------------

    pos_exact = pos_all[
        pos_all[
            "count_gt_exact"
        ]
        .astype(bool)
    ].copy()

    count_valid = pd.concat(
        [
            pos_exact,
            neg,
        ],
        ignore_index=True,
    )

    y = (
        work[
            "label_present"
        ]
        .astype(int)
        .to_numpy()
    )

    score = (
        work[
            "pred_count"
        ]
        .astype(float)
        .to_numpy()
    )

    pred_presence = (
        score
        >
        0
    ).astype(int)

    present_recall = float(
        pred_presence[
            y == 1
        ].mean()
    )

    absent_rejection = float(
        (
            pred_presence[
                y == 0
            ]
            ==
            0
        ).mean()
    )

    summary = {

        "protocol":
            "S0-A CountGD++ native text-only",

        # ----------------------------------------------------
        # Inventory
        # ----------------------------------------------------

        "num_pairs":
            int(
                len(work)
            ),

        "num_present":
            int(
                len(pos_all)
            ),

        "num_absent":
            int(
                len(neg)
            ),

        "present_exact_count_pairs":
            int(
                len(pos_exact)
            ),

        "present_nonexhaustive_pairs":
            int(
                len(pos_all)
                -
                len(pos_exact)
            ),

        "present_exact_count_fraction":
            float(
                len(pos_exact)
                /
                len(pos_all)
            ),

        "count_valid_pairs":
            int(
                len(count_valid)
            ),

        # ----------------------------------------------------
        # COUNTING — valid exact-count subset only
        # ----------------------------------------------------

        "count_valid_unified_mae":
            float(
                count_valid[
                    "abs_error"
                ].mean()
            ),

        "count_valid_unified_rmse":
            float(
                np.sqrt(
                    np.mean(
                        np.square(
                            count_valid[
                                "error"
                            ]
                        )
                    )
                )
            ),

        "count_valid_unified_exact_accuracy":
            float(
                (
                    count_valid[
                        "pred_count"
                    ]
                    ==
                    count_valid[
                        "gt_count"
                    ]
                ).mean()
            ),

        "count_valid_unified_within1_accuracy":
            float(
                (
                    count_valid[
                        "abs_error"
                    ]
                    <=
                    1
                ).mean()
            ),

        # ----------------------------------------------------
        # PRESENT counting — exact positive pairs only
        # ----------------------------------------------------

        "present_exact_count_mae":
            float(
                pos_exact[
                    "abs_error"
                ].mean()
            ),

        "present_exact_count_rmse":
            float(
                np.sqrt(
                    np.mean(
                        np.square(
                            pos_exact[
                                "error"
                            ]
                        )
                    )
                )
            ),

        "present_exact_count_median_abs_error":
            float(
                pos_exact[
                    "abs_error"
                ].median()
            ),

        "present_exact_count_signed_error":
            float(
                pos_exact[
                    "error"
                ].mean()
            ),

        "present_exact_count_accuracy":
            float(
                (
                    pos_exact[
                        "pred_count"
                    ]
                    ==
                    pos_exact[
                        "gt_count"
                    ]
                ).mean()
            ),

        "present_exact_count_within1_accuracy":
            float(
                (
                    pos_exact[
                        "abs_error"
                    ]
                    <=
                    1
                ).mean()
            ),

        # ----------------------------------------------------
        # ABSENT — all verified negatives
        # ----------------------------------------------------

        "absent_mean_false_count":
            float(
                neg[
                    "pred_count"
                ].mean()
            ),

        "absent_median_false_count":
            float(
                neg[
                    "pred_count"
                ].median()
            ),

        "absent_p90_false_count":
            float(
                neg[
                    "pred_count"
                ].quantile(
                    0.90
                )
            ),

        "absent_max_false_count":
            int(
                neg[
                    "pred_count"
                ].max()
            ),

        "absent_zero_accuracy":
            float(
                (
                    neg[
                        "pred_count"
                    ]
                    ==
                    0
                ).mean()
            ),

        "absent_fraction_gt1":
            float(
                (
                    neg[
                        "pred_count"
                    ]
                    >
                    1
                ).mean()
            ),

        "absent_fraction_gt5":
            float(
                (
                    neg[
                        "pred_count"
                    ]
                    >
                    5
                ).mean()
            ),

        "absent_fraction_gt10":
            float(
                (
                    neg[
                        "pred_count"
                    ]
                    >
                    10
                ).mean()
            ),

        # ----------------------------------------------------
        # SEMANTIC / PRESENCE — ALL 2000 pairs
        # ----------------------------------------------------

        "count_as_presence_auroc":
            safe_auc(
                y,
                score,
            ),

        "count_as_presence_ap":
            safe_ap(
                y,
                score,
            ),

        "native_nonzero_present_recall":
            present_recall,

        "native_zero_absent_rejection":
            absent_rejection,

        "native_presence_balanced_accuracy":
            float(
                0.5
                *
                (
                    present_recall
                    +
                    absent_rejection
                )
            ),
    }

    return (
        work,
        summary,
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 = full frozen semantic DEV",
    )

    ap.add_argument(
        "--show-model-output",
        action="store_true",
    )

    args = ap.parse_args()

    # ========================================================
    # HARD PROTOCOL CHECKS
    # ========================================================

    actual_sha = sha256_file(
        FROZEN_SPLIT_MANIFEST
    )

    if (
        actual_sha
        !=
        EXPECTED_SPLIT_MANIFEST_SHA
    ):

        raise RuntimeError(
            "Frozen semantic DEV/TEST manifest SHA mismatch.\n"
            f"Expected: {EXPECTED_SPLIT_MANIFEST_SHA}\n"
            f"Actual:   {actual_sha}"
        )

    if (
        "test"
        in META.name.lower()
    ):

        raise RuntimeError(
            "Refusing to access semantic TEST."
        )

    df = pd.read_csv(
        META
    )

    # ========================================================
    # LVIS COUNT-EXACTNESS MASK
    #
    # Presence labels remain valid for every semantic pair.
    # Positive count labels are exact only when the queried
    # category is NOT listed in not_exhaustive_category_ids.
    #
    # Verified negatives are exact GT=0.
    # ========================================================

    with open(
        LVIS_ANN,
        "r",
    ) as f:

        lvis = json.load(f)

    notex_by_image = {
        int(img["id"]):
            set(
                int(x)
                for x in img.get(
                    "not_exhaustive_category_ids",
                    [],
                )
            )

        for img in lvis[
            "images"
        ]
    }

    df[
        "count_gt_exact"
    ] = [
        (
            int(label) == 0
            or
            int(category_id)
            not in
            notex_by_image[
                int(image_id)
            ]
        )

        for (
            image_id,
            category_id,
            label,
        )
        in zip(
            df[
                "image_id"
            ],
            df[
                "category_id"
            ],
            df[
                "label_present"
            ],
        )
    ]

    del lvis

    required = {
        "image_id",
        "file_name",
        "query",
        "label_present",
        "gt_count",
    }

    missing = (
        required
        -
        set(
            df.columns
        )
    )

    if missing:

        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
        )

    if len(df) != 2000:

        raise RuntimeError(
            f"Frozen DEV must contain 2000 pairs, got {len(df)}."
        )

    if (
        int(
            (
                df[
                    "label_present"
                ]
                ==
                1
            ).sum()
        )
        !=
        1000
        or
        int(
            (
                df[
                    "label_present"
                ]
                ==
                0
            ).sum()
        )
        !=
        1000
    ):

        raise RuntimeError(
            "Frozen DEV class balance mismatch."
        )

    if args.limit > 0:

        eval_df = (
            df
            .head(
                args.limit
            )
            .copy()
            .reset_index(
                drop=True
            )
        )

        suffix = (
            f"_smoke{args.limit}"
        )

    else:

        eval_df = (
            df
            .copy()
            .reset_index(
                drop=True
            )
        )

        suffix = ""

    print("=" * 100)
    print("S0-A COUNTGD++ NATIVE — SEMANTIC DEV")
    print("=" * 100)

    print(
        "Frozen manifest SHA:",
        actual_sha,
    )

    print(
        "Metadata:",
        META,
    )

    print(
        "Image root:",
        IMAGE_ROOT,
    )

    print(
        "Pairs:",
        len(eval_df),
    )

    print()
    print(
        "Loading frozen CountGD++..."
    )

    (
        countgd_app,
        model,
        transform,
        device,
    ) = load_countgd()

    print(
        "Device:",
        device,
    )

    print(
        "Checkpoint:",
        COUNTGD_ROOT
        / "checkpoints"
        / "countgd_plusplus.pth",
    )

    print()
    print(
        "Protocol: TEXT ONLY"
    )

    print(
        "Positive visual exemplars: NONE"
    )

    print(
        "Negative prompts: NONE"
    )

    print(
        "Count = len(app.py filtered boxes)"
    )

    rows = []

    for i, row in (
        eval_df.iterrows()
    ):

        image_path = (
            IMAGE_ROOT
            /
            str(
                row[
                    "file_name"
                ]
            )
        )

        if not image_path.exists():

            raise FileNotFoundError(
                image_path
            )

        image = (
            Image
            .open(
                image_path
            )
            .convert(
                "RGB"
            )
        )

        query = str(
            row[
                "query"
            ]
        )

        # EXACT text-only protocol already used in repo.
        positive_prompts = {
            "image":
                image,

            "points":
                [],
        }

        if args.show_model_output:

            boxes, scores = (
                countgd_app.predict(
                    model,
                    transform,
                    image,
                    query,
                    positive_prompts,
                    [],
                    [],
                    device,
                )
            )

        else:

            # app.py prints exemplar tensors every call.
            # Suppress stdout only; computation is untouched.
            with contextlib.redirect_stdout(
                io.StringIO()
            ):

                boxes, scores = (
                    countgd_app.predict(
                        model,
                        transform,
                        image,
                        query,
                        positive_prompts,
                        [],
                        [],
                        device,
                    )
                )

        pred_count = int(
            len(
                boxes
            )
        )

        scores_np = np.asarray(
            scores,
            dtype=float,
        ).reshape(-1)

        rows.append(
            {
                "sample_index":
                    int(i),

                "image_id":
                    int(
                        row[
                            "image_id"
                        ]
                    ),

                "file_name":
                    str(
                        row[
                            "file_name"
                        ]
                    ),

                "query":
                    query,

                "category_id":
                    int(
                        row[
                            "category_id"
                        ]
                    ),

                "category_name":
                    str(
                        row[
                            "category_name"
                        ]
                    ),

                "label_present":
                    int(
                        row[
                            "label_present"
                        ]
                    ),

                "gt_count":
                    int(
                        row[
                            "gt_count"
                        ]
                    ),

                "count_gt_exact":
                    bool(
                        row[
                            "count_gt_exact"
                        ]
                    ),

                "pred_count":
                    pred_count,

                "mean_score":
                    (
                        float(
                            scores_np.mean()
                        )
                        if len(
                            scores_np
                        )
                        else
                        0.0
                    ),

                "max_score":
                    (
                        float(
                            scores_np.max()
                        )
                        if len(
                            scores_np
                        )
                        else
                        0.0
                    ),
            }
        )

        if (
            (i + 1) % 10 == 0
            or
            i + 1
            ==
            len(
                eval_df
            )
        ):

            print(
                f"[{i+1}/{len(eval_df)}] "
                f"{row['file_name']} | "
                f"{query} | "
                f"GT={int(row['gt_count'])} "
                f"PRED={pred_count}",
                flush=True,
            )

    pred = pd.DataFrame(
        rows
    )

    scored, summary = (
        evaluate_metrics(
            pred
        )
    )

    summary[
        "semantic_split_manifest_sha256"
    ] = actual_sha

    summary[
        "dev_pairs_sha256"
    ] = sha256_file(
        META
    )

    summary[
        "countgd_checkpoint_sha256"
    ] = sha256_file(
        COUNTGD_ROOT
        / "checkpoints"
        / "countgd_plusplus.pth"
    )

    summary[
        "semantic_test_accessed"
    ] = False

    summary[
        "limit"
    ] = int(
        args.limit
    )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pred_path = (
        OUT_ROOT
        /
        f"countgd_dev_predictions_v1{suffix}.csv"
    )

    summary_path = (
        OUT_ROOT
        /
        f"countgd_dev_summary_v1{suffix}.json"
    )

    scored.to_csv(
        pred_path,
        index=False,
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        +
        "\n"
    )

    print()
    print("=" * 100)
    print("S0-A SUMMARY")
    print("=" * 100)

    for k, v in (
        summary.items()
    ):

        if isinstance(
            v,
            float,
        ):

            print(
                f"{k:40s}: "
                f"{v:.6f}"
            )

        else:

            print(
                f"{k:40s}: "
                f"{v}"
            )

    print()
    print(
        "Predictions:",
        pred_path,
    )

    print(
        "Summary:",
        summary_path,
    )

    print()
    print(
        "SEMANTIC TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
