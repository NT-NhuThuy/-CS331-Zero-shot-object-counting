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


ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = ROOT / "scripts"
COUNTGD_ROOT = ROOT / "third_party" / "CountGDPlusPlus"

META = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "lvis_semantic_dev_pairs_v1.csv"
)

IMAGE_ROOT = (
    ROOT
    / "data/lvis_v1/images/semantic_v1/val"
)

LVIS_ANN = (
    ROOT
    / "data/lvis_v1/annotations/lvis_v1_val.json"
)

MANIFEST = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "lvis_semantic_dev_test_v1_manifest.json"
)

EXPECTED_MANIFEST_SHA = (
    "ba8318da534edf41bf7d9c47ff1e6bcac3180b7e6fd84ed26c82beec8b3550ba"
)

S0A = (
    ROOT
    / "outputs/joint_semantic_counting_v1"
    / "s0_countgd_dev_v1"
    / "countgd_dev_predictions_v1.csv"
)

EXPECTED_S0A_SHA = (
    "21000bba192d0a31e2ea022a7c633ab8b77aa3c8e2958798b81947ee32b304a2"
)

OUT = (
    ROOT
    / "outputs/joint_semantic_counting_v1"
    / "s0_raw_recoverability_dev_v1"
)


def sha256_file(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            x = f.read(1024 * 1024)

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def iou_matrix(a, b):
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)

    if len(a) == 0 or len(b) == 0:
        return np.zeros(
            (len(a), len(b)),
            dtype=np.float32,
        )

    x1 = np.maximum(
        a[:, None, 0],
        b[None, :, 0],
    )

    y1 = np.maximum(
        a[:, None, 1],
        b[None, :, 1],
    )

    x2 = np.minimum(
        a[:, None, 2],
        b[None, :, 2],
    )

    y2 = np.minimum(
        a[:, None, 3],
        b[None, :, 3],
    )

    iw = np.maximum(
        0.0,
        x2 - x1,
    )

    ih = np.maximum(
        0.0,
        y2 - y1,
    )

    inter = iw * ih

    area_a = (
        np.maximum(
            0.0,
            a[:, 2] - a[:, 0],
        )
        *
        np.maximum(
            0.0,
            a[:, 3] - a[:, 1],
        )
    )

    area_b = (
        np.maximum(
            0.0,
            b[:, 2] - b[:, 0],
        )
        *
        np.maximum(
            0.0,
            b[:, 3] - b[:, 1],
        )
    )

    union = (
        area_a[:, None]
        +
        area_b[None, :]
        -
        inter
    )

    return (
        inter
        /
        np.maximum(
            union,
            1e-8,
        )
    )


def frac(df, col):
    if len(df) == 0:
        return float("nan")

    return float(
        df[col]
        .astype(bool)
        .mean()
    )


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 = all 1000 PRESENT DEV pairs",
    )

    args = ap.parse_args()

    # ========================================================
    # FROZEN INPUT CHECKS
    # ========================================================

    manifest_sha = sha256_file(
        MANIFEST
    )

    if manifest_sha != EXPECTED_MANIFEST_SHA:
        raise RuntimeError(
            "Semantic DEV/TEST manifest SHA mismatch.\n"
            f"Expected: {EXPECTED_MANIFEST_SHA}\n"
            f"Actual:   {manifest_sha}"
        )

    s0a_sha = sha256_file(
        S0A
    )

    if s0a_sha != EXPECTED_S0A_SHA:
        raise RuntimeError(
            "Frozen S0-A prediction SHA mismatch.\n"
            f"Expected: {EXPECTED_S0A_SHA}\n"
            f"Actual:   {s0a_sha}"
        )

    df = pd.read_csv(
        META
    )

    present = (
        df[
            df["label_present"] == 1
        ]
        .copy()
        .reset_index(drop=True)
    )

    if len(present) != 1000:
        raise RuntimeError(
            f"Expected 1000 PRESENT pairs, got {len(present)}"
        )

    baseline = pd.read_csv(
        S0A
    )

    baseline = baseline[
        baseline["label_present"] == 1
    ].copy()

    if len(baseline) != 1000:
        raise RuntimeError(
            "Frozen S0-A positive inventory mismatch."
        )

    baseline_map = {
        (
            int(row.image_id),
            int(row.category_id),
        ):
            int(row.pred_count)

        for _, row in baseline.iterrows()
    }

    if args.limit > 0:
        present = (
            present
            .head(args.limit)
            .copy()
            .reset_index(drop=True)
        )

        suffix = f"_smoke{args.limit}"

    else:
        suffix = ""

    # ========================================================
    # LVIS GT BOXES
    # ========================================================

    print(
        "Loading LVIS annotations..."
    )

    with open(
        LVIS_ANN,
        "r",
    ) as f:
        lvis = json.load(f)

    required_keys = {
        (
            int(row.image_id),
            int(row.category_id),
        )

        for _, row in present.iterrows()
    }

    gt_map = {}

    for ann in lvis["annotations"]:
        key = (
            int(ann["image_id"]),
            int(ann["category_id"]),
        )

        if key not in required_keys:
            continue

        x, y, w, h = [
            float(v)
            for v in ann["bbox"]
        ]

        if w <= 0 or h <= 0:
            continue

        gt_map.setdefault(
            key,
            [],
        ).append(
            [
                x,
                y,
                x + w,
                y + h,
            ]
        )

    del lvis

    # ========================================================
    # LOAD EXACT EXISTING RAW-CAPTURE CODE
    # ========================================================

    sys.path.insert(
        0,
        str(SCRIPTS),
    )

    import audit_raw_countgd_queries as audit

    countgd_app = audit.countgd_app

    app_args = (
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

        app_args.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )

        model, transform = (
            countgd_app
            .build_model_and_transforms(
                app_args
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

    conf_thresh = float(
        getattr(
            countgd_app,
            "CONF_THRESH",
            0.23,
        )
    )

    print()
    print("=" * 100)
    print(
        "S0-C RAW PROPOSAL RECOVERABILITY — SEMANTIC DEV"
    )
    print("=" * 100)

    print(
        "Present pairs:",
        len(present),
    )

    print(
        "Protocol: TEXT ONLY"
    )

    print(
        "Raw capture: BEFORE app.py filtering"
    )

    print(
        "Native CONF_THRESH:",
        conf_thresh,
    )

    print(
        "IoU thresholds: 0.30 / 0.50"
    )

    print(
        "Device:",
        device,
    )

    original_get_boxes = (
        countgd_app
        .get_boxes_from_prediction
    )

    countgd_app.get_boxes_from_prediction = (
        audit.capture_raw_prediction
    )

    rows = []

    try:
        for idx, row in present.iterrows():

            image_id = int(
                row["image_id"]
            )

            category_id = int(
                row["category_id"]
            )

            query = str(
                row["query"]
            )

            key = (
                image_id,
                category_id,
            )

            gt_boxes = np.asarray(
                gt_map.get(
                    key,
                    [],
                ),
                dtype=np.float32,
            )

            if len(gt_boxes) == 0:
                raise RuntimeError(
                    f"No GT boxes for "
                    f"{image_id} / {query}"
                )

            image_path = (
                IMAGE_ROOT
                /
                str(
                    row["file_name"]
                )
            )

            image = (
                Image.open(
                    image_path
                )
                .convert("RGB")
            )

            positive_prompts = (
                audit.make_empty_prompts(
                    image
                )
            )

            audit._CAPTURE.clear()

            with contextlib.redirect_stdout(
                io.StringIO()
            ):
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

            if not audit._CAPTURE:
                raise RuntimeError(
                    "Raw capture failed."
                )

            input_ids = (
                audit._CAPTURE[
                    "input_ids"
                ]
                .numpy()
            )

            logits = (
                audit._CAPTURE[
                    "logits"
                ]
                .numpy()
            )

            boxes_norm = (
                audit._CAPTURE[
                    "boxes"
                ]
                .numpy()
            )

            # ------------------------------------------------
            # Exact same positive/rest token split
            # ------------------------------------------------

            period_positions = np.where(
                input_ids == 1012
            )[0]

            if len(period_positions) == 0:
                raise RuntimeError(
                    f"No '.' token for "
                    f"{image_id} / {query}"
                )

            split_idx = int(
                period_positions[0]
            )

            pos_logits = (
                logits[
                    :,
                    :split_idx + 1,
                ]
            )

            pos_score = (
                pos_logits.max(
                    axis=1
                )
            )

            rest_logits = (
                logits[
                    :,
                    split_idx + 1:,
                ]
            )

            if rest_logits.shape[1] > 0:
                rest_score = (
                    rest_logits.max(
                        axis=1
                    )
                )

            else:
                rest_score = np.zeros(
                    len(pos_score),
                    dtype=np.float32,
                )

            pass_conf = (
                pos_score
                >
                conf_thresh
            )

            pass_stage2 = (
                pos_score
                >
                rest_score
            )

            pass_final = (
                pass_conf
                &
                pass_stage2
            )

            width, height = (
                image.size
            )

            raw_boxes = (
                audit
                .normalized_cxcywh_to_xyxy(
                    boxes_norm,
                    width,
                    height,
                )
            )

            final_boxes = (
                raw_boxes[
                    pass_final
                ]
            )

            derived_native_count = int(
                pass_final.sum()
            )

            frozen_native_count = int(
                baseline_map[
                    key
                ]
            )

            # CRITICAL SANITY CHECK
            if (
                derived_native_count
                !=
                frozen_native_count
            ):
                raise RuntimeError(
                    "Native count mismatch:\n"
                    f"image={image_id}\n"
                    f"query={query}\n"
                    f"derived={derived_native_count}\n"
                    f"frozen={frozen_native_count}"
                )

            raw_iou = iou_matrix(
                raw_boxes,
                gt_boxes,
            )

            final_iou = iou_matrix(
                final_boxes,
                gt_boxes,
            )

            if raw_iou.size:
                proposal_best = (
                    raw_iou.max(
                        axis=1
                    )
                )

                best_idx = int(
                    proposal_best.argmax()
                )

                raw_max_iou = float(
                    proposal_best[
                        best_idx
                    ]
                )

                best_pass_conf = bool(
                    pass_conf[
                        best_idx
                    ]
                )

                best_pass_stage2 = bool(
                    pass_stage2[
                        best_idx
                    ]
                )

                best_pos_score = float(
                    pos_score[
                        best_idx
                    ]
                )

                best_rest_score = float(
                    rest_score[
                        best_idx
                    ]
                )

                gt_best_raw = (
                    raw_iou.max(
                        axis=0
                    )
                )

            else:
                best_idx = -1
                raw_max_iou = 0.0
                best_pass_conf = False
                best_pass_stage2 = False
                best_pos_score = 0.0
                best_rest_score = 0.0

                gt_best_raw = np.zeros(
                    len(gt_boxes),
                    dtype=np.float32,
                )

            if final_iou.size:
                final_max_iou = float(
                    final_iou.max()
                )

                gt_best_final = (
                    final_iou.max(
                        axis=0
                    )
                )

            else:
                final_max_iou = 0.0

                gt_best_final = np.zeros(
                    len(gt_boxes),
                    dtype=np.float32,
                )

            rows.append(
                {
                    "image_id":
                        image_id,

                    "file_name":
                        str(
                            row["file_name"]
                        ),

                    "query":
                        query,

                    "category_id":
                        category_id,

                    "annotated_gt_count":
                        int(
                            len(gt_boxes)
                        ),

                    "raw_num_proposals":
                        int(
                            len(raw_boxes)
                        ),

                    "native_count":
                        frozen_native_count,

                    "native_zero":
                        bool(
                            frozen_native_count
                            ==
                            0
                        ),

                    "raw_max_iou":
                        raw_max_iou,

                    "final_max_iou":
                        final_max_iou,

                    "raw_any_iou30":
                        bool(
                            raw_max_iou >= 0.30
                        ),

                    "raw_any_iou50":
                        bool(
                            raw_max_iou >= 0.50
                        ),

                    "final_any_iou30":
                        bool(
                            final_max_iou >= 0.30
                        ),

                    "final_any_iou50":
                        bool(
                            final_max_iou >= 0.50
                        ),

                    "annotated_gt_recalled_raw_iou30":
                        int(
                            (
                                gt_best_raw >= 0.30
                            ).sum()
                        ),

                    "annotated_gt_recalled_raw_iou50":
                        int(
                            (
                                gt_best_raw >= 0.50
                            ).sum()
                        ),

                    "annotated_gt_recalled_final_iou30":
                        int(
                            (
                                gt_best_final >= 0.30
                            ).sum()
                        ),

                    "annotated_gt_recalled_final_iou50":
                        int(
                            (
                                gt_best_final >= 0.50
                            ).sum()
                        ),

                    "best_raw_target_index":
                        best_idx,

                    "best_raw_target_pass_conf":
                        best_pass_conf,

                    "best_raw_target_pass_stage2":
                        best_pass_stage2,

                    "best_raw_target_pos_score":
                        best_pos_score,

                    "best_raw_target_rest_score":
                        best_rest_score,
                }
            )

            if (
                (idx + 1) % 10 == 0
                or
                idx + 1 == len(present)
            ):
                print(
                    f"[{idx+1}/{len(present)}] "
                    f"{row['file_name']} | "
                    f"{query} | "
                    f"native={frozen_native_count} | "
                    f"raw_best_iou={raw_max_iou:.3f}",
                    flush=True,
                )

    finally:
        countgd_app.get_boxes_from_prediction = (
            original_get_boxes
        )

    result = pd.DataFrame(
        rows
    )

    native_zero = result[
        result["native_zero"]
    ].copy()

    recover50 = native_zero[
        native_zero["raw_any_iou50"]
    ].copy()

    total_gt = int(
        result[
            "annotated_gt_count"
        ].sum()
    )

    summary = {
        "protocol":
            "S0-C CountGD++ raw proposal recoverability",

        "num_present_pairs":
            int(len(result)),

        "native_nonzero_pairs":
            int(
                (
                    ~result["native_zero"]
                ).sum()
            ),

        "native_zero_pairs":
            int(
                result[
                    "native_zero"
                ].sum()
            ),

        "native_nonzero_rate":
            float(
                (
                    ~result["native_zero"]
                ).mean()
            ),

        "raw_pair_any_target_iou30":
            frac(
                result,
                "raw_any_iou30",
            ),

        "raw_pair_any_target_iou50":
            frac(
                result,
                "raw_any_iou50",
            ),

        "native_final_pair_any_target_iou30":
            frac(
                result,
                "final_any_iou30",
            ),

        "native_final_pair_any_target_iou50":
            frac(
                result,
                "final_any_iou50",
            ),

        "native_zero_raw_recoverable_iou30":
            frac(
                native_zero,
                "raw_any_iou30",
            ),

        "native_zero_raw_recoverable_iou50":
            frac(
                native_zero,
                "raw_any_iou50",
            ),

        "annotated_gt_boxes":
            total_gt,

        "annotated_gt_raw_recall_iou30":
            float(
                result[
                    "annotated_gt_recalled_raw_iou30"
                ].sum()
                /
                total_gt
            ),

        "annotated_gt_raw_recall_iou50":
            float(
                result[
                    "annotated_gt_recalled_raw_iou50"
                ].sum()
                /
                total_gt
            ),

        "annotated_gt_native_final_recall_iou30":
            float(
                result[
                    "annotated_gt_recalled_final_iou30"
                ].sum()
                /
                total_gt
            ),

        "annotated_gt_native_final_recall_iou50":
            float(
                result[
                    "annotated_gt_recalled_final_iou50"
                ].sum()
                /
                total_gt
            ),

        "recoverable50_best_target_fail_conf_only":
            float(
                (
                    (
                        ~recover50[
                            "best_raw_target_pass_conf"
                        ].astype(bool)
                    )
                    &
                    (
                        recover50[
                            "best_raw_target_pass_stage2"
                        ].astype(bool)
                    )
                ).mean()
            )
            if len(recover50)
            else float("nan"),

        "recoverable50_best_target_fail_stage2_only":
            float(
                (
                    (
                        recover50[
                            "best_raw_target_pass_conf"
                        ].astype(bool)
                    )
                    &
                    (
                        ~recover50[
                            "best_raw_target_pass_stage2"
                        ].astype(bool)
                    )
                ).mean()
            )
            if len(recover50)
            else float("nan"),

        "recoverable50_best_target_fail_both":
            float(
                (
                    (
                        ~recover50[
                            "best_raw_target_pass_conf"
                        ].astype(bool)
                    )
                    &
                    (
                        ~recover50[
                            "best_raw_target_pass_stage2"
                        ].astype(bool)
                    )
                ).mean()
            )
            if len(recover50)
            else float("nan"),

        "semantic_split_manifest_sha256":
            manifest_sha,

        "frozen_s0a_predictions_sha256":
            s0a_sha,

        "semantic_test_accessed":
            False,

        "limit":
            int(args.limit),
    }

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        OUT
        /
        f"raw_recoverability_dev_v1{suffix}.csv"
    )

    json_path = (
        OUT
        /
        f"raw_recoverability_dev_summary_v1{suffix}.json"
    )

    result.to_csv(
        csv_path,
        index=False,
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
        +
        "\n"
    )

    print()
    print("=" * 100)
    print("S0-C SUMMARY")
    print("=" * 100)

    for k, v in summary.items():
        if isinstance(v, float):
            print(
                f"{k:52s}: {v:.6f}"
            )
        else:
            print(
                f"{k:52s}: {v}"
            )

    print()
    print(
        "CSV:",
        csv_path,
    )

    print(
        "Summary:",
        json_path,
    )

    print()
    print(
        "SEMANTIC TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
