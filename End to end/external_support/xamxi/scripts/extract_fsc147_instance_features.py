#!/usr/bin/env python3

import os
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

# This file already contains the verified CountGD++ raw-output
# and decoder-hs capture utilities.
import audit_decoder_query_embeddings as audit


ROOT = os.path.abspath(".")

COUNTGD_ROOT = os.path.join(
    ROOT,
    "third_party",
    "CountGDPlusPlus",
)

ANNOTATION = (
    "data/fscd147/FSC147_384_V2/"
    "annotations/annotation_FSC147_384.json"
)

IMAGE_ROOT = (
    "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)

META_ROOT = (
    "generated/fsc147_instance_reasoning"
)

DEFAULT_OUT = (
    "outputs/fsc147_instance_reasoning_features"
)

countgd_app = audit.countgd_app


# ============================================================
# GT CONTAINMENT
# ============================================================

def containment_info(
    boxes_xyxy,
    points,
):

    n = len(boxes_xyxy)

    if len(points) == 0:
        return (
            np.zeros(n, dtype=np.int32),
            np.full(n, -1, dtype=np.int32),
        )

    pts = np.asarray(
        points,
        dtype=np.float32,
    )

    px = pts[:, 0][None, :]
    py = pts[:, 1][None, :]

    x0 = boxes_xyxy[:, 0][:, None]
    y0 = boxes_xyxy[:, 1][:, None]

    x1 = boxes_xyxy[:, 2][:, None]
    y1 = boxes_xyxy[:, 3][:, None]

    inside = (
        (px >= x0)
        &
        (px <= x1)
        &
        (py >= y0)
        &
        (py <= y1)
    )

    counts = (
        inside.sum(axis=1)
        .astype(np.int32)
    )

    single_gt = np.full(
        n,
        -1,
        dtype=np.int32,
    )

    one = (
        counts == 1
    )

    if np.any(one):
        single_gt[one] = (
            inside[one]
            .argmax(axis=1)
            .astype(np.int32)
        )

    return (
        counts,
        single_gt,
    )


# ============================================================
# CLEAN SUPERVISION
# ============================================================

def build_instance_labels(
    boxes_xyxy,
    scores,
    inside_counts,
    single_gt_ids,
    points,
    raw_query_indices,
):

    n = len(boxes_xyxy)

    labels = np.full(
        n,
        "AMBIGUOUS",
        dtype=object,
    )

    center_dist_norm_box = np.full(
        n,
        np.nan,
        dtype=np.float32,
    )

    # Any proposal containing multiple GT points is a
    # clean merged example.
    labels[
        inside_counts >= 2
    ] = "MERGED"

    single_indices = np.where(
        inside_counts == 1
    )[0]

    if len(single_indices) == 0:
        return (
            labels,
            center_dist_norm_box,
        )

    points_np = np.asarray(
        points,
        dtype=np.float32,
    )

    # --------------------------------------------------------
    # Calculate normalized proposal-center -> GT distance.
    # --------------------------------------------------------

    for idx in single_indices:

        gt_id = int(
            single_gt_ids[idx]
        )

        box = boxes_xyxy[idx]

        cx = (
            box[0] + box[2]
        ) / 2.0

        cy = (
            box[1] + box[3]
        ) / 2.0

        w = max(
            float(
                box[2] - box[0]
            ),
            1e-6,
        )

        h = max(
            float(
                box[3] - box[1]
            ),
            1e-6,
        )

        diag = max(
            np.hypot(w, h),
            1e-6,
        )

        gx = float(
            points_np[
                gt_id, 0
            ]
        )

        gy = float(
            points_np[
                gt_id, 1
            ]
        )

        d = np.hypot(
            cx - gx,
            cy - gy,
        )

        center_dist_norm_box[
            idx
        ] = float(
            d / diag
        )

    # --------------------------------------------------------
    # For each GT instance:
    #
    # closest-center proposal = ATOMIC representative
    # remaining proposals      = DUPLICATE
    #
    # Tie-break:
    #   1. smaller normalized center distance
    #   2. higher CountGD++ score
    #   3. smaller raw query index
    # --------------------------------------------------------

    gt_to_candidates = {}

    for idx in single_indices:

        gt_id = int(
            single_gt_ids[idx]
        )

        gt_to_candidates.setdefault(
            gt_id,
            [],
        ).append(
            int(idx)
        )

    for gt_id, candidates in (
        gt_to_candidates.items()
    ):

        ordered = sorted(
            candidates,
            key=lambda i: (
                float(
                    center_dist_norm_box[
                        i
                    ]
                ),
                -float(
                    scores[i]
                ),
                int(
                    raw_query_indices[i]
                ),
            ),
        )

        representative = (
            ordered[0]
        )

        labels[
            representative
        ] = "ATOMIC"

        for idx in ordered[1:]:

            labels[
                idx
            ] = "DUPLICATE"

    return (
        labels,
        center_dist_norm_box,
    )


# ============================================================
# SAVE SHARD
# ============================================================

def save_shard(
    out_dir,
    shard_start,
    shard_end,
    embeddings,
    metadata_rows,
    summary,
):

    prefix = (
        f"shard_"
        f"{shard_start:05d}_"
        f"{shard_end - 1:05d}"
    )

    emb_path = (
        out_dir
        /
        f"{prefix}_embeddings.npy"
    )

    meta_path = (
        out_dir
        /
        f"{prefix}_metadata.csv"
    )

    summary_path = (
        out_dir
        /
        f"{prefix}_summary.json"
    )

    emb = np.stack(
        embeddings,
        axis=0,
    ).astype(
        np.float32
    )

    meta = pd.DataFrame(
        metadata_rows
    )

    # Local row index in this shard maps directly to
    # the corresponding embedding row.
    meta.insert(
        0,
        "shard_embedding_index",
        np.arange(
            len(meta),
            dtype=np.int64,
        ),
    )

    np.save(
        emb_path,
        emb,
    )

    meta.to_csv(
        meta_path,
        index=False,
    )

    with open(
        summary_path,
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    return (
        emb_path,
        meta_path,
        summary_path,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    # Deliberately exclude TEST.
    parser.add_argument(
        "--split",
        choices=[
            "train",
            "val",
        ],
        required=True,
    )

    parser.add_argument(
        "--start",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--end",
        type=int,
        default=-1,
        help="-1 = end of split",
    )

    parser.add_argument(
        "--shard-size",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.23,
    )

    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    args = parser.parse_args()

    # ========================================================
    # LOAD METADATA
    # ========================================================

    meta_path = os.path.join(
        META_ROOT,
        f"{args.split}.csv",
    )

    split_df = pd.read_csv(
        meta_path
    )

    total = len(
        split_df
    )

    start = max(
        0,
        args.start,
    )

    if args.end < 0:
        end = total
    else:
        end = min(
            args.end,
            total,
        )

    if start >= end:
        raise ValueError(
            f"Invalid range: "
            f"{start}:{end}"
        )

    threshold_tag = (
        f"threshold_"
        f"{int(round(args.threshold * 100)):03d}"
    )

    out_dir = (
        Path(args.out)
        /
        args.split
        /
        threshold_tag
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "FSC147 INSTANCE-REASONING FEATURE EXTRACTION"
    )
    print("=" * 100)

    print(
        "Split:",
        args.split,
    )

    print(
        "Images total:",
        total,
    )

    print(
        "Range:",
        start,
        "to",
        end - 1,
    )

    print(
        "Threshold:",
        args.threshold,
    )

    print(
        "Shard size:",
        args.shard_size,
    )

    print(
        "Output:",
        out_dir,
    )

    # ========================================================
    # LOAD FSC147 ANNOTATIONS
    # ========================================================

    with open(
        ANNOTATION,
        "r",
    ) as f:

        annotations = (
            json.load(f)
        )

    # ========================================================
    # LOAD FROZEN COUNTGD++
    # ========================================================

    print()
    print(
        "Loading frozen CountGD++..."
    )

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
            "checkpoints/"
            "countgd_plusplus.pth"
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

    # Explicit freeze.
    for p in model.parameters():
        p.requires_grad = False

    print(
        "Device:",
        device,
    )

    # ========================================================
    # VERIFIED RAW OUTPUT / HS CAPTURE
    # ========================================================

    hook_handle = (
        model.class_embed[-1]
        .register_forward_pre_hook(
            audit.decoder_hook
        )
    )

    original_get_boxes = (
        countgd_app
        .get_boxes_from_prediction
    )

    countgd_app.get_boxes_from_prediction = (
        audit.capture_raw_prediction
    )

    # ========================================================
    # SHARD LOOP
    # ========================================================

    try:

        for shard_start in range(
            start,
            end,
            args.shard_size,
        ):

            shard_end = min(
                shard_start
                +
                args.shard_size,
                end,
            )

            prefix = (
                f"shard_"
                f"{shard_start:05d}_"
                f"{shard_end - 1:05d}"
            )

            emb_path = (
                out_dir
                /
                f"{prefix}_embeddings.npy"
            )

            meta_out_path = (
                out_dir
                /
                f"{prefix}_metadata.csv"
            )

            summary_out_path = (
                out_dir
                /
                f"{prefix}_summary.json"
            )

            if (
                args.resume
                and
                emb_path.exists()
                and
                meta_out_path.exists()
                and
                summary_out_path.exists()
            ):

                print()
                print(
                    f"[SKIP] {prefix} "
                    f"already complete"
                )

                continue

            print()
            print(
                "=" * 100
            )

            print(
                f"PROCESSING {prefix}"
            )

            print(
                "=" * 100
            )

            shard_embeddings = []
            shard_rows = []

            image_label_counts = Counter()

            image_count = 0

            for dataset_idx in range(
                shard_start,
                shard_end,
            ):

                row = (
                    split_df.iloc[
                        dataset_idx
                    ]
                )

                file_name = str(
                    row[
                        "file_name"
                    ]
                )

                query = str(
                    row[
                        "query"
                    ]
                )

                expected_gt_count = int(
                    row[
                        "gt_count"
                    ]
                )

                annotation = (
                    annotations[
                        file_name
                    ]
                )

                points = (
                    annotation[
                        "points"
                    ]
                )

                if (
                    len(points)
                    !=
                    expected_gt_count
                ):

                    raise RuntimeError(
                        f"GT mismatch "
                        f"{file_name}: "
                        f"metadata="
                        f"{expected_gt_count}, "
                        f"annotation="
                        f"{len(points)}"
                    )

                image_path = os.path.join(
                    IMAGE_ROOT,
                    file_name,
                )

                image = (
                    Image.open(
                        image_path
                    )
                    .convert(
                        "RGB"
                    )
                )

                # Exactly 3 FSC147 positive exemplars.
                positive_prompts = (
                    audit.make_positive_prompts(
                        image,
                        annotation,
                    )
                )

                audit.RAW_CAPTURE.clear()
                audit.HS_CAPTURE.clear()

                with torch.no_grad():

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

                if not audit.RAW_CAPTURE:

                    raise RuntimeError(
                        f"Raw capture failed: "
                        f"{file_name}"
                    )

                if not audit.HS_CAPTURE:

                    raise RuntimeError(
                        f"HS capture failed: "
                        f"{file_name}"
                    )

                # --------------------------------------------
                # RAW OUTPUTS
                # --------------------------------------------

                input_ids = (
                    audit.RAW_CAPTURE[
                        "input_ids"
                    ]
                    .numpy()
                )

                logits = (
                    audit.RAW_CAPTURE[
                        "logits"
                    ]
                    .numpy()
                )

                boxes_norm = (
                    audit.RAW_CAPTURE[
                        "boxes"
                    ]
                    .numpy()
                )

                hs = (
                    audit.HS_CAPTURE[
                        "hs"
                    ]
                    .numpy()
                )

                if hs.ndim == 3:
                    hs = hs[0]

                if (
                    hs.shape[0]
                    !=
                    logits.shape[0]
                ):

                    raise RuntimeError(
                        f"HS/logit mismatch "
                        f"{file_name}: "
                        f"{hs.shape} vs "
                        f"{logits.shape}"
                    )

                # --------------------------------------------
                # POSITIVE TEXT SCORE
                # --------------------------------------------

                period_positions = (
                    np.where(
                        input_ids
                        ==
                        1012
                    )[0]
                )

                if len(
                    period_positions
                ) == 0:

                    raise RuntimeError(
                        f"No '.' token: "
                        f"{file_name}"
                    )

                split_idx = int(
                    period_positions[0]
                )

                pos_region = (
                    logits[
                        :,
                        : split_idx + 1,
                    ]
                )

                pos_score = (
                    pos_region.max(
                        axis=1
                    )
                )

                if split_idx > 1:

                    content_score = (
                        logits[
                            :,
                            1:split_idx,
                        ]
                        .max(
                            axis=1
                        )
                    )

                else:

                    content_score = (
                        pos_score.copy()
                    )

                # Exact Stage-2 style comparison.
                rest = (
                    logits[
                        :,
                        split_idx + 1:
                    ]
                )

                if rest.shape[1] > 0:

                    rest_score = (
                        rest.max(
                            axis=1
                        )
                    )

                else:

                    rest_score = (
                        np.zeros_like(
                            pos_score
                        )
                    )

                keep = (
                    (
                        pos_score
                        >
                        args.threshold
                    )
                    &
                    (
                        pos_score
                        >
                        rest_score
                    )
                )

                kept = np.where(
                    keep
                )[0]

                # --------------------------------------------
                # PIXEL BOXES
                # --------------------------------------------

                width, height = (
                    image.size
                )

                boxes_xyxy = (
                    audit.cxcywh_to_xyxy(
                        boxes_norm,
                        width,
                        height,
                    )
                )

                kept_boxes_norm = (
                    boxes_norm[
                        kept
                    ]
                )

                kept_boxes_xyxy = (
                    boxes_xyxy[
                        kept
                    ]
                )

                kept_scores = (
                    pos_score[
                        kept
                    ]
                )

                kept_content_scores = (
                    content_score[
                        kept
                    ]
                )

                kept_rest_scores = (
                    rest_score[
                        kept
                    ]
                )

                kept_hs = (
                    hs[
                        kept
                    ]
                )

                # --------------------------------------------
                # GT CONTAINMENT
                # --------------------------------------------

                (
                    inside_counts,
                    single_gt_ids,
                ) = containment_info(
                    kept_boxes_xyxy,
                    points,
                )

                # --------------------------------------------
                # CLEAN LABELS
                # --------------------------------------------

                (
                    labels,
                    center_dist_norm_box,
                ) = build_instance_labels(
                    boxes_xyxy=
                        kept_boxes_xyxy,

                    scores=
                        kept_scores,

                    inside_counts=
                        inside_counts,

                    single_gt_ids=
                        single_gt_ids,

                    points=
                        points,

                    raw_query_indices=
                        kept,
                )

                # --------------------------------------------
                # STORE
                # --------------------------------------------

                for local_i, raw_qi in enumerate(
                    kept
                ):

                    embedding_idx = len(
                        shard_embeddings
                    )

                    shard_embeddings.append(
                        kept_hs[
                            local_i
                        ].astype(
                            np.float32
                        )
                    )

                    bn = (
                        kept_boxes_norm[
                            local_i
                        ]
                    )

                    bp = (
                        kept_boxes_xyxy[
                            local_i
                        ]
                    )

                    label = str(
                        labels[
                            local_i
                        ]
                    )

                    image_label_counts[
                        label
                    ] += 1

                    shard_rows.append(
                        {
                            "split":
                                args.split,

                            "dataset_index":
                                dataset_idx,

                            "file_name":
                                file_name,

                            "query":
                                query,

                            "gt_count":
                                expected_gt_count,

                            "num_exemplars":
                                3,

                            "raw_query_index":
                                int(
                                    raw_qi
                                ),

                            "score":
                                float(
                                    kept_scores[
                                        local_i
                                    ]
                                ),

                            "content_score":
                                float(
                                    kept_content_scores[
                                        local_i
                                    ]
                                ),

                            "rest_score":
                                float(
                                    kept_rest_scores[
                                        local_i
                                    ]
                                ),

                            "cx_norm":
                                float(
                                    bn[0]
                                ),

                            "cy_norm":
                                float(
                                    bn[1]
                                ),

                            "w_norm":
                                float(
                                    bn[2]
                                ),

                            "h_norm":
                                float(
                                    bn[3]
                                ),

                            "x0":
                                float(
                                    bp[0]
                                ),

                            "y0":
                                float(
                                    bp[1]
                                ),

                            "x1":
                                float(
                                    bp[2]
                                ),

                            "y1":
                                float(
                                    bp[3]
                                ),

                            "inside_gt_count":
                                int(
                                    inside_counts[
                                        local_i
                                    ]
                                ),

                            "single_gt_index":
                                int(
                                    single_gt_ids[
                                        local_i
                                    ]
                                ),

                            "center_distance_norm_box":
                                (
                                    float(
                                        center_dist_norm_box[
                                            local_i
                                        ]
                                    )
                                    if np.isfinite(
                                        center_dist_norm_box[
                                            local_i
                                        ]
                                    )
                                    else np.nan
                                ),

                            "instance_label":
                                label,

                            "embedding_index_before_save":
                                embedding_idx,
                        }
                    )

                image_count += 1

                print(
                    f"[{dataset_idx + 1:04d}/"
                    f"{total:04d}] "
                    f"{file_name:>10} | "
                    f"{query:<28} | "
                    f"GT={expected_gt_count:4d} | "
                    f"kept={len(kept):3d} | "
                    f"A={int((labels == 'ATOMIC').sum()):3d} "
                    f"D={int((labels == 'DUPLICATE').sum()):3d} "
                    f"M={int((labels == 'MERGED').sum()):3d} "
                    f"U={int((labels == 'AMBIGUOUS').sum()):3d}"
                )

            if len(
                shard_embeddings
            ) == 0:

                raise RuntimeError(
                    f"No proposals generated "
                    f"in {prefix}"
                )

            summary = {
                "split":
                    args.split,

                "start":
                    shard_start,

                "end_exclusive":
                    shard_end,

                "num_images":
                    image_count,

                "threshold":
                    args.threshold,

                "num_proposals":
                    len(
                        shard_rows
                    ),

                "embedding_dim":
                    int(
                        shard_embeddings[
                            0
                        ].shape[0]
                    ),

                "label_counts":
                    dict(
                        image_label_counts
                    ),
            }

            (
                saved_emb,
                saved_meta,
                saved_summary,
            ) = save_shard(
                out_dir=
                    out_dir,

                shard_start=
                    shard_start,

                shard_end=
                    shard_end,

                embeddings=
                    shard_embeddings,

                metadata_rows=
                    shard_rows,

                summary=
                    summary,
            )

            print()
            print(
                "SAVED:"
            )

            print(
                saved_emb
            )

            print(
                saved_meta
            )

            print(
                saved_summary
            )

            print(
                "Labels:",
                dict(
                    image_label_counts
                ),
            )

    finally:

        hook_handle.remove()

        countgd_app.get_boxes_from_prediction = (
            original_get_boxes
        )

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
