#!/usr/bin/env python3

from pathlib import Path
from collections import Counter
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = ROOT / "scripts"

COUNTGD_ROOT = (
    ROOT
    / "third_party"
    / "CountGDPlusPlus"
)

DEV_PAIRS = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "lvis_semantic_test_pairs_v1.csv"
)

IMAGE_ROOT = (
    ROOT
    / "data/lvis_v1/images/semantic_v1/val"
)

LVIS_ANN = (
    ROOT
    / "data/lvis_v1/annotations/lvis_v1_val.json"
)

PROTOCOL = (
    ROOT
    / "Experiment/research/JOINT_SEMANTIC_COUNTING_V1"
    / "S1_SEMANTIC_PROPOSAL_PROTOCOL_V2.md"
)

DEFAULT_OUT = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "s1_proposal_test_v2"
)

EXPECTED_DEV_SHA = (
    "1dfe36ff4be07a69e0a38f6379406931"
    "a531b9c9dddca027f60a3da1f8b9fff1"
)

EXPECTED_PROTOCOL_SHA = (
    "0e8fc981dea2921e3a5d5859bfd174dd"
    "ebb60d9a10ac3192b39ee0693ef634f1"
)

POS_IOU = 0.30
MERGED_CLUSTER_IOU = 0.30
NEG_IOU = 0.10


# ============================================================
# UTILITIES
# ============================================================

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


def normalized_cxcywh_to_xyxy(
    boxes,
    width,
    height,
):

    boxes = np.asarray(
        boxes,
        dtype=np.float32,
    )

    cx = boxes[:, 0] * width
    cy = boxes[:, 1] * height
    bw = boxes[:, 2] * width
    bh = boxes[:, 3] * height

    return np.stack(
        [
            np.clip(
                cx - bw / 2,
                0,
                width,
            ),
            np.clip(
                cy - bh / 2,
                0,
                height,
            ),
            np.clip(
                cx + bw / 2,
                0,
                width,
            ),
            np.clip(
                cy + bh / 2,
                0,
                height,
            ),
        ],
        axis=1,
    )


def iou_matrix(
    boxes_a,
    boxes_b,
):

    a = np.asarray(
        boxes_a,
        dtype=np.float32,
    )

    b = np.asarray(
        boxes_b,
        dtype=np.float32,
    )

    if len(a) == 0 or len(b) == 0:

        return np.zeros(
            (
                len(a),
                len(b),
            ),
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
        0,
        x2 - x1,
    )

    ih = np.maximum(
        0,
        y2 - y1,
    )

    inter = iw * ih

    area_a = (
        np.maximum(
            0,
            a[:, 2] - a[:, 0],
        )
        *
        np.maximum(
            0,
            a[:, 3] - a[:, 1],
        )
    )

    area_b = (
        np.maximum(
            0,
            b[:, 2] - b[:, 0],
        )
        *
        np.maximum(
            0,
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


def center_containment_counts(
    proposal_boxes,
    gt_boxes,
):

    if len(gt_boxes) == 0:

        return np.zeros(
            len(proposal_boxes),
            dtype=np.int32,
        )

    gx = (
        gt_boxes[:, 0]
        +
        gt_boxes[:, 2]
    ) / 2.0

    gy = (
        gt_boxes[:, 1]
        +
        gt_boxes[:, 3]
    ) / 2.0

    x1 = proposal_boxes[:, 0][:, None]
    y1 = proposal_boxes[:, 1][:, None]
    x2 = proposal_boxes[:, 2][:, None]
    y2 = proposal_boxes[:, 3][:, None]

    inside = (
        (gx[None, :] >= x1)
        &
        (gx[None, :] <= x2)
        &
        (gy[None, :] >= y1)
        &
        (gy[None, :] <= y2)
    )

    return (
        inside
        .sum(axis=1)
        .astype(np.int32)
    )


def merged_cluster_iou(
    proposal_boxes,
    gt_boxes,
):

    proposal_boxes = np.asarray(
        proposal_boxes,
        dtype=np.float32,
    )

    gt_boxes = np.asarray(
        gt_boxes,
        dtype=np.float32,
    )

    out = np.zeros(
        len(proposal_boxes),
        dtype=np.float32,
    )

    if len(gt_boxes) == 0:
        return out

    gx = (
        gt_boxes[:, 0]
        +
        gt_boxes[:, 2]
    ) / 2.0

    gy = (
        gt_boxes[:, 1]
        +
        gt_boxes[:, 3]
    ) / 2.0

    for i, p in enumerate(
        proposal_boxes
    ):

        inside = (
            (gx >= p[0])
            &
            (gx <= p[2])
            &
            (gy >= p[1])
            &
            (gy <= p[3])
        )

        if int(
            inside.sum()
        ) < 2:
            continue

        g = gt_boxes[
            inside
        ]

        cluster = np.asarray(
            [
                g[:, 0].min(),
                g[:, 1].min(),
                g[:, 2].max(),
                g[:, 3].max(),
            ],
            dtype=np.float32,
        )

        x1 = max(
            float(p[0]),
            float(cluster[0]),
        )

        y1 = max(
            float(p[1]),
            float(cluster[1]),
        )

        x2 = min(
            float(p[2]),
            float(cluster[2]),
        )

        y2 = min(
            float(p[3]),
            float(cluster[3]),
        )

        inter = (
            max(
                0.0,
                x2 - x1,
            )
            *
            max(
                0.0,
                y2 - y1,
            )
        )

        area_p = (
            max(
                0.0,
                float(
                    p[2] - p[0]
                ),
            )
            *
            max(
                0.0,
                float(
                    p[3] - p[1]
                ),
            )
        )

        area_c = (
            max(
                0.0,
                float(
                    cluster[2]
                    -
                    cluster[0]
                ),
            )
            *
            max(
                0.0,
                float(
                    cluster[3]
                    -
                    cluster[1]
                ),
            )
        )

        out[i] = (
            inter
            /
            max(
                area_p
                +
                area_c
                -
                inter,
                1e-8,
            )
        )

    return out


# ============================================================
# MAIN
# ============================================================

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--start",
        type=int,
        default=0,
    )

    ap.add_argument(
        "--end",
        type=int,
        default=0,
        help="0 = all frozen DEV pairs",
    )

    ap.add_argument(
        "--shard-size",
        type=int,
        default=50,
    )

    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
    )

    ap.add_argument(
        "--resume",
        action="store_true",
    )

    args = ap.parse_args()

    # ========================================================
    # FROZEN INPUT CHECKS
    # ========================================================

    dev_sha = sha256_file(
        DEV_PAIRS
    )

    protocol_sha = sha256_file(
        PROTOCOL
    )

    if dev_sha != EXPECTED_DEV_SHA:

        raise RuntimeError(
            "Frozen Semantic DEV SHA mismatch.\n"
            f"Expected: {EXPECTED_DEV_SHA}\n"
            f"Actual:   {dev_sha}"
        )

    if protocol_sha != EXPECTED_PROTOCOL_SHA:

        raise RuntimeError(
            "Protocol V2 SHA mismatch.\n"
            f"Expected: {EXPECTED_PROTOCOL_SHA}\n"
            f"Actual:   {protocol_sha}"
        )

    pairs = pd.read_csv(
        DEV_PAIRS
    )

    if len(pairs) != 2000:

        raise RuntimeError(
            f"Expected 2000 DEV pairs, "
            f"got {len(pairs)}"
        )

    if (
        int(
            (
                pairs[
                    "label_present"
                ]
                ==
                1
            ).sum()
        )
        !=
        1000
    ):

        raise RuntimeError(
            "Expected 1000 PRESENT DEV pairs."
        )

    if (
        int(
            (
                pairs[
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
            "Expected 1000 ABSENT DEV pairs."
        )

    start = int(
        args.start
    )

    end = (
        len(pairs)
        if args.end <= 0
        else int(args.end)
    )

    if not (
        0 <= start < end <= 2000
    ):

        raise ValueError(
            f"Invalid range: "
            f"{start}:{end}"
        )

    out_dir = (
        args.out.resolve()
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LVIS GT / IMAGE METADATA
    # ========================================================

    print(
        "Loading LVIS VAL annotations..."
    )

    with open(
        LVIS_ANN,
        "r",
    ) as f:

        lvis = json.load(f)

    image_meta = {
        int(x["id"]):
            x

        for x in lvis[
            "images"
        ]
    }

    positive_pairs = pairs[
        pairs[
            "label_present"
        ]
        ==
        1
    ]

    required_gt_keys = {
        (
            int(r.image_id),
            int(r.category_id),
        )

        for _, r in (
            positive_pairs
            .iterrows()
        )
    }

    gt_map = {}

    for ann in lvis[
        "annotations"
    ]:

        key = (
            int(
                ann[
                    "image_id"
                ]
            ),
            int(
                ann[
                    "category_id"
                ]
            ),
        )

        if key not in required_gt_keys:
            continue

        x, y, w, h = [
            float(v)
            for v in ann[
                "bbox"
            ]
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

    print(
        "GT keys loaded:",
        len(gt_map),
    )

    # ========================================================
    # COUNTGD++
    # ========================================================

    sys.path.insert(
        0,
        str(SCRIPTS),
    )

    import audit_decoder_query_embeddings as audit

    countgd_app = (
        audit.countgd_app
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

    for p in model.parameters():
        p.requires_grad = False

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

    print()
    print("=" * 100)
    print(
        "S1 SEMANTIC PROPOSAL DEV V2"
    )
    print("=" * 100)

    print(
        "Pair range:",
        start,
        "->",
        end,
    )

    print(
        "Device:",
        device,
    )

    print(
        "All 900 raw proposals are stored."
    )

    print(
        "No negative sampling on DEV."
    )

    # ========================================================
    # SHARDS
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
                f"{shard_start:04d}_"
                f"{shard_end - 1:04d}"
            )

            hs_path = (
                out_dir
                /
                f"{prefix}_hs.npy"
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

            if (
                args.resume
                and
                hs_path.exists()
                and
                meta_path.exists()
                and
                summary_path.exists()
            ):

                print(
                    "[SKIP]",
                    prefix,
                )

                continue

            print()
            print("=" * 100)
            print(
                "PROCESSING",
                prefix,
            )
            print("=" * 100)

            shard_hs = []
            shard_rows = []

            counts = Counter()

            hs_dim = None

            for pair_index in range(
                shard_start,
                shard_end,
            ):

                row = pairs.iloc[
                    pair_index
                ]

                image_id = int(
                    row[
                        "image_id"
                    ]
                )

                category_id = int(
                    row[
                        "category_id"
                    ]
                )

                query = str(
                    row[
                        "query"
                    ]
                )

                label_present = int(
                    row[
                        "label_present"
                    ]
                )

                file_name = str(
                    row[
                        "file_name"
                    ]
                )

                image_info = image_meta[
                    image_id
                ]

                neg_ids = set(
                    int(x)
                    for x in image_info.get(
                        "neg_category_ids",
                        [],
                    )
                )

                nonex_ids = set(
                    int(x)
                    for x in image_info.get(
                        "not_exhaustive_category_ids",
                        [],
                    )
                )

                if label_present == 0:

                    if category_id not in neg_ids:

                        raise RuntimeError(
                            "DEV absent pair is not "
                            "LVIS verified-negative:\n"
                            f"{image_id} / "
                            f"{query}"
                        )

                else:

                    if category_id in neg_ids:

                        raise RuntimeError(
                            "Present/negative conflict:\n"
                            f"{image_id} / "
                            f"{query}"
                        )

                target_nonexhaustive = bool(
                    label_present == 1
                    and
                    category_id in nonex_ids
                )

                gt_boxes = np.asarray(
                    gt_map.get(
                        (
                            image_id,
                            category_id,
                        ),
                        [],
                    ),
                    dtype=np.float32,
                )

                if (
                    label_present == 1
                    and
                    len(gt_boxes) == 0
                ):

                    raise RuntimeError(
                        "No annotated GT for "
                        f"PRESENT DEV pair: "
                        f"{image_id} / {query}"
                    )

                image_path = (
                    IMAGE_ROOT
                    /
                    file_name
                )

                image = (
                    Image.open(
                        image_path
                    )
                    .convert(
                        "RGB"
                    )
                )

                positive_prompts = {
                    "image":
                        image,

                    "points":
                        [],
                }

                audit.RAW_CAPTURE.clear()
                audit.HS_CAPTURE.clear()

                with (
                    torch.no_grad(),
                    contextlib.redirect_stdout(
                        io.StringIO()
                    )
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

                if not audit.RAW_CAPTURE:
                    raise RuntimeError(
                        "RAW capture failed."
                    )

                if not audit.HS_CAPTURE:
                    raise RuntimeError(
                        "HS capture failed."
                    )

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
                        "HS/logit mismatch."
                    )

                if logits.shape[0] != 900:
                    raise RuntimeError(
                        f"Expected 900 proposals, "
                        f"got {logits.shape[0]}"
                    )

                hs_dim = int(
                    hs.shape[1]
                )

                # ==============================================
                # SCORES
                # ==============================================

                period_positions = np.where(
                    input_ids == 1012
                )[0]

                if len(
                    period_positions
                ) == 0:
                    raise RuntimeError(
                        "No period token."
                    )

                split_idx = int(
                    period_positions[0]
                )

                pos_region = (
                    logits[
                        :,
                        :split_idx + 1,
                    ]
                )

                pos_official_score = (
                    pos_region.max(
                        axis=1
                    )
                )

                if split_idx > 1:

                    pos_content_score = (
                        logits[
                            :,
                            1:split_idx,
                        ]
                        .max(
                            axis=1
                        )
                    )

                else:

                    pos_content_score = (
                        pos_official_score.copy()
                    )

                rest_region = (
                    logits[
                        :,
                        split_idx + 1:,
                    ]
                )

                if rest_region.shape[1]:

                    rest_score = (
                        rest_region.max(
                            axis=1
                        )
                    )

                else:

                    rest_score = np.zeros(
                        900,
                        dtype=np.float32,
                    )

                margin_official = (
                    pos_official_score
                    -
                    rest_score
                )

                margin_content = (
                    pos_content_score
                    -
                    rest_score
                )

                pass_conf023 = (
                    pos_official_score
                    >
                    0.23
                )

                pass_stage2 = (
                    pos_official_score
                    >
                    rest_score
                )

                pass_native = (
                    pass_conf023
                    &
                    pass_stage2
                )

                # ==============================================
                # BOXES + V2 LABELS
                # ==============================================

                width, height = (
                    image.size
                )

                boxes_xyxy = (
                    normalized_cxcywh_to_xyxy(
                        boxes_norm,
                        width,
                        height,
                    )
                )

                if label_present == 0:

                    max_iou = np.full(
                        900,
                        np.nan,
                        dtype=np.float32,
                    )

                    center_count = np.zeros(
                        900,
                        dtype=np.int32,
                    )

                    cluster_iou = np.full(
                        900,
                        np.nan,
                        dtype=np.float32,
                    )

                    positive_by_instance = (
                        np.zeros(
                            900,
                            dtype=bool,
                        )
                    )

                    positive_by_cluster = (
                        np.zeros(
                            900,
                            dtype=bool,
                        )
                    )

                    semantic_label = np.zeros(
                        900,
                        dtype=np.int8,
                    )

                else:

                    ious = iou_matrix(
                        boxes_xyxy,
                        gt_boxes,
                    )

                    max_iou = (
                        ious.max(
                            axis=1
                        )
                    )

                    center_count = (
                        center_containment_counts(
                            boxes_xyxy,
                            gt_boxes,
                        )
                    )

                    cluster_iou = (
                        merged_cluster_iou(
                            boxes_xyxy,
                            gt_boxes,
                        )
                    )

                    positive_by_instance = (
                        max_iou
                        >=
                        POS_IOU
                    )

                    positive_by_cluster = (
                        (center_count >= 2)
                        &
                        (
                            cluster_iou
                            >=
                            MERGED_CLUSTER_IOU
                        )
                    )

                    positive_mask = (
                        positive_by_instance
                        |
                        positive_by_cluster
                    )

                    semantic_label = np.full(
                        900,
                        -1,
                        dtype=np.int8,
                    )

                    semantic_label[
                        positive_mask
                    ] = 1

                    if not target_nonexhaustive:

                        negative_mask = (
                            (max_iou <= NEG_IOU)
                            &
                            (center_count == 0)
                        )

                        semantic_label[
                            negative_mask
                        ] = 0

                counts[
                    "pairs"
                ] += 1

                counts[
                    "raw_proposals"
                ] += 900

                counts[
                    "positive"
                ] += int(
                    (
                        semantic_label == 1
                    ).sum()
                )

                counts[
                    "negative"
                ] += int(
                    (
                        semantic_label == 0
                    ).sum()
                )

                counts[
                    "ignore"
                ] += int(
                    (
                        semantic_label == -1
                    ).sum()
                )

                if label_present:
                    counts[
                        "present_pairs"
                    ] += 1
                else:
                    counts[
                        "absent_pairs"
                    ] += 1

                if target_nonexhaustive:
                    counts[
                        "nonexhaustive_present_pairs"
                    ] += 1

                # ==============================================
                # STORE ALL 900
                # ==============================================

                for proposal_index in range(
                    900
                ):

                    embedding_row = len(
                        shard_hs
                    )

                    shard_hs.append(
                        hs[
                            proposal_index
                        ].astype(
                            np.float16
                        )
                    )

                    cx = float(
                        boxes_norm[
                            proposal_index,
                            0
                        ]
                    )

                    cy = float(
                        boxes_norm[
                            proposal_index,
                            1
                        ]
                    )

                    bw = float(
                        boxes_norm[
                            proposal_index,
                            2
                        ]
                    )

                    bh = float(
                        boxes_norm[
                            proposal_index,
                            3
                        ]
                    )

                    area = max(
                        bw * bh,
                        1e-8,
                    )

                    aspect = (
                        max(
                            bw,
                            1e-8,
                        )
                        /
                        max(
                            bh,
                            1e-8,
                        )
                    )

                    shard_rows.append(
                        {
                            "embedding_row":
                                embedding_row,

                            "pair_index":
                                pair_index,

                            "pair_group_id":
                                str(
                                    row[
                                        "pair_group_id"
                                    ]
                                ),

                            "image_id":
                                image_id,

                            "file_name":
                                file_name,

                            "query":
                                query,

                            "category_id":
                                category_id,

                            "category_name":
                                str(
                                    row[
                                        "category_name"
                                    ]
                                ),

                            "pair_label_present":
                                label_present,

                            "target_nonexhaustive":
                                target_nonexhaustive,

                            "annotated_gt_count":
                                int(
                                    len(
                                        gt_boxes
                                    )
                                ),

                            "proposal_index":
                                proposal_index,

                            "semantic_label":
                                int(
                                    semantic_label[
                                        proposal_index
                                    ]
                                ),

                            "pos_official_score":
                                float(
                                    pos_official_score[
                                        proposal_index
                                    ]
                                ),

                            "pos_content_score":
                                float(
                                    pos_content_score[
                                        proposal_index
                                    ]
                                ),

                            "rest_score":
                                float(
                                    rest_score[
                                        proposal_index
                                    ]
                                ),

                            "semantic_margin_official":
                                float(
                                    margin_official[
                                        proposal_index
                                    ]
                                ),

                            "semantic_margin_content":
                                float(
                                    margin_content[
                                        proposal_index
                                    ]
                                ),

                            "cx":
                                cx,

                            "cy":
                                cy,

                            "w":
                                bw,

                            "h":
                                bh,

                            "log_area":
                                float(
                                    np.log(
                                        area
                                    )
                                ),

                            "log_aspect":
                                float(
                                    np.log(
                                        aspect
                                    )
                                ),

                            "native_pass_conf023":
                                bool(
                                    pass_conf023[
                                        proposal_index
                                    ]
                                ),

                            "native_pass_stage2":
                                bool(
                                    pass_stage2[
                                        proposal_index
                                    ]
                                ),

                            "native_pass_final":
                                bool(
                                    pass_native[
                                        proposal_index
                                    ]
                                ),

                            # supervision only
                            "gt_max_iou":
                                (
                                    float(
                                        max_iou[
                                            proposal_index
                                        ]
                                    )
                                    if label_present
                                    else np.nan
                                ),

                            "gt_center_count":
                                int(
                                    center_count[
                                        proposal_index
                                    ]
                                ),

                            "gt_cluster_iou":
                                (
                                    float(
                                        cluster_iou[
                                            proposal_index
                                        ]
                                    )
                                    if label_present
                                    else np.nan
                                ),

                            "positive_by_instance_iou":
                                bool(
                                    positive_by_instance[
                                        proposal_index
                                    ]
                                ),

                            "positive_by_merged_cluster":
                                bool(
                                    positive_by_cluster[
                                        proposal_index
                                    ]
                                ),
                        }
                    )

                if (
                    (
                        pair_index
                        -
                        shard_start
                        +
                        1
                    ) % 10
                    ==
                    0
                    or
                    pair_index + 1
                    ==
                    shard_end
                ):

                    print(
                        f"[{pair_index + 1}/{end}] "
                        f"{file_name} | "
                        f"{query} | "
                        f"presence={label_present} | "
                        f"P/N/I="
                        f"{int((semantic_label == 1).sum())}/"
                        f"{int((semantic_label == 0).sum())}/"
                        f"{int((semantic_label == -1).sum())}",
                        flush=True,
                    )

            # ==============================================
            # SAVE SHARD
            # ==============================================

            hs_array = np.stack(
                shard_hs,
                axis=0,
            ).astype(
                np.float16
            )

            meta_df = pd.DataFrame(
                shard_rows
            )

            if (
                len(meta_df)
                !=
                len(hs_array)
            ):

                raise RuntimeError(
                    "Metadata/HS mismatch."
                )

            expected_rows = (
                (
                    shard_end
                    -
                    shard_start
                )
                *
                900
            )

            if len(meta_df) != expected_rows:

                raise RuntimeError(
                    f"Expected {expected_rows} rows, "
                    f"got {len(meta_df)}"
                )

            np.save(
                hs_path,
                hs_array,
            )

            meta_df.to_csv(
                meta_path,
                index=False,
            )

            summary = {
                "protocol":
                    "S1 Semantic DEV V2",

                "pair_start":
                    shard_start,

                "pair_end_exclusive":
                    shard_end,

                "pair_count":
                    shard_end
                    -
                    shard_start,

                "raw_proposals_per_pair":
                    900,

                "hs_dim":
                    hs_dim,

                "stored_hs_dtype":
                    "float16",

                "counts":
                    {
                        k:
                            int(v)

                        for k, v in (
                            counts.items()
                        )
                    },

                "dev_pairs_sha256":
                    dev_sha,

                "proposal_protocol_sha256":
                    protocol_sha,

                "negative_sampling":
                    False,

                "semantic_test_accessed":
                    False,
            }

            summary_path.write_text(
                json.dumps(
                    summary,
                    indent=2,
                )
                +
                "\n"
            )

            print()
            print(
                "Saved:",
                hs_path,
            )

            print(
                "Saved:",
                meta_path,
            )

            print(
                "Saved:",
                summary_path,
            )

            print(
                "HS:",
                hs_array.shape,
                hs_array.dtype,
            )

            print(
                "Counts:",
                dict(
                    counts
                ),
            )

    finally:

        hook_handle.remove()

        countgd_app.get_boxes_from_prediction = (
            original_get_boxes
        )


if __name__ == "__main__":
    main()
