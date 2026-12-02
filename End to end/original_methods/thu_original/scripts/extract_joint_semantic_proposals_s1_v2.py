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

COUNTGD_ROOT = (
    ROOT
    / "third_party"
    / "CountGDPlusPlus"
)

TRAIN_PAIRS = (
    ROOT
    / "generated"
    / "joint_semantic_counting_v1"
    / "lvis_train_semantic_pairs_v1.csv"
)

IMAGE_ROOT = (
    ROOT
    / "data"
    / "lvis_v1"
    / "images"
    / "semantic_v1"
    / "train"
)

LVIS_ANN = (
    ROOT
    / "data"
    / "lvis_v1"
    / "annotations"
    / "lvis_v1_train.json"
)

PROTOCOL = (
    ROOT
    / "Experiment"
    / "research"
    / "JOINT_SEMANTIC_COUNTING_V1"
    / "S1_SEMANTIC_PROPOSAL_PROTOCOL_V2.md"
)

SAMPLER = (
    ROOT
    / "Experiment"
    / "research"
    / "JOINT_SEMANTIC_COUNTING_V1"
    / "S1_TRAIN_SAMPLER_V1.md"
)

DEFAULT_OUT = (
    ROOT
    / "generated"
    / "joint_semantic_counting_v1"
    / "s1_proposal_train_v2"
)


EXPECTED_TRAIN_PAIRS_SHA = (
    "ca0044258c74ad2706c7e066528010b9"
    "35c375f542b51426291f7e6693c35808"
)

EXPECTED_PROTOCOL_SHA = "0e8fc981dea2921e3a5d5859bfd174ddebb60d9a10ac3192b39ee0693ef634f1"

EXPECTED_SAMPLER_SHA = (
    "724a06951b71f4e17bccb0f4ac7e448e"
    "23b88afc733651c93b6f92541ca1b05c"
)

GLOBAL_SEED = 20261018

POS_IOU = 0.30
MERGED_CLUSTER_IOU = 0.30
NEG_IOU = 0.10

NEG_TOP_SCORE = 16
NEG_TOP_MARGIN = 16
NEG_RANDOM = 16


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

    x1 = np.clip(
        cx - bw / 2.0,
        0,
        width,
    )

    y1 = np.clip(
        cy - bh / 2.0,
        0,
        height,
    )

    x2 = np.clip(
        cx + bw / 2.0,
        0,
        width,
    )

    y2 = np.clip(
        cy + bh / 2.0,
        0,
        height,
    )

    return np.stack(
        [
            x1,
            y1,
            x2,
            y2,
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

    if (
        len(a) == 0
        or
        len(b) == 0
    ):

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
                float(
                    g[:, 0].min()
                ),
                float(
                    g[:, 1].min()
                ),
                float(
                    g[:, 2].max()
                ),
                float(
                    g[:, 3].max()
                ),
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

        iw = max(
            0.0,
            x2 - x1,
        )

        ih = max(
            0.0,
            y2 - y1,
        )

        inter = iw * ih

        area_p = max(
            0.0,
            float(
                p[2] - p[0]
            ),
        ) * max(
            0.0,
            float(
                p[3] - p[1]
            ),
        )

        area_c = max(
            0.0,
            float(
                cluster[2]
                -
                cluster[0]
            ),
        ) * max(
            0.0,
            float(
                cluster[3]
                -
                cluster[1]
            ),
        )

        union = (
            area_p
            +
            area_c
            -
            inter
        )

        out[i] = float(
            inter
            /
            max(
                union,
                1e-8,
            )
        )

    return out


def deterministic_rng(
    pair_index,
    image_id,
    category_id,
):

    key = (
        f"{GLOBAL_SEED}|"
        f"{pair_index}|"
        f"{image_id}|"
        f"{category_id}"
    )

    digest = hashlib.sha256(
        key.encode("utf-8")
    ).digest()

    seed = int.from_bytes(
        digest[:8],
        byteorder="little",
        signed=False,
    )

    return np.random.default_rng(
        seed
    )


def sample_negatives(
    negative_indices,
    pos_score,
    semantic_margin,
    pair_index,
    image_id,
    category_id,
):

    negative_indices = np.asarray(
        negative_indices,
        dtype=np.int64,
    )

    if len(negative_indices) <= (
        NEG_TOP_SCORE
        +
        NEG_TOP_MARGIN
        +
        NEG_RANDOM
    ):

        return {
            int(i): "neg_all_available"
            for i in negative_indices
        }

    selected_reason = {}

    # --------------------------------------------------------
    # 1. Highest CountGD positive score
    # --------------------------------------------------------

    order_score = negative_indices[
        np.argsort(
            -pos_score[
                negative_indices
            ],
            kind="mergesort",
        )
    ]

    for i in order_score[
        :NEG_TOP_SCORE
    ]:

        selected_reason[
            int(i)
        ] = "neg_top_score"

    # --------------------------------------------------------
    # 2. Highest semantic margin
    #
    # Select independently, then deduplicate.
    # --------------------------------------------------------

    order_margin = negative_indices[
        np.argsort(
            -semantic_margin[
                negative_indices
            ],
            kind="mergesort",
        )
    ]

    for i in order_margin[
        :NEG_TOP_MARGIN
    ]:

        i = int(i)

        if i in selected_reason:

            selected_reason[
                i
            ] += "+top_margin"

        else:

            selected_reason[
                i
            ] = "neg_top_margin"

    # --------------------------------------------------------
    # 3. Deterministic random from remaining negatives
    # --------------------------------------------------------

    already = set(
        selected_reason
    )

    remaining = np.asarray(
        [
            int(i)
            for i in negative_indices
            if int(i) not in already
        ],
        dtype=np.int64,
    )

    rng = deterministic_rng(
        pair_index,
        image_id,
        category_id,
    )

    if len(remaining):

        k = min(
            NEG_RANDOM,
            len(remaining),
        )

        chosen = rng.choice(
            remaining,
            size=k,
            replace=False,
        )

        for i in chosen:

            selected_reason[
                int(i)
            ] = "neg_random"

    return selected_reason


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
        help="0 = end of frozen TRAIN set",
    )

    ap.add_argument(
        "--shard-size",
        type=int,
        default=200,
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
    # FROZEN PROTOCOL CHECKS
    # ========================================================

    checks = [
        (
            TRAIN_PAIRS,
            EXPECTED_TRAIN_PAIRS_SHA,
            "TRAIN pairs",
        ),
        (
            PROTOCOL,
            EXPECTED_PROTOCOL_SHA,
            "S1 proposal protocol",
        ),
        (
            SAMPLER,
            EXPECTED_SAMPLER_SHA,
            "S1 sampler protocol",
        ),
    ]

    for path, expected, name in checks:

        actual = sha256_file(
            path
        )

        if actual != expected:

            raise RuntimeError(
                f"{name} SHA mismatch.\n"
                f"Expected: {expected}\n"
                f"Actual:   {actual}\n"
                f"Path: {path}"
            )

    pairs = pd.read_csv(
        TRAIN_PAIRS
    )

    required = {
        "image_id",
        "file_name",
        "query",
        "category_id",
        "label_present",
        "gt_count",
    }

    missing = (
        required
        -
        set(
            pairs.columns
        )
    )

    if missing:

        raise RuntimeError(
            f"Missing columns: {sorted(missing)}"
        )

    if len(pairs) != 20000:

        raise RuntimeError(
            f"Frozen TRAIN must have "
            f"20000 pairs, got {len(pairs)}"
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
        0 <= start < end <= len(pairs)
    ):

        raise ValueError(
            f"Invalid range: {start}:{end}"
        )

    out_dir = (
        args.out.resolve()
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # LVIS METADATA / GT
    # ========================================================

    print(
        "Loading LVIS TRAIN annotations..."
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
            int(row.image_id),
            int(row.category_id),
        )

        for _, row in (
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

        if (
            w <= 0
            or
            h <= 0
        ):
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
    # LOAD COUNTGD++ + VERIFIED HS CAPTURE
    # ========================================================

    sys.path.insert(
        0,
        str(
            ROOT
            / "scripts"
        ),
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
        "S1 SEMANTIC PROPOSAL DATASET V2"
    )
    print("=" * 100)

    print(
        "Pair range:",
        start,
        "->",
        end,
    )

    print(
        "Shard size:",
        args.shard_size,
    )

    print(
        "Device:",
        device,
    )

    print(
        "Protocol: CountGD++ TEXT ONLY"
    )

    print(
        "Raw proposals: ALL 900 labeled before sampling"
    )

    print(
        "Negative sampler: "
        "16 score + 16 margin + 16 deterministic random"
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
                emb_path.exists()
                and
                meta_path.exists()
                and
                summary_path.exists()
            ):

                print(
                    f"[SKIP] {prefix}"
                )

                continue

            print()
            print("=" * 100)
            print(
                "PROCESSING",
                prefix,
            )
            print("=" * 100)

            shard_embeddings = []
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

                category_name = str(
                    row[
                        "category_name"
                    ]
                ) if (
                    "category_name"
                    in
                    pairs.columns
                ) else query

                image_path = (
                    IMAGE_ROOT
                    /
                    file_name
                )

                if not image_path.exists():

                    raise FileNotFoundError(
                        image_path
                    )

                meta = image_meta.get(
                    image_id
                )

                if meta is None:

                    raise RuntimeError(
                        f"Missing LVIS image metadata "
                        f"for {image_id}"
                    )

                neg_ids = set(
                    int(x)
                    for x in meta.get(
                        "neg_category_ids",
                        [],
                    )
                )

                notex_ids = set(
                    int(x)
                    for x in meta.get(
                        "not_exhaustive_category_ids",
                        [],
                    )
                )

                if label_present == 0:

                    if category_id not in neg_ids:

                        raise RuntimeError(
                            "Absent pair is not verified by "
                            "LVIS neg_category_ids:\n"
                            f"{image_id} / "
                            f"{category_id} / "
                            f"{query}"
                        )

                else:

                    if category_id in neg_ids:

                        raise RuntimeError(
                            "Present/negative LVIS conflict:\n"
                            f"{image_id} / "
                            f"{category_id}"
                        )

                target_nonexhaustive = bool(
                    label_present == 1
                    and
                    category_id in notex_ids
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
                        f"No target GT for present pair: "
                        f"{image_id} / {query}"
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
                        f"RAW capture failed: "
                        f"{image_id} / {query}"
                    )

                if not audit.HS_CAPTURE:

                    raise RuntimeError(
                        f"HS capture failed: "
                        f"{image_id} / {query}"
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
                        "HS/logit mismatch:\n"
                        f"HS={hs.shape}\n"
                        f"logits={logits.shape}\n"
                        f"{image_id} / {query}"
                    )

                if logits.shape[0] != 900:

                    raise RuntimeError(
                        "Expected exactly 900 raw proposals, "
                        f"got {logits.shape[0]}"
                    )

                hs_dim = int(
                    hs.shape[1]
                )

                # ====================================================
                # COUNTGD SEMANTIC SCORES
                # ====================================================

                period_positions = np.where(
                    input_ids
                    ==
                    1012
                )[0]

                if len(period_positions) == 0:

                    raise RuntimeError(
                        f"No '.' token: "
                        f"{image_id} / {query}"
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

                    content_region = (
                        logits[
                            :,
                            1:split_idx,
                        ]
                    )

                    pos_content_score = (
                        content_region.max(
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
                        len(
                            pos_official_score
                        ),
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

                # ====================================================
                # BOXES + SUPERVISION
                # ====================================================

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

                n = len(
                    boxes_xyxy
                )

                if label_present == 0:

                    max_iou = np.full(
                        n,
                        np.nan,
                        dtype=np.float32,
                    )

                    center_count = np.zeros(
                        n,
                        dtype=np.int32,
                    )

                    semantic_label = np.zeros(
                        n,
                        dtype=np.int8,
                    )

                    cluster_iou = np.full(
                        n,
                        np.nan,
                        dtype=np.float32,
                    )

                    positive_by_instance_iou = np.zeros(
                        n,
                        dtype=bool,
                    )

                    positive_by_merged_cluster = np.zeros(
                        n,
                        dtype=bool,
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

                    positive_by_instance_iou = (
                        max_iou
                        >=
                        POS_IOU
                    )

                    positive_by_merged_cluster = (
                        (center_count >= 2)
                        &
                        (
                            cluster_iou
                            >=
                            MERGED_CLUSTER_IOU
                        )
                    )

                    positive_mask = (
                        positive_by_instance_iou
                        |
                        positive_by_merged_cluster
                    )

                    semantic_label = np.full(
                        n,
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

                positive_indices = np.where(
                    semantic_label == 1
                )[0]

                negative_indices = np.where(
                    semantic_label == 0
                )[0]

                ignore_indices = np.where(
                    semantic_label == -1
                )[0]

                # ====================================================
                # SAMPLE CLEAN NEGATIVES ONLY AFTER LABELING
                # ====================================================

                negative_reason = (
                    sample_negatives(
                        negative_indices,
                        pos_official_score,
                        margin_official,
                        pair_index,
                        image_id,
                        category_id,
                    )
                )

                selected_indices = list(
                    int(i)
                    for i in positive_indices
                )

                selected_indices.extend(
                    sorted(
                        negative_reason
                    )
                )

                selected_indices = np.asarray(
                    selected_indices,
                    dtype=np.int64,
                )

                counts[
                    "pairs"
                ] += 1

                counts[
                    "raw_proposals"
                ] += n

                counts[
                    "raw_positive"
                ] += len(
                    positive_indices
                )

                counts[
                    "raw_negative"
                ] += len(
                    negative_indices
                )

                counts[
                    "raw_ignore"
                ] += len(
                    ignore_indices
                )

                counts[
                    "sampled_positive"
                ] += len(
                    positive_indices
                )

                counts[
                    "sampled_negative"
                ] += len(
                    negative_reason
                )

                if label_present:
                    counts[
                        "present_pairs"
                    ] += 1

                    if target_nonexhaustive:
                        counts[
                            "nonexhaustive_present_pairs"
                        ] += 1
                else:
                    counts[
                        "absent_pairs"
                    ] += 1

                # ====================================================
                # SAVE SELECTED FEATURES / HS
                # ====================================================

                for proposal_index in selected_indices:

                    proposal_index = int(
                        proposal_index
                    )

                    label = int(
                        semantic_label[
                            proposal_index
                        ]
                    )

                    if label == 1:

                        sampling_reason = (
                            "positive_keep_all"
                        )

                    else:

                        sampling_reason = (
                            negative_reason[
                                proposal_index
                            ]
                        )

                    embedding_row = len(
                        shard_embeddings
                    )

                    shard_embeddings.append(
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

                            "image_id":
                                image_id,

                            "file_name":
                                file_name,

                            "query":
                                query,

                            "category_id":
                                category_id,

                            "category_name":
                                category_name,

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
                                label,

                            "sampling_reason":
                                sampling_reason,

                            # ----------------------------
                            # Inference-safe scalar features
                            # ----------------------------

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

                            # ----------------------------
                            # SUPERVISION / AUDIT ONLY
                            # Never inference features.
                            # ----------------------------

                            "gt_max_iou":
                                (
                                    float(
                                        max_iou[
                                            proposal_index
                                        ]
                                    )
                                    if
                                    label_present
                                    else
                                    np.nan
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
                                    if
                                    label_present
                                    else
                                    np.nan
                                ),

                            "positive_by_instance_iou":
                                bool(
                                    positive_by_instance_iou[
                                        proposal_index
                                    ]
                                ),

                            "positive_by_merged_cluster":
                                bool(
                                    positive_by_merged_cluster[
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
                    )
                    %
                    10
                    ==
                    0
                    or
                    pair_index
                    +
                    1
                    ==
                    shard_end
                ):

                    print(
                        f"[{pair_index + 1}/{end}] "
                        f"{file_name} | "
                        f"{query} | "
                        f"presence={label_present} | "
                        f"raw P/N/I="
                        f"{len(positive_indices)}/"
                        f"{len(negative_indices)}/"
                        f"{len(ignore_indices)} | "
                        f"sampled="
                        f"{len(selected_indices)}",
                        flush=True,
                    )

            # ====================================================
            # WRITE SHARD
            # ====================================================

            if shard_embeddings:

                emb = np.stack(
                    shard_embeddings,
                    axis=0,
                ).astype(
                    np.float16
                )

            else:

                emb = np.empty(
                    (
                        0,
                        hs_dim or 0,
                    ),
                    dtype=np.float16,
                )

            meta_df = pd.DataFrame(
                shard_rows
            )

            if len(meta_df) != len(emb):

                raise RuntimeError(
                    "Metadata/embedding length mismatch."
                )

            np.save(
                emb_path,
                emb,
            )

            meta_df.to_csv(
                meta_path,
                index=False,
            )

            summary = {
                "protocol":
                    "S1 semantic proposal dataset V2",

                "pair_start":
                    int(
                        shard_start
                    ),

                "pair_end_exclusive":
                    int(
                        shard_end
                    ),

                "pair_count":
                    int(
                        shard_end
                        -
                        shard_start
                    ),

                "raw_proposals_per_pair":
                    900,

                "hs_dim":
                    int(
                        hs_dim or 0
                    ),

                "stored_hs_dtype":
                    "float16",

                "positive_iou_threshold":
                    POS_IOU,

                "merged_cluster_iou_threshold":
                    MERGED_CLUSTER_IOU,

                "negative_iou_threshold":
                    NEG_IOU,

                "global_seed":
                    GLOBAL_SEED,

                "counts":
                    {
                        k:
                            int(v)

                        for k, v in (
                            counts.items()
                        )
                    },

                "train_pairs_sha256":
                    EXPECTED_TRAIN_PAIRS_SHA,

                "proposal_protocol_sha256":
                    EXPECTED_PROTOCOL_SHA,

                "sampler_protocol_sha256":
                    EXPECTED_SAMPLER_SHA,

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
                emb_path,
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
                "Embeddings:",
                emb.shape,
                emb.dtype,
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
