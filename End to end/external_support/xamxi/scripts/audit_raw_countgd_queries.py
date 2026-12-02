#!/usr/bin/env python3

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

ROOT = os.path.abspath(".")

COUNTGD_ROOT = os.path.join(
    ROOT,
    "third_party",
    "CountGDPlusPlus",
)

sys.path.insert(0, ROOT)
sys.path.insert(0, COUNTGD_ROOT)

import app as countgd_app


META = (
    "generated/presence/"
    "pecv_count_ground_truth.csv"
)

ANNOTATION = (
    "data/fscd147/FSC147_384_V2/"
    "annotations/annotation_FSC147_384.json"
)

IMAGE_ROOT = (
    "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)


# ============================================================
# FSC147 EXEMPLARS
# ============================================================

def make_positive_prompts(
    image,
    annotation,
):

    points = []

    boxes = annotation[
        "box_examples_coordinates"
    ][:3]

    for box in boxes:

        x1 = float(box[0][0])
        y1 = float(box[0][1])

        x2 = float(box[2][0])
        y2 = float(box[2][1])

        points.append(
            [
                x1,
                y1,
                2.0,
                x2,
                y2,
                3.0,
            ]
        )

    return {
        "image": image,
        "points": points,
    }


def make_empty_prompts(image):

    return {
        "image": image,
        "points": [],
    }


# ============================================================
# RAW OUTPUT CAPTURE
#
# Important:
# We DO NOT rewrite CountGD++ forward().
#
# Instead we temporarily replace
# get_boxes_from_prediction().
#
# Therefore CountGD++ itself runs EXACTLY as before,
# but we intercept model_output BEFORE filtering.
# ============================================================

_CAPTURE = {}


def capture_raw_prediction(model_output):

    global _CAPTURE

    _CAPTURE = {

        "input_ids":
            model_output[
                "input_ids"
            ][0]
            .detach()
            .cpu(),

        "logits":
            model_output[
                "pred_logits"
            ]
            .sigmoid()[0]
            .detach()
            .cpu(),

        "boxes":
            model_output[
                "pred_boxes"
            ][0]
            .detach()
            .cpu(),
    }

    # Dummy return only because predict()
    # expects boxes, scores.
    return (
        np.empty(
            (0, 4),
            dtype=np.float32,
        ),
        np.empty(
            (0,),
            dtype=np.float32,
        ),
    )


# ============================================================
# UTILS
# ============================================================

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

    x1 = cx - bw / 2
    y1 = cy - bh / 2

    x2 = cx + bw / 2
    y2 = cy + bh / 2

    x1 = np.clip(
        x1,
        0,
        width,
    )

    y1 = np.clip(
        y1,
        0,
        height,
    )

    x2 = np.clip(
        x2,
        0,
        width,
    )

    y2 = np.clip(
        y2,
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


def gt_inside_counts(
    boxes_xyxy,
    points,
):

    if len(points) == 0:

        return np.zeros(
            len(boxes_xyxy),
            dtype=np.int32,
        )

    pts = np.asarray(
        points,
        dtype=np.float32,
    )

    px = pts[:, 0][None, :]
    py = pts[:, 1][None, :]

    x1 = boxes_xyxy[:, 0][:, None]
    y1 = boxes_xyxy[:, 1][:, None]

    x2 = boxes_xyxy[:, 2][:, None]
    y2 = boxes_xyxy[:, 3][:, None]

    inside = (
        (px >= x1)
        &
        (px <= x2)
        &
        (py >= y1)
        &
        (py <= y2)
    )

    return inside.sum(
        axis=1
    ).astype(np.int32)


def topk_mean(
    values,
    k,
):

    values = np.asarray(
        values,
        dtype=float,
    )

    if len(values) == 0:
        return 0.0

    k = min(
        k,
        len(values),
    )

    idx = np.argpartition(
        values,
        -k,
    )[-k:]

    return float(
        values[idx].mean()
    )


def safe_auc(
    y,
    score,
):

    try:

        return float(
            roc_auc_score(
                y,
                score,
            )
        )

    except Exception:

        return float("nan")


def safe_ap(
    y,
    score,
):

    try:

        return float(
            average_precision_score(
                y,
                score,
            )
        )

    except Exception:

        return float("nan")


def token_string(
    model,
    token_id,
):

    try:

        tokenizer = (
            model.tokenizer
        )

        return (
            tokenizer
            .convert_ids_to_tokens(
                int(token_id)
            )
        )

    except Exception:

        return str(
            int(token_id)
        )


# ============================================================
# RAW SAMPLE ANALYSIS
# ============================================================

def analyze_raw_output(
    model,
    file_name,
    query,
    gt_presence,
    gt_count,
    pair_type,
    scene_class,
    image,
    annotation,
    protocol,
):

    input_ids = (
        _CAPTURE["input_ids"]
        .numpy()
    )

    logits = (
        _CAPTURE["logits"]
        .numpy()
    )

    boxes_norm = (
        _CAPTURE["boxes"]
        .numpy()
    )

    num_queries = (
        logits.shape[0]
    )

    # --------------------------------------------------------
    # Locate first "." token.
    #
    # CountGD++ itself hardcodes:
    # "." = BERT token id 1012
    # --------------------------------------------------------

    period_positions = np.where(
        input_ids == 1012
    )[0]

    if len(period_positions) == 0:

        raise RuntimeError(
            f"No period token found "
            f"for {file_name} / {query}"
        )

    split_idx = int(
        period_positions[0]
    )

    # --------------------------------------------------------
    # OFFICIAL POSITIVE REGION
    #
    # Exactly follows CountGD++:
    # all tokens from start through "."
    # --------------------------------------------------------

    pos_logits = (
        logits[
            :,
            : split_idx + 1,
        ]
    )

    pos_official_score = (
        pos_logits.max(
            axis=1
        )
    )

    pos_argmax_local = (
        pos_logits.argmax(
            axis=1
        )
    )

    pos_token_ids = (
        input_ids[
            pos_argmax_local
        ]
    )

    # --------------------------------------------------------
    # CONTENT-ONLY POSITIVE SCORE
    #
    # Exclude:
    #   [CLS] at position 0
    #   "." at split_idx
    #
    # This tells us whether the actual query word,
    # not a special/punctuation token,
    # carries the signal.
    # --------------------------------------------------------

    if split_idx > 1:

        content_logits = (
            logits[
                :,
                1:split_idx,
            ]
        )

        pos_content_score = (
            content_logits.max(
                axis=1
            )
        )

        content_argmax_local = (
            content_logits.argmax(
                axis=1
            )
            + 1
        )

        content_token_ids = (
            input_ids[
                content_argmax_local
            ]
        )

    else:

        pos_content_score = (
            pos_official_score.copy()
        )

        content_argmax_local = (
            pos_argmax_local.copy()
        )

        content_token_ids = (
            pos_token_ids.copy()
        )

    # --------------------------------------------------------
    # IMPORTANT:
    #
    # PECV currently supplies NO explicit negative text.
    #
    # Therefore tokens after "." are called "rest",
    # NOT true semantic negatives.
    # --------------------------------------------------------

    rest_logits = (
        logits[
            :,
            split_idx + 1:
        ]
    )

    if rest_logits.shape[1] > 0:

        rest_score = (
            rest_logits.max(
                axis=1
            )
        )

    else:

        rest_score = (
            np.zeros(
                num_queries,
                dtype=np.float32,
            )
        )

    semantic_margin_official = (
        pos_official_score
        -
        rest_score
    )

    semantic_margin_content = (
        pos_content_score
        -
        rest_score
    )

    # --------------------------------------------------------
    # Existing CountGD++ decisions
    # --------------------------------------------------------

    pass_conf_023 = (
        pos_official_score
        >
        0.23
    )

    pass_conf_040 = (
        pos_official_score
        >
        0.40
    )

    pass_stage2 = (
        pos_official_score
        >
        rest_score
    )

    pass_final_023 = (
        pass_conf_023
        &
        pass_stage2
    )

    pass_final_040 = (
        pass_conf_040
        &
        pass_stage2
    )

    # --------------------------------------------------------
    # Boxes
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # GT geometry only for POSITIVE query.
    #
    # For negative queries FSC147 points belong to
    # scene_class, NOT queried target.
    # So DO NOT use them as target GT.
    # --------------------------------------------------------

    if (
        gt_presence == 1
        and
        annotation is not None
    ):

        points = (
            annotation["points"]
        )

        inside_counts = (
            gt_inside_counts(
                boxes_xyxy,
                points,
            )
        )

    else:

        inside_counts = (
            np.zeros(
                num_queries,
                dtype=np.int32,
            )
        )

    rows = []

    for qi in range(
        num_queries
    ):

        if gt_presence == 0:

            geometry_status = (
                "ABSENT_QUERY"
            )

        else:

            n_inside = int(
                inside_counts[qi]
            )

            if n_inside == 0:

                geometry_status = (
                    "NO_GT_INSIDE"
                )

            elif n_inside == 1:

                geometry_status = (
                    "ONE_GT_INSIDE"
                )

            else:

                geometry_status = (
                    "MULTI_GT_INSIDE"
                )

        rows.append(
            {
                "file_name":
                    file_name,

                "query":
                    query,

                "scene_class":
                    scene_class,

                "pair_type":
                    pair_type,

                "protocol":
                    protocol,

                "gt_presence":
                    gt_presence,

                "gt_count":
                    gt_count,

                "query_index":
                    qi,

                "num_model_queries":
                    num_queries,

                "split_idx":
                    split_idx,

                # ---------------------------
                # Scores
                # ---------------------------

                "pos_official_score":
                    float(
                        pos_official_score[
                            qi
                        ]
                    ),

                "pos_content_score":
                    float(
                        pos_content_score[
                            qi
                        ]
                    ),

                "rest_score":
                    float(
                        rest_score[
                            qi
                        ]
                    ),

                "margin_official":
                    float(
                        semantic_margin_official[
                            qi
                        ]
                    ),

                "margin_content":
                    float(
                        semantic_margin_content[
                            qi
                        ]
                    ),

                # ---------------------------
                # Which token won?
                # ---------------------------

                "pos_argmax_position":
                    int(
                        pos_argmax_local[
                            qi
                        ]
                    ),

                "pos_argmax_token_id":
                    int(
                        pos_token_ids[
                            qi
                        ]
                    ),

                "pos_argmax_token":
                    token_string(
                        model,
                        pos_token_ids[
                            qi
                        ],
                    ),

                "content_argmax_position":
                    int(
                        content_argmax_local[
                            qi
                        ]
                    ),

                "content_argmax_token_id":
                    int(
                        content_token_ids[
                            qi
                        ]
                    ),

                "content_argmax_token":
                    token_string(
                        model,
                        content_token_ids[
                            qi
                        ],
                    ),

                # ---------------------------
                # Existing decisions
                # ---------------------------

                "pass_conf_023":
                    int(
                        pass_conf_023[
                            qi
                        ]
                    ),

                "pass_conf_040":
                    int(
                        pass_conf_040[
                            qi
                        ]
                    ),

                "pass_stage2":
                    int(
                        pass_stage2[
                            qi
                        ]
                    ),

                "pass_final_023":
                    int(
                        pass_final_023[
                            qi
                        ]
                    ),

                "pass_final_040":
                    int(
                        pass_final_040[
                            qi
                        ]
                    ),

                # ---------------------------
                # Raw normalized box
                # ---------------------------

                "cx_norm":
                    float(
                        boxes_norm[
                            qi, 0
                        ]
                    ),

                "cy_norm":
                    float(
                        boxes_norm[
                            qi, 1
                        ]
                    ),

                "w_norm":
                    float(
                        boxes_norm[
                            qi, 2
                        ]
                    ),

                "h_norm":
                    float(
                        boxes_norm[
                            qi, 3
                        ]
                    ),

                # ---------------------------
                # Pixel xyxy
                # ---------------------------

                "x1":
                    float(
                        boxes_xyxy[
                            qi, 0
                        ]
                    ),

                "y1":
                    float(
                        boxes_xyxy[
                            qi, 1
                        ]
                    ),

                "x2":
                    float(
                        boxes_xyxy[
                            qi, 2
                        ]
                    ),

                "y2":
                    float(
                        boxes_xyxy[
                            qi, 3
                        ]
                    ),

                # ---------------------------
                # Positive-only diagnostics
                # ---------------------------

                "inside_gt_count":
                    int(
                        inside_counts[
                            qi
                        ]
                    ),

                "geometry_status":
                    geometry_status,
            }
        )

    return (
        pd.DataFrame(rows),
        {
            "file_name":
                file_name,

            "query":
                query,

            "scene_class":
                scene_class,

            "pair_type":
                pair_type,

            "protocol":
                protocol,

            "gt_presence":
                gt_presence,

            "gt_count":
                gt_count,

            "num_model_queries":
                num_queries,

            # ---------------------------
            # Presence statistics
            # ---------------------------

            "max_pos_official":
                float(
                    pos_official_score.max()
                ),

            "top5_pos_official":
                topk_mean(
                    pos_official_score,
                    5,
                ),

            "top10_pos_official":
                topk_mean(
                    pos_official_score,
                    10,
                ),

            "max_pos_content":
                float(
                    pos_content_score.max()
                ),

            "top5_pos_content":
                topk_mean(
                    pos_content_score,
                    5,
                ),

            "top10_pos_content":
                topk_mean(
                    pos_content_score,
                    10,
                ),

            "max_rest_score":
                float(
                    rest_score.max()
                ),

            "max_margin_official":
                float(
                    semantic_margin_official.max()
                ),

            "top5_margin_official":
                topk_mean(
                    semantic_margin_official,
                    5,
                ),

            "top10_margin_official":
                topk_mean(
                    semantic_margin_official,
                    10,
                ),

            "max_margin_content":
                float(
                    semantic_margin_content.max()
                ),

            "top5_margin_content":
                topk_mean(
                    semantic_margin_content,
                    5,
                ),

            # ---------------------------
            # Current filtering behavior
            # ---------------------------

            "count_conf_023":
                int(
                    pass_conf_023.sum()
                ),

            "count_conf_040":
                int(
                    pass_conf_040.sum()
                ),

            "count_stage2":
                int(
                    pass_stage2.sum()
                ),

            "count_final_023":
                int(
                    pass_final_023.sum()
                ),

            "count_final_040":
                int(
                    pass_final_040.sum()
                ),

            # ---------------------------
            # Positive GT diagnostic
            # ---------------------------

            "raw_queries_with_gt":
                int(
                    (
                        inside_counts > 0
                    ).sum()
                ),

            "raw_queries_one_gt":
                int(
                    (
                        inside_counts == 1
                    ).sum()
                )
                if gt_presence == 1
                else 0,

            "raw_queries_multi_gt":
                int(
                    (
                        inside_counts > 1
                    ).sum()
                )
                if gt_presence == 1
                else 0,
        },
    )


# ============================================================
# METRICS
# ============================================================

PRESENCE_FEATURES = [

    "max_pos_official",
    "top5_pos_official",
    "top10_pos_official",

    "max_pos_content",
    "top5_pos_content",
    "top10_pos_content",

    "max_margin_official",
    "top5_margin_official",
    "top10_margin_official",

    "max_margin_content",
    "top5_margin_content",

    "count_conf_023",
    "count_conf_040",

    "count_final_023",
    "count_final_040",
]


def build_presence_metrics(
    sample_df,
):

    y = (
        sample_df[
            "gt_presence"
        ]
        .to_numpy(int)
    )

    rows = []

    for feature in (
        PRESENCE_FEATURES
    ):

        score = (
            sample_df[
                feature
            ]
            .to_numpy(float)
        )

        rows.append(
            {
                "feature":
                    feature,

                "ROC_AUC":
                    safe_auc(
                        y,
                        score,
                    ),

                "AveragePrecision":
                    safe_ap(
                        y,
                        score,
                    ),

                "positive_mean":
                    float(
                        sample_df.loc[
                            sample_df[
                                "gt_presence"
                            ] == 1,
                            feature,
                        ].mean()
                    ),

                "negative_mean":
                    float(
                        sample_df.loc[
                            sample_df[
                                "gt_presence"
                            ] == 0,
                            feature,
                        ].mean()
                    ),

                "positive_median":
                    float(
                        sample_df.loc[
                            sample_df[
                                "gt_presence"
                            ] == 1,
                            feature,
                        ].median()
                    ),

                "negative_median":
                    float(
                        sample_df.loc[
                            sample_df[
                                "gt_presence"
                            ] == 0,
                            feature,
                        ].median()
                    ),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            "ROC_AUC",
            ascending=False,
        )
    )


# ============================================================
# PLOTS
# ============================================================

def plot_distribution(
    sample_df,
    feature,
    out_path,
):

    pos = (
        sample_df.loc[
            sample_df[
                "gt_presence"
            ] == 1,
            feature,
        ]
        .to_numpy(float)
    )

    neg = (
        sample_df.loc[
            sample_df[
                "gt_presence"
            ] == 0,
            feature,
        ]
        .to_numpy(float)
    )

    plt.figure(
        figsize=(8, 5)
    )

    plt.hist(
        pos,
        bins=20,
        alpha=0.6,
        label="PRESENT",
    )

    plt.hist(
        neg,
        bins=20,
        alpha=0.6,
        label="ABSENT",
    )

    plt.xlabel(
        feature
    )

    plt.ylabel(
        "Number of samples"
    )

    plt.title(
        f"Presence separation: {feature}"
    )

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        out_path,
        dpi=180,
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocol",
        choices=[
            "pecv",
            "text_only",
        ],
        default="pecv",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--out",
        default=(
            "outputs/"
            "pecv_countgd_baseline/"
            "raw_semantic_audit"
        ),
    )

    args = parser.parse_args()

    protocol = args.protocol

    out_dir = (
        Path(args.out)
        /
        protocol
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "COUNTGD++ RAW OBJECT-QUERY "
        "SEMANTIC AUDIT"
    )
    print("=" * 100)

    print(
        "Protocol:",
        protocol,
    )

    # --------------------------------------------------------
    # Data
    # --------------------------------------------------------

    meta = pd.read_csv(
        META
    )

    if args.limit > 0:

        meta = (
            meta
            .head(
                args.limit
            )
            .copy()
        )

    with open(
        ANNOTATION,
        "r",
    ) as f:

        annotations = (
            json.load(f)
        )

    print(
        "Samples:",
        len(meta),
    )

    print(
        "Positive:",
        int(
            (
                meta[
                    "gt_presence"
                ] == 1
            ).sum()
        ),
    )

    print(
        "Negative:",
        int(
            (
                meta[
                    "gt_presence"
                ] == 0
            ).sum()
        ),
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print()
    print(
        "Loading CountGD++..."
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

    print(
        "Device:",
        device,
    )

    # --------------------------------------------------------
    # Monkey-patch ONLY output filtering.
    #
    # predict() and model forward remain unchanged.
    # --------------------------------------------------------

    original_get_boxes = (
        countgd_app
        .get_boxes_from_prediction
    )

    countgd_app.get_boxes_from_prediction = (
        capture_raw_prediction
    )

    raw_frames = []
    sample_rows = []

    try:

        for idx, row in (
            meta.iterrows()
        ):

            file_name = str(
                row["file_name"]
            )

            query = str(
                row["query"]
            )

            scene_class = str(
                row["scene_class"]
            )

            pair_type = str(
                row["pair_type"]
            )

            gt_presence = int(
                row["gt_presence"]
            )

            gt_count = int(
                row["gt_count"]
            )

            image_path = (
                os.path.join(
                    IMAGE_ROOT,
                    file_name,
                )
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

            annotation = (
                annotations.get(
                    file_name
                )
            )

            # --------------------------------------------
            # Protocol selection
            # --------------------------------------------

            if protocol == "pecv":

                if (
                    gt_presence == 1
                    and
                    annotation is not None
                ):

                    positive_prompts = (
                        make_positive_prompts(
                            image,
                            annotation,
                        )
                    )

                else:

                    positive_prompts = (
                        make_empty_prompts(
                            image
                        )
                    )

            elif protocol == "text_only":

                positive_prompts = (
                    make_empty_prompts(
                        image
                    )
                )

            else:

                raise RuntimeError(
                    protocol
                )

            # --------------------------------------------
            # Run EXACT CountGD++ predict().
            #
            # No negative prompts here,
            # exactly matching current PECV.
            # --------------------------------------------

            _CAPTURE.clear()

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

            if not _CAPTURE:

                raise RuntimeError(
                    "Raw output capture failed."
                )

            raw_df, sample_info = (
                analyze_raw_output(
                    model=model,
                    file_name=file_name,
                    query=query,
                    gt_presence=gt_presence,
                    gt_count=gt_count,
                    pair_type=pair_type,
                    scene_class=scene_class,
                    image=image,
                    annotation=annotation,
                    protocol=protocol,
                )
            )

            raw_frames.append(
                raw_df
            )

            sample_rows.append(
                sample_info
            )

            print(
                f"[{idx + 1:03d}/{len(meta):03d}] "
                f"{file_name:>10} | "
                f"{query:<25} | "
                f"P={gt_presence} | "
                f"raw={len(raw_df):3d} | "
                f"maxContent="
                f"{sample_info['max_pos_content']:.4f} | "
                f"final@.23="
                f"{sample_info['count_final_023']:3d}"
            )

    finally:

        countgd_app.get_boxes_from_prediction = (
            original_get_boxes
        )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    raw_all = pd.concat(
        raw_frames,
        ignore_index=True,
    )

    sample_df = pd.DataFrame(
        sample_rows
    )

    raw_path = (
        out_dir
        /
        "raw_queries.csv"
    )

    sample_path = (
        out_dir
        /
        "per_sample_presence.csv"
    )

    raw_all.to_csv(
        raw_path,
        index=False,
    )

    sample_df.to_csv(
        sample_path,
        index=False,
    )

    print()
    print("=" * 100)
    print("RAW DATA")
    print("=" * 100)

    print(
        "Raw query rows:",
        len(raw_all),
    )

    print(
        "Queries/sample mean:",
        raw_all.groupby(
            "file_name"
        ).size().mean(),
    )

    # --------------------------------------------------------
    # Presence metrics only valid if both classes exist
    # --------------------------------------------------------

    if (
        sample_df[
            "gt_presence"
        ].nunique()
        == 2
    ):

        metrics_df = (
            build_presence_metrics(
                sample_df
            )
        )

        metrics_path = (
            out_dir
            /
            "presence_metrics.csv"
        )

        metrics_df.to_csv(
            metrics_path,
            index=False,
        )

        print()
        print("=" * 100)
        print(
            "PRESENCE SEPARATION"
        )
        print("=" * 100)

        print(
            metrics_df.to_string(
                index=False
            )
        )

        # --------------------------------------------
        # Useful report figures
        # --------------------------------------------

        for feature in [
            "max_pos_content",
            "top10_pos_content",
            "max_pos_official",
            "max_margin_official",
            "count_final_023",
        ]:

            plot_distribution(
                sample_df,
                feature,
                out_dir
                /
                f"distribution_{feature}.png",
            )

    # --------------------------------------------------------
    # Token diagnostic
    # --------------------------------------------------------

    print()
    print("=" * 100)
    print(
        "OFFICIAL POSITIVE ARGMAX TOKENS"
    )
    print("=" * 100)

    print(
        raw_all[
            "pos_argmax_token"
        ]
        .value_counts()
        .head(20)
        .to_string()
    )

    # --------------------------------------------------------
    # Geometry diagnostic on positives
    # --------------------------------------------------------

    positive_raw = (
        raw_all[
            raw_all[
                "gt_presence"
            ] == 1
        ]
    )

    if len(
        positive_raw
    ):

        print()
        print("=" * 100)
        print(
            "RAW POSITIVE QUERY GEOMETRY"
        )
        print("=" * 100)

        print(
            positive_raw[
                "geometry_status"
            ]
            .value_counts()
            .to_string()
        )

        print()
        print(
            "Median content score:"
        )

        print(
            positive_raw
            .groupby(
                "geometry_status"
            )[
                "pos_content_score"
            ]
            .median()
            .sort_values(
                ascending=False
            )
            .to_string()
        )

    # --------------------------------------------------------
    # Simple negative zero-count diagnostic
    # --------------------------------------------------------

    negatives = (
        sample_df[
            sample_df[
                "gt_presence"
            ] == 0
        ]
    )

    if len(
        negatives
    ):

        zero_acc_023 = float(
            (
                negatives[
                    "count_final_023"
                ] == 0
            ).mean()
        )

        zero_acc_040 = float(
            (
                negatives[
                    "count_final_040"
                ] == 0
            ).mean()
        )

        print()
        print("=" * 100)
        print(
            "ABSENT ZERO-COUNT"
        )
        print("=" * 100)

        print(
            "Zero accuracy @0.23:",
            zero_acc_023,
        )

        print(
            "Zero accuracy @0.40:",
            zero_acc_040,
        )

        print(
            "Mean false count @0.23:",
            float(
                negatives[
                    "count_final_023"
                ].mean()
            ),
        )

        print(
            "Mean false count @0.40:",
            float(
                negatives[
                    "count_final_040"
                ].mean()
            ),
        )

    print()
    print("=" * 100)
    print("OUTPUTS")
    print("=" * 100)

    print(raw_path)
    print(sample_path)

    if (
        sample_df[
            "gt_presence"
        ].nunique()
        == 2
    ):

        print(
            out_dir
            /
            "presence_metrics.csv"
        )

    print()
    print("DONE")


if __name__ == "__main__":
    main()
