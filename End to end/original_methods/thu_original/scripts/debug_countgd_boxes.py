import os
import sys
import json
import argparse
import re

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageDraw, ImageFont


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


from app import (
    build_model_and_transforms,
    get_args_parser,
    get_device,
    preprocess,
    get_box_inputs,
    CONF_THRESH,
)

from util.misc import nested_tensor_from_tensor_list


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

OUT_DIR = (
    "outputs/pecv_countgd_baseline/"
    "box_debug"
)


# ============================================================
# HELPERS
# ============================================================

def safe_name(text):
    return re.sub(
        r"[^a-zA-Z0-9_.-]+",
        "_",
        str(text),
    )


def make_positive_prompts(image, annotation):
    points = []

    boxes = annotation["box_examples_coordinates"][:3]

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


def normalized_box_to_pixel(box, image_w, image_h):

    cx, cy, bw, bh = [
        float(x)
        for x in box
    ]

    x1 = (cx - bw / 2.0) * image_w
    y1 = (cy - bh / 2.0) * image_h

    x2 = (cx + bw / 2.0) * image_w
    y2 = (cy + bh / 2.0) * image_h

    x1 = max(0, min(image_w - 1, x1))
    y1 = max(0, min(image_h - 1, y1))

    x2 = max(0, min(image_w - 1, x2))
    y2 = max(0, min(image_h - 1, y2))

    return (
        x1,
        y1,
        x2,
        y2,
    )


def draw_overlay(
    image,
    boxes,
    scores,
    gt_points,
    exemplar_boxes,
    title,
):

    vis = image.copy().convert("RGB")

    draw = ImageDraw.Draw(vis)

    W, H = vis.size

    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    header_h = 55

    header = Image.new(
        "RGB",
        (W, header_h),
        "black",
    )

    vis2 = Image.new(
        "RGB",
        (W, H + header_h),
        "black",
    )

    vis2.paste(
        header,
        (0, 0),
    )

    vis2.paste(
        vis,
        (0, header_h),
    )

    vis = vis2

    draw = ImageDraw.Draw(vis)

    draw.text(
        (10, 10),
        title,
        fill="white",
    )

    # --------------------------------------------------------
    # Coordinate offset because of header
    # --------------------------------------------------------

    offset_y = header_h

    # --------------------------------------------------------
    # GT points
    #
    # GREEN = ground-truth object centers
    # --------------------------------------------------------

    for i, point in enumerate(gt_points):

        x = float(point[0])
        y = float(point[1]) + offset_y

        r = 5

        draw.ellipse(
            [
                x - r,
                y - r,
                x + r,
                y + r,
            ],
            outline="lime",
            width=3,
        )

    # --------------------------------------------------------
    # FSC147 exemplar boxes
    #
    # BLUE = real exemplar boxes
    # --------------------------------------------------------

    for i, box in enumerate(exemplar_boxes):

        x1 = float(box[0][0])
        y1 = float(box[0][1]) + offset_y

        x2 = float(box[2][0])
        y2 = float(box[2][1]) + offset_y

        draw.rectangle(
            [
                x1,
                y1,
                x2,
                y2,
            ],
            outline="blue",
            width=4,
        )

        draw.text(
            (x1, y1),
            f"E{i+1}",
            fill="blue",
        )

    # --------------------------------------------------------
    # Predicted boxes
    #
    # RED = CountGD++ predictions
    # --------------------------------------------------------

    for i, (box, score) in enumerate(
        zip(boxes, scores)
    ):

        x1, y1, x2, y2 = (
            normalized_box_to_pixel(
                box,
                W,
                H - header_h,
            )
        )

        y1 += offset_y
        y2 += offset_y

        draw.rectangle(
            [
                x1,
                y1,
                x2,
                y2,
            ],
            outline="red",
            width=3,
        )

        label = (
            f"{i+1}:{float(score):.2f}"
        )

        draw.text(
            (x1, y1),
            label,
            fill="red",
        )

    return vis


def run_forward(
    model,
    transform,
    image,
    positive_prompts,
    query,
    device,
):

    input_image, input_image_pos_exemplar, pos_exemplar = (
        preprocess(
            transform,
            image,
            positive_prompts,
        )
    )

    input_images = (
        input_image
        .unsqueeze(0)
        .to(device)
    )

    input_image_pos_exemplars = (
        input_image_pos_exemplar
        .unsqueeze(0)
        .to(device)
    )

    pos_exemplars = [
        pos_exemplar.to(device)
    ]

    caption = (
        query
        + " . "
    )

    with torch.no_grad():

        output = model(
            nested_tensor_from_tensor_list(
                input_images
            ),
            nested_tensor_from_tensor_list(
                input_image_pos_exemplars
            ),
            pos_exemplars,
            [],
            [],
            captions=[caption],
        )

    return output


def extract_predictions(output):

    input_ids = (
        output["input_ids"][0]
    )

    logits = (
        output["pred_logits"]
        .sigmoid()[0]
    )

    boxes = (
        output["pred_boxes"][0]
    )

    dot_idx = None

    for idx, token in enumerate(input_ids):

        if int(token) == 1012:
            dot_idx = idx
            break

    if dot_idx is None:
        raise RuntimeError(
            "Could not find '.' token (1012)."
        )

    pos_logits = (
        logits[:, :dot_idx + 1]
    )

    neg_logits = (
        logits[:, dot_idx + 1:]
    )

    pos_scores = (
        pos_logits.max(dim=-1)
        .values
    )

    # --------------------------------------------------------
    # Stage 1
    # Same confidence threshold as CountGD++ app
    # --------------------------------------------------------

    stage1_mask = (
        pos_scores
        > CONF_THRESH
    )

    stage1_boxes = (
        boxes[stage1_mask]
    )

    stage1_pos_scores = (
        pos_scores[stage1_mask]
    )

    stage1_neg_scores = (
        neg_logits
        .max(dim=-1)
        .values[stage1_mask]
    )

    # --------------------------------------------------------
    # Stage 2
    # Positive score must beat negative score
    # --------------------------------------------------------

    stage2_mask = (
        stage1_pos_scores
        > stage1_neg_scores
    )

    final_boxes = (
        stage1_boxes[stage2_mask]
    )

    final_scores = (
        stage1_pos_scores[stage2_mask]
    )

    return {
        "raw_boxes": boxes.detach().cpu().numpy(),
        "raw_pos_scores": pos_scores.detach().cpu().numpy(),

        "stage1_boxes": stage1_boxes.detach().cpu().numpy(),
        "stage1_scores": stage1_pos_scores.detach().cpu().numpy(),

        "final_boxes": final_boxes.detach().cpu().numpy(),
        "final_scores": final_scores.detach().cpu().numpy(),

        "raw_count": int(boxes.shape[0]),
        "stage1_count": int(stage1_boxes.shape[0]),
        "final_count": int(final_boxes.shape[0]),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    print("=" * 70)
    print("COUNTGD++ BOX LOCALIZATION DEBUG")
    print("=" * 70)

    df = pd.read_csv(META)

    df = df.head(
        args.limit
    ).copy()

    with open(ANNOTATION, "r") as f:
        annotations = json.load(f)

    print(
        "Samples:",
        len(df),
    )

    print(
        "Confidence threshold:",
        CONF_THRESH,
    )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print("Loading CountGD++")
    print("=" * 70)

    parser_app = get_args_parser()
    app_args = parser_app.parse_args([])

    device = get_device()

    old_cwd = os.getcwd()

    try:

        os.chdir(
            COUNTGD_ROOT
        )

        app_args.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )

        model, transform = (
            build_model_and_transforms(
                app_args
            )
        )

    finally:

        os.chdir(
            old_cwd
        )

    model = model.to(device)
    model.eval()

    print(
        "Device:",
        device,
    )

    print(
        "Model ready."
    )

    # --------------------------------------------------------
    # Run
    # --------------------------------------------------------

    results = []

    print()
    print("=" * 70)
    print("RUNNING BOX DEBUG")
    print("=" * 70)

    for idx, row in df.iterrows():

        file_name = str(
            row["file_name"]
        )

        query = str(
            row["query"]
        )

        gt_count = int(
            row["gt_count"]
        )

        gt_presence = int(
            row["gt_presence"]
        )

        image_path = os.path.join(
            IMAGE_ROOT,
            file_name,
        )

        image = (
            Image
            .open(image_path)
            .convert("RGB")
        )

        ann = annotations.get(
            file_name
        )

        if ann is None:

            print(
                "SKIP:",
                file_name,
                "annotation missing",
            )

            continue

        if gt_presence == 1:

            positive_prompts = (
                make_positive_prompts(
                    image,
                    ann,
                )
            )

        else:

            positive_prompts = {
                "image": image,
                "points": [],
            }

        output = run_forward(
            model,
            transform,
            image,
            positive_prompts,
            query,
            device,
        )

        pred = extract_predictions(
            output
        )

        final_boxes = pred[
            "final_boxes"
        ]

        final_scores = pred[
            "final_scores"
        ]

        # ----------------------------------------------------
        # GT points
        #
        # For positive:
        #   actual queried objects
        #
        # For negative:
        #   scene objects are shown only as reference
        # ----------------------------------------------------

        gt_points = ann.get(
            "points",
            [],
        )

        exemplar_boxes = ann.get(
            "box_examples_coordinates",
            [],
        )[:3]

        # ----------------------------------------------------
        # Visualization
        # ----------------------------------------------------

        title = (
            f"{file_name} | "
            f"query={query} | "
            f"GT={gt_count} | "
            f"PRED={len(final_boxes)} | "
            f"stage1={pred['stage1_count']}"
        )

        vis = draw_overlay(
            image,
            final_boxes,
            final_scores,
            gt_points,
            exemplar_boxes
            if gt_presence == 1
            else [],
            title,
        )

        out_name = (
            safe_name(
                file_name
                + "__"
                + query
                + "__boxes.png"
            )
        )

        out_path = os.path.join(
            OUT_DIR,
            out_name,
        )

        vis.save(
            out_path
        )

        # ----------------------------------------------------
        # Save JSON
        # ----------------------------------------------------

        json_data = {
            "file_name": file_name,
            "query": query,
            "gt_presence": gt_presence,
            "gt_count": gt_count,

            "raw_count": pred[
                "raw_count"
            ],

            "stage1_count": pred[
                "stage1_count"
            ],

            "final_count": pred[
                "final_count"
            ],

            "confidence_threshold": float(
                CONF_THRESH
            ),

            "final_boxes_normalized_cxcywh": (
                pred[
                    "final_boxes"
                ].tolist()
            ),

            "final_scores": (
                pred[
                    "final_scores"
                ].tolist()
            ),
        }

        json_path = os.path.join(
            OUT_DIR,
            safe_name(
                file_name
                + "__"
                + query
                + "__boxes.json"
            ),
        )

        with open(
            json_path,
            "w",
        ) as f:

            json.dump(
                json_data,
                f,
                indent=2,
            )

        # ----------------------------------------------------
        # Print
        # ----------------------------------------------------

        print(
            f"[{len(results)+1:03d}/{len(df):03d}] "
            f"{file_name:>10} | "
            f"{query:<25} | "
            f"GT={gt_count:<4} | "
            f"stage1={pred['stage1_count']:<4} | "
            f"PRED={pred['final_count']:<4}"
        )

        results.append(
            {
                "file_name": file_name,
                "query": query,
                "gt_presence": gt_presence,
                "gt_count": gt_count,
                "stage1_count": pred[
                    "stage1_count"
                ],
                "pred_count": pred[
                    "final_count"
                ],
                "max_score": (
                    float(
                        final_scores.max()
                    )
                    if len(final_scores)
                    else 0.0
                ),
                "visualization": out_path,
            }
        )

    # --------------------------------------------------------
    # Summary CSV
    # --------------------------------------------------------

    result_df = pd.DataFrame(
        results
    )

    csv_path = os.path.join(
        OUT_DIR,
        "box_debug_summary.csv",
    )

    result_df.to_csv(
        csv_path,
        index=False,
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        "Visualizations:",
        OUT_DIR,
    )

    print(
        "Summary:",
        csv_path,
    )

    print()

    print(
        result_df.to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
