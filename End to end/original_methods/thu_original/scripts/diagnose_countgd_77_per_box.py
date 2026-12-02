import os
import sys
import json
import argparse

import numpy as np
import pandas as pd
from PIL import Image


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
    get_device,
    predict,
    get_args_parser,
)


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


OUTPUT_DIR = (
    "outputs/pecv_countgd_baseline/"
    "per_box_77"
)


def load_annotations():

    with open(ANNOTATION, "r") as f:
        return json.load(f)


def point_in_box(point, box):

    x, y = point

    x1, y1, x2, y2 = box

    return (
        x1 <= x <= x2
        and
        y1 <= y <= y2
    )


def center_of_box(box):

    x1, y1, x2, y2 = box

    return (
        (x1 + x2) / 2.0,
        (y1 + y2) / 2.0,
    )


def match_predictions_to_gt(
    boxes,
    scores,
    gt_points,
):

    results = []

    used_gt = set()

    for idx, (box, score) in enumerate(
        zip(boxes, scores),
        start=1
    ):

        box = [
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
        ]

        score = float(score)

        inside = []

        for gt_idx, point in enumerate(
            gt_points
        ):

            if point_in_box(
                point,
                box
            ):
                inside.append(
                    gt_idx
                )

        # Prefer an unused GT point.
        matched_gt = None

        for gt_idx in inside:

            if gt_idx not in used_gt:

                matched_gt = gt_idx
                break

        if matched_gt is not None:

            used_gt.add(
                matched_gt
            )

        cx, cy = center_of_box(box)

        results.append(
            {
                "pred_index": idx,
                "score": score,

                "x1": box[0],
                "y1": box[1],
                "x2": box[2],
                "y2": box[3],

                "center_x": cx,
                "center_y": cy,

                "contains_gt_point":
                    len(inside) > 0,

                "matched_gt":
                    matched_gt is not None,

                "matched_gt_index":
                    matched_gt
                    if matched_gt is not None
                    else -1,

                "num_gt_points_inside":
                    len(inside),
            }
        )

    return results


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=77,
    )

    args = parser.parse_args()

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    print("=" * 80)
    print("COUNTGD++ 77-IMAGE PER-BOX DIAGNOSTIC")
    print("=" * 80)

    df = pd.read_csv(META)

    # Same positive protocol as baseline.
    df = df[
        df["gt_presence"] == 1
    ].copy()

    df = df.head(
        args.limit
    )

    annotations = load_annotations()

    print(
        "Positive samples:",
        len(df)
    )

    print()
    print("=" * 80)
    print("LOADING COUNTGD++")
    print("=" * 80)

    parser_app = get_args_parser()
    app_args = parser_app.parse_args([])

    old_cwd = os.getcwd()

    try:

        os.chdir(COUNTGD_ROOT)

        app_args.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )

        model, transform = (
            build_model_and_transforms(
                app_args
            )
        )

    finally:

        os.chdir(old_cwd)

    device = get_device()

    model = model.to(device)
    model.eval()

    print("Device:", device)
    print("Model ready.")

    print()
    print("=" * 80)
    print("RUNNING PER-BOX DIAGNOSTIC")
    print("=" * 80)

    all_rows = []
    image_rows = []

    for row_idx, (_, row) in enumerate(
        df.iterrows(),
        start=1
    ):

        file_name = str(
            row["file_name"]
        )

        query = str(
            row["query"]
        )

        gt_count = int(
            row["gt_count"]
        )

        image_path = os.path.join(
            IMAGE_ROOT,
            file_name
        )

        image = (
            Image
            .open(image_path)
            .convert("RGB")
        )

        if file_name not in annotations:

            print(
                f"[{row_idx:03d}/{len(df):03d}] "
                f"{file_name} | "
                "ANNOTATION MISSING"
            )

            continue

        ann = annotations[
            file_name
        ]

        # Real FSC147 visual exemplars.
        exemplar_boxes = (
            ann[
                "box_examples_coordinates"
            ][:3]
        )

        points = []

        for box in exemplar_boxes:

            x1 = float(
                box[0][0]
            )

            y1 = float(
                box[0][1]
            )

            x2 = float(
                box[2][0]
            )

            y2 = float(
                box[2][1]
            )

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

        positive_prompts = {
            "image": image,
            "points": points,
        }

        boxes, scores = predict(
            model,
            transform,
            image,
            query,
            positive_prompts,
            [],
            [],
            device,
        )

        # Convert CountGD normalized cx,cy,w,h
        # to pixel xyxy.
        img_w, img_h = image.size

        pixel_boxes = []

        for box in boxes:

            cx, cy, w, h = [
                float(x)
                for x in box
            ]

            x1 = (
                cx - w / 2.0
            ) * img_w

            y1 = (
                cy - h / 2.0
            ) * img_h

            x2 = (
                cx + w / 2.0
            ) * img_w

            y2 = (
                cy + h / 2.0
            ) * img_h

            pixel_boxes.append(
                [
                    x1,
                    y1,
                    x2,
                    y2,
                ]
            )

        gt_points = []

        for point in ann["points"]:

            gt_points.append(
                [
                    float(point[0]),
                    float(point[1]),
                ]
            )

        matched = match_predictions_to_gt(
            pixel_boxes,
            scores,
            gt_points,
        )

        for item in matched:

            item["file_name"] = (
                file_name
            )

            item["query"] = query

            item["gt_count"] = (
                gt_count
            )

            all_rows.append(item)

        true_count = sum(
            x["matched_gt"]
            for x in matched
        )

        contains_count = sum(
            x["contains_gt_point"]
            for x in matched
        )

        pred_count = len(
            matched
        )

        print(
            f"[{row_idx:03d}/{len(df):03d}] "
            f"{file_name:10s} | "
            f"{query:28s} | "
            f"GT={gt_count:4d} | "
            f"PRED={pred_count:4d} | "
            f"GT-match={true_count:4d} | "
            f"contains-GT={contains_count:4d}"
        )

        image_rows.append(
            {
                "file_name": file_name,
                "query": query,
                "gt_count": gt_count,
                "pred_count": pred_count,
                "matched_gt_count": true_count,
                "contains_gt_count": contains_count,
                "false_positive_count":
                    pred_count - true_count,
            }
        )

    box_csv = os.path.join(
        OUTPUT_DIR,
        "per_box_predictions.csv"
    )

    image_csv = os.path.join(
        OUTPUT_DIR,
        "per_image_summary.csv"
    )

    pd.DataFrame(
        all_rows
    ).to_csv(
        box_csv,
        index=False
    )

    pd.DataFrame(
        image_rows
    ).to_csv(
        image_csv,
        index=False
    )

    print()
    print("=" * 80)
    print("SAVED")
    print("=" * 80)

    print(
        "Per-box:",
        box_csv
    )

    print(
        "Per-image:",
        image_csv
    )

    print()
    print("=" * 80)
    print("GLOBAL SCORE ANALYSIS")
    print("=" * 80)

    box_df = pd.DataFrame(
        all_rows
    )

    if len(box_df) == 0:

        print(
            "No predictions found."
        )

        return

    for name, subset in [
        (
            "MATCHED GT",
            box_df[
                box_df[
                    "matched_gt"
                ]
            ]
        ),
        (
            "FALSE POSITIVE",
            box_df[
                ~box_df[
                    "matched_gt"
                ]
            ]
        ),
    ]:

        print()
        print(name)

        if len(subset) == 0:

            print(
                "  count: 0"
            )

            continue

        scores = (
            subset["score"]
        )

        print(
            "  count :",
            len(subset)
        )

        print(
            "  mean  :",
            float(scores.mean())
        )

        print(
            "  median:",
            float(scores.median())
        )

        print(
            "  min   :",
            float(scores.min())
        )

        print(
            "  max   :",
            float(scores.max())
        )

        for threshold in [
            0.30,
            0.50,
            0.60,
            0.70,
            0.80,
            0.90,
            0.95,
        ]:

            n = int(
                (
                    scores >= threshold
                ).sum()
            )

            print(
                f"  >= {threshold:.2f}:",
                n
            )

    print()
    print("=" * 80)
    print("DONE")
    print("=" * 80)


if __name__ == "__main__":
    main()
