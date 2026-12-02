import argparse
import ast
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(".")

DEFAULT_PRED = (
    ROOT
    / "outputs/pecv_countgd_baseline/per_box_77/"
      "per_box_predictions.csv"
)

DEFAULT_ANN = (
    ROOT
    / "data/fscd147/FSC147_384_V2/annotations/"
      "annotation_FSC147_384.json"
)

DEFAULT_IMG = (
    ROOT
    / "data/fscd147/FSC147_384_V2/images_384_VarV2"
)

DEFAULT_META = (
    ROOT
    / "generated/presence/pecv_count_ground_truth.csv"
)


# ============================================================
# Utilities
# ============================================================

def norm(name):
    return "".join(
        ch for ch in str(name).lower()
        if ch.isalnum()
    )


def make_colmap(df):
    return {
        norm(c): c
        for c in df.columns
    }


def get_col(cols, *names):
    for name in names:
        key = norm(name)

        if key in cols:
            return cols[key]

    return None


def to_float(value):

    try:
        return float(value)

    except Exception:
        return None


def parse_sequence(value):

    if value is None:
        return None

    if (
        isinstance(value, float)
        and math.isnan(value)
    ):
        return None

    if isinstance(
        value,
        (list, tuple, np.ndarray)
    ):
        return list(value)

    text = str(value).strip()

    if not text:
        return None

    if text.lower() == "nan":
        return None

    for parser in (
        json.loads,
        ast.literal_eval,
    ):

        try:

            result = parser(text)

            if isinstance(
                result,
                (list, tuple, np.ndarray)
            ):
                return list(result)

        except Exception:
            pass

    return None


# ============================================================
# Bounding box parsing
# ============================================================

def convert_box(values, fmt):

    values = [
        float(x)
        for x in values
    ]

    if fmt == "xyxy":

        return values

    if fmt == "xywh":

        x, y, w, h = values

        return [
            x,
            y,
            x + w,
            y + h,
        ]

    if fmt == "cxcywh":

        cx, cy, w, h = values

        return [
            cx - w / 2,
            cy - h / 2,
            cx + w / 2,
            cy + h / 2,
        ]

    raise ValueError(fmt)


def parse_bbox(
    row,
    cols,
    bbox_format,
):

    # --------------------------------------------------------
    # Explicit xyxy columns
    # --------------------------------------------------------

    groups = [

        (
            "pred_x1",
            "pred_y1",
            "pred_x2",
            "pred_y2",
        ),

        (
            "x1",
            "y1",
            "x2",
            "y2",
        ),

        (
            "box_x1",
            "box_y1",
            "box_x2",
            "box_y2",
        ),

        (
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
        ),

        (
            "pred_bbox_x1",
            "pred_bbox_y1",
            "pred_bbox_x2",
            "pred_bbox_y2",
        ),
    ]

    for group in groups:

        keys = [
            get_col(cols, name)
            for name in group
        ]

        if all(keys):

            values = [
                to_float(row[k])
                for k in keys
            ]

            if all(
                v is not None
                for v in values
            ):

                return values, "xyxy-columns"


    # --------------------------------------------------------
    # Center-width-height columns
    # --------------------------------------------------------

    groups = [

        (
            "cx",
            "cy",
            "w",
            "h",
        ),

        (
            "pred_cx",
            "pred_cy",
            "pred_w",
            "pred_h",
        ),

        (
            "center_x",
            "center_y",
            "width",
            "height",
        ),
    ]

    for group in groups:

        keys = [
            get_col(cols, name)
            for name in group
        ]

        if all(keys):

            values = [
                to_float(row[k])
                for k in keys
            ]

            if all(
                v is not None
                for v in values
            ):

                return (
                    convert_box(
                        values,
                        "cxcywh",
                    ),
                    "cxcywh-columns",
                )


    # --------------------------------------------------------
    # Serialized bbox column
    # --------------------------------------------------------

    for name in (
        "bbox",
        "pred_bbox",
        "pred_box",
        "box",
        "coordinates",
        "coords",
    ):

        key = get_col(
            cols,
            name,
        )

        if key is None:
            continue

        values = parse_sequence(
            row[key]
        )

        if (
            values is None
            or len(values) != 4
        ):
            continue

        if bbox_format == "auto":

            # Default assumption:
            # generic serialized bbox is xyxy.
            #
            # If this gives invalid geometry,
            # the user can rerun with
            # --bbox-format cxcywh
            # or --bbox-format xywh.

            candidate = convert_box(
                values,
                "xyxy",
            )

            return (
                candidate,
                "generic-xyxy",
            )

        return (
            convert_box(
                values,
                bbox_format,
            ),
            "generic-" + bbox_format,
        )

    return None, None


# ============================================================
# Coordinate conversion
# ============================================================

def scale_box(
    box,
    image_width,
    image_height,
    coord_mode,
):

    box = [
        float(x)
        for x in box
    ]

    if coord_mode == "normalized":

        return [
            box[0] * image_width,
            box[1] * image_height,
            box[2] * image_width,
            box[3] * image_height,
        ]

    if (
        coord_mode == "auto"
        and max(abs(x) for x in box) <= 1.5
    ):

        return [
            box[0] * image_width,
            box[1] * image_height,
            box[2] * image_width,
            box[3] * image_height,
        ]

    return box


# ============================================================
# Geometry
# ============================================================

def point_inside_box(
    box,
    point,
):

    x0, y0, x1, y1 = box
    px, py = point

    return (
        x0 <= px <= x1
        and
        y0 <= py <= y1
    )


def box_center(box):

    x0, y0, x1, y1 = box

    return (
        (x0 + x1) / 2,
        (y0 + y1) / 2,
    )


def distance(
    a,
    b,
):

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1],
    )


def exemplar_median_area(
    annotation,
):

    areas = []

    for polygon in annotation.get(
        "box_examples_coordinates",
        [],
    ):

        xs = [
            float(p[0])
            for p in polygon
        ]

        ys = [
            float(p[1])
            for p in polygon
        ]

        if not xs or not ys:
            continue

        width = max(xs) - min(xs)
        height = max(ys) - min(ys)

        areas.append(
            width * height
        )

    if not areas:
        return float("nan")

    return float(
        np.median(areas)
    )


# ============================================================
# One-to-one localization matching
# ============================================================

def localize_predictions(
    predictions,
    gt_points,
):

    used_gt = set()
    covered_gt = set()

    details = []

    # High confidence prediction gets
    # first chance to claim a GT point.
    ordered = sorted(
        enumerate(predictions),
        key=lambda item: -item[1]["score"],
    )

    for original_index, pred in ordered:

        box = pred["bbox"]

        inside_ids = [

            index

            for index, point
            in enumerate(gt_points)

            if point_inside_box(
                box,
                point,
            )
        ]

        # Physical GT coverage is independent of one-to-one assignment.
        # Every GT point inside any prediction is considered covered.
        covered_gt.update(inside_ids)

        new_ids = [

            index

            for index in inside_ids

            if index not in used_gt
        ]

        assigned_gt = None

        # ----------------------------------------------------
        # Case 1: new target found
        # ----------------------------------------------------

        if new_ids:

            pred_center = box_center(
                box
            )

            assigned_gt = min(
                new_ids,
                key=lambda index:
                    distance(
                        pred_center,
                        gt_points[index],
                    ),
            )

            used_gt.add(
                assigned_gt
            )

            if len(inside_ids) == 1:

                status = "MATCH"

            else:

                # One predicted box covers
                # multiple target objects.
                status = "MERGED_BOX"


        # ----------------------------------------------------
        # Case 2: box overlaps an object
        # that another prediction already claimed
        # ----------------------------------------------------

        elif inside_ids:

            status = "DUPLICATE_BOX"


        # ----------------------------------------------------
        # Case 3: no GT object inside
        # ----------------------------------------------------

        else:

            status = "UNMATCHED"


        cx, cy = box_center(
            box
        )

        item = dict(pred)

        item.update({

            "pred_index":
                original_index,

            "inside_gt_count":
                len(inside_ids),

            "inside_gt_indices":
                ";".join(
                    map(
                        str,
                        inside_ids,
                    )
                ),

            "assigned_gt_index":
                (
                    -1
                    if assigned_gt is None
                    else assigned_gt
                ),

            "status":
                status,

            "center_x":
                cx,

            "center_y":
                cy,
        })

        if assigned_gt is not None:

            item[
                "center_distance_to_gt_px"
            ] = distance(
                (cx, cy),
                gt_points[
                    assigned_gt
                ],
            )

        else:

            item[
                "center_distance_to_gt_px"
            ] = float("nan")

        details.append(item)

    missed_gt = [

        index

        for index in range(
            len(gt_points)
        )

        if index not in covered_gt
    ]

    return (
        details,
        used_gt,
        covered_gt,
        missed_gt,
    )


# ============================================================
# Visualization
# ============================================================

def draw_visualization(
    image_path,
    output_path,
    query,
    gt_points,
    predictions,
    gt_count,
    pred_count,
):

    image = Image.open(
        image_path
    ).convert("RGB")

    draw = ImageDraw.Draw(
        image
    )

    font = ImageFont.load_default()

    # --------------------------------------------------------
    # GT points
    # --------------------------------------------------------

    for index, (x, y) in enumerate(
        gt_points
    ):

        radius = 3

        draw.ellipse(
            (
                x - radius,
                y - radius,
                x + radius,
                y + radius,
            ),
            fill="blue",
            outline="white",
        )


    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    for pred in predictions:

        x0, y0, x1, y1 = pred[
            "bbox"
        ]

        status = pred[
            "status"
        ]

        if status == "MATCH":

            color = "lime"

        elif status == "MERGED_BOX":

            color = "orange"

        elif status == "DUPLICATE_BOX":

            color = "yellow"

        else:

            color = "red"

        draw.rectangle(
            (
                x0,
                y0,
                x1,
                y1,
            ),
            outline=color,
            width=2,
        )

        if status != "MATCH":

            label = (
                f"{status[:3]} "
                f"{pred['score']:.2f}"
            )

            draw.text(
                (
                    x0 + 2,
                    y0 + 2,
                ),
                label,
                fill=color,
                font=font,
                stroke_width=1,
                stroke_fill="black",
            )


    # --------------------------------------------------------
    # Header
    # --------------------------------------------------------

    header_height = 48

    header = Image.new(
        "RGB",
        (
            image.width,
            header_height,
        ),
        "black",
    )

    header_draw = ImageDraw.Draw(
        header
    )

    header_draw.text(
        (
            8,
            6,
        ),
        (
            f"{Path(image_path).name} | "
            f"{query} | "
            f"GT={gt_count} "
            f"PRED={pred_count}"
        ),
        fill="white",
        font=font,
    )

    header_draw.text(
        (
            8,
            24,
        ),
        (
            "blue=GT | green=match | "
            "orange=merged | yellow=duplicate | "
            "red=unmatched"
        ),
        fill="white",
        font=font,
    )

    canvas = Image.new(
        "RGB",
        (
            image.width,
            image.height + header_height,
        ),
        "white",
    )

    canvas.paste(
        header,
        (0, 0),
    )

    canvas.paste(
        image,
        (0, header_height),
    )

    canvas.save(
        output_path
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pred_csv",
        default=str(
            DEFAULT_PRED
        ),
    )

    parser.add_argument(
        "--annotation",
        default=str(
            DEFAULT_ANN
        ),
    )

    parser.add_argument(
        "--image_root",
        default=str(
            DEFAULT_IMG
        ),
    )

    parser.add_argument(
        "--meta",
        default=str(
            DEFAULT_META
        ),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.40,
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=15,
    )

    parser.add_argument(
        "--bbox-format",
        choices=[
            "auto",
            "xyxy",
            "xywh",
            "cxcywh",
        ],
        default="auto",
    )

    parser.add_argument(
        "--coord-mode",
        choices=[
            "auto",
            "pixel",
            "normalized",
        ],
        default="auto",
    )

    args = parser.parse_args()


    pred_path = Path(
        args.pred_csv
    )

    ann_path = Path(
        args.annotation
    )

    image_root = Path(
        args.image_root
    )

    if not pred_path.exists():

        raise SystemExit(
            f"Missing prediction CSV:\n"
            f"{pred_path}"
        )

    if not ann_path.exists():

        raise SystemExit(
            f"Missing annotation JSON:\n"
            f"{ann_path}"
        )


    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    df = pd.read_csv(
        pred_path
    )

    cols = make_colmap(
        df
    )

    print("=" * 90)
    print(
        "COUNTGD++ TARGET LOCALIZATION AUDIT"
    )
    print("=" * 90)

    print(
        "Prediction CSV:",
        pred_path,
    )

    print(
        "Rows:",
        len(df),
    )

    print(
        "Columns:",
        list(df.columns),
    )


    file_col = get_col(
        cols,
        "file_name",
        "filename",
        "image",
        "image_name",
    )

    score_col = get_col(
        cols,
        "score",
        "confidence",
        "max_score",
        "pred_score",
    )

    query_col = get_col(
        cols,
        "query",
        "caption",
        "text",
    )

    if file_col is None:

        raise SystemExit(
            "Could not find file_name column."
        )

    if score_col is None:

        raise SystemExit(
            "Could not find score column."
        )


    # --------------------------------------------------------
    # Load FSC147 annotations
    # --------------------------------------------------------

    with open(
        ann_path,
        "r",
    ) as f:

        annotations = json.load(f)


    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    output_root = (
        ROOT
        / "outputs"
        / "pecv_countgd_baseline"
        / "localization_77"
    )

    visualization_root = (
        output_root
        / "visualizations"
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    visualization_root.mkdir(
        parents=True,
        exist_ok=True,
    )


    per_detection = []
    per_image = []

    bbox_modes = {}

    skipped = 0


    # ========================================================
    # Process each image
    # ========================================================

    for file_name, group in df.groupby(
        file_col,
        sort=False,
    ):

        file_name = str(
            file_name
        )

        if file_name not in annotations:

            print(
                "SKIP annotation:",
                file_name,
            )

            skipped += 1

            continue


        image_path = (
            image_root
            / file_name
        )

        if not image_path.exists():

            print(
                "SKIP image:",
                image_path,
            )

            skipped += 1

            continue


        image = Image.open(
            image_path
        )

        width, height = image.size


        # ----------------------------------------------------
        # Ground-truth points
        # ----------------------------------------------------

        gt_points = [

            (
                float(point[0]),
                float(point[1]),
            )

            for point
            in annotations[
                file_name
            ].get(
                "points",
                [],
            )
        ]


        gt_count = len(
            gt_points
        )


        # ----------------------------------------------------
        # Exemplar area
        # ----------------------------------------------------

        exemplar_area = (
            exemplar_median_area(
                annotations[
                    file_name
                ]
            )
        )


        # ----------------------------------------------------
        # Filter predictions at threshold
        # ----------------------------------------------------

        predictions = []


        for _, row in group.iterrows():

            score = to_float(
                row[score_col]
            )

            if score is None:
                continue

            if score < args.threshold:
                continue


            bbox, bbox_mode = (
                parse_bbox(
                    row,
                    cols,
                    args.bbox_format,
                )
            )


            if bbox is None:

                raise SystemExit(
                    "\nCould not parse bbox "
                    f"for {file_name}.\n"
                    "Available columns:\n"
                    f"{list(df.columns)}\n\n"
                    "Try --bbox-format "
                    "cxcywh or xywh."
                )


            bbox = scale_box(
                bbox,
                width,
                height,
                args.coord_mode,
            )


            x0, y0, x1, y1 = bbox


            if x1 <= x0 or y1 <= y0:

                raise SystemExit(
                    f"\nInvalid bbox for "
                    f"{file_name}: {bbox}\n"
                    "Try --bbox-format "
                    "cxcywh or xywh."
                )


            area = (
                (x1 - x0)
                * (y1 - y0)
            )


            if (
                exemplar_area == exemplar_area
                and exemplar_area > 0
            ):

                area_ratio = (
                    area
                    / exemplar_area
                )

            else:

                area_ratio = float(
                    "nan"
                )


            predictions.append({

                "file_name":
                    file_name,

                "query":
                    (
                        str(
                            row[query_col]
                        )
                        if query_col
                        else ""
                    ),

                "score":
                    score,

                "bbox":
                    bbox,

                "width":
                    x1 - x0,

                "height":
                    y1 - y0,

                "area":
                    area,

                "exemplar_area_ratio":
                    area_ratio,
            })


            bbox_modes[
                bbox_mode
            ] = (
                bbox_modes.get(
                    bbox_mode,
                    0,
                )
                + 1
            )


        # ----------------------------------------------------
        # Localization
        # ----------------------------------------------------

        details, used_gt, covered_gt, missed_gt = (
            localize_predictions(
                predictions,
                gt_points,
            )
        )


        pred_count = len(
            predictions
        )

        one_to_one_matches = len(used_gt)


        unmatched = sum(

            d["status"]
            == "UNMATCHED"

            for d in details
        )


        duplicates = sum(

            d["status"]
            == "DUPLICATE_BOX"

            for d in details
        )


        merged = sum(

            d["status"]
            == "MERGED_BOX"

            for d in details
        )


        singleton_matches = sum(
            d["status"] == "MATCH"
            for d in details
        )

        target_bearing_predictions = (
            pred_count - unmatched
        )

        unassigned_gt = (
            gt_count - one_to_one_matches
        )

        # Hard sanity checks: these must hold for every image.
        assert 0 <= len(covered_gt) <= gt_count
        assert 0 <= one_to_one_matches <= min(gt_count, pred_count)
        assert one_to_one_matches == singleton_matches + merged
        assert pred_count == singleton_matches + merged + duplicates + unmatched
        assert len(covered_gt) >= one_to_one_matches
        assert len(missed_gt) == gt_count - len(covered_gt)


        count_error = (
            pred_count
            - gt_count
        )


        if pred_count:

            localization_precision = (
                one_to_one_matches
                / pred_count
            )

        else:

            localization_precision = 0.0


        if gt_count:

            localization_recall = (
                one_to_one_matches
                / gt_count
            )

            coverage_recall = (
                len(covered_gt)
                / gt_count
            )

        else:

            localization_recall = 0.0
            coverage_recall = 0.0


        if (
            localization_precision
            + localization_recall
            > 0
        ):

            localization_f1 = (

                2
                * localization_precision
                * localization_recall

                / (

                    localization_precision
                    + localization_recall
                )
            )

        else:

            localization_f1 = 0.0


        center_distances = [

            d[
                "center_distance_to_gt_px"
            ]

            for d in details

            if np.isfinite(
                d[
                    "center_distance_to_gt_px"
                ]
            )
        ]


        ratios = [

            d[
                "exemplar_area_ratio"
            ]

            for d in details

            if np.isfinite(
                d[
                    "exemplar_area_ratio"
                ]
            )
        ]


        localization_failure = (
            len(missed_gt)
            + unmatched
            + duplicates
            + merged
        )


        query = (
            str(
                group[
                    query_col
                ].iloc[0]
            )
            if query_col
            else ""
        )


        per_image.append({

            "file_name":
                file_name,

            "query":
                query,

            "gt_count":
                gt_count,

            "pred_count":
                pred_count,

            "count_error":
                count_error,

            "covered_gt":
                len(covered_gt),

            "missed_gt":
                len(missed_gt),

            "unassigned_gt":
                unassigned_gt,

            "one_to_one_matches":
                one_to_one_matches,

            "singleton_matches":
                singleton_matches,

            "target_bearing_predictions":
                target_bearing_predictions,

            "unmatched_predictions":
                unmatched,

            "duplicate_boxes":
                duplicates,

            "merged_boxes":
                merged,

            "gt_coverage_recall":
                coverage_recall,

            "localization_precision":
                localization_precision,

            "localization_recall":
                localization_recall,

            "localization_f1":
                localization_f1,

            "pure_fp_rate":
                (
                    unmatched / pred_count
                    if pred_count
                    else 0.0
                ),

            "target_bearing_prediction_rate":
                (
                    target_bearing_predictions / pred_count
                    if pred_count
                    else 0.0
                ),

            "singleton_match_rate":
                (
                    singleton_matches / pred_count
                    if pred_count
                    else 0.0
                ),

            "duplicate_rate":
                (
                    duplicates / pred_count
                    if pred_count
                    else 0.0
                ),

            "merged_box_rate":
                (
                    merged / pred_count
                    if pred_count
                    else 0.0
                ),

            "mean_center_distance_px":
                (
                    float(
                        np.mean(
                            center_distances
                        )
                    )
                    if center_distances
                    else float("nan")
                ),

            "median_center_distance_px":
                (
                    float(
                        np.median(
                            center_distances
                        )
                    )
                    if center_distances
                    else float("nan")
                ),

            "median_pred_exemplar_area_ratio":
                (
                    float(
                        np.median(
                            ratios
                        )
                    )
                    if ratios
                    else float("nan")
                ),

            "max_pred_exemplar_area_ratio":
                (
                    float(
                        np.max(
                            ratios
                        )
                    )
                    if ratios
                    else float("nan")
                ),

            "localization_failure":
                localization_failure,
        })


        # ----------------------------------------------------
        # Per-detection output
        # ----------------------------------------------------

        for detail in details:

            item = dict(
                detail
            )

            bbox = item.pop(
                "bbox"
            )

            item[
                "x0"
            ] = bbox[0]

            item[
                "y0"
            ] = bbox[1]

            item[
                "x1"
            ] = bbox[2]

            item[
                "y1"
            ] = bbox[3]

            per_detection.append(
                item
            )


    # ========================================================
    # Save
    # ========================================================

    image_df = pd.DataFrame(
        per_image
    )

    detection_df = pd.DataFrame(
        per_detection
    )


    if len(image_df):

        image_df = image_df.sort_values(
            [
                "localization_failure",
                "missed_gt",
                "unmatched_predictions",
                "count_error",
            ],
            ascending=[
                False,
                False,
                False,
                False,
            ],
        )


    image_output = (
        output_root
        / "per_image_localization.csv"
    )

    detection_output = (
        output_root
        / "per_detection_localization.csv"
    )


    image_df.to_csv(
        image_output,
        index=False,
    )

    detection_df.to_csv(
        detection_output,
        index=False,
    )


    # ========================================================
    # Visualization: TOP K
    # ========================================================

    top_images = image_df.head(
        args.topk
    )


    for _, row in top_images.iterrows():

        file_name = row[
            "file_name"
        ]

        gt_points = [

            (
                float(point[0]),
                float(point[1]),
            )

            for point
            in annotations[
                file_name
            ].get(
                "points",
                [],
            )
        ]


        image_detections = (
            detection_df[
                detection_df[
                    "file_name"
                ]
                == file_name
            ]
            .to_dict(
                "records"
            )
        )


        visualization_predictions = []


        for item in image_detections:

            visualization_predictions.append({

                "bbox": [

                    item["x0"],
                    item["y0"],
                    item["x1"],
                    item["y1"],

                ],

                "score":
                    item["score"],

                "status":
                    item["status"],
            })


        output_path = (
            visualization_root
            / (
                f"{Path(file_name).stem}"
                f"__thr_{args.threshold:.2f}"
                ".png"
            )
        )


        draw_visualization(

            image_root
            / file_name,

            output_path,

            row["query"],

            gt_points,

            visualization_predictions,

            int(
                row["gt_count"]
            ),

            int(
                row["pred_count"]
            ),
        )


    # ========================================================
    # Global summary
    # ========================================================

    total_gt = int(
        image_df[
            "gt_count"
        ].sum()
    )

    total_predictions = int(
        image_df[
            "pred_count"
        ].sum()
    )

    total_matches = int(
        image_df[
            "one_to_one_matches"
        ].sum()
    )

    total_covered = int(
        image_df[
            "covered_gt"
        ].sum()
    )

    total_missed = int(
        image_df[
            "missed_gt"
        ].sum()
    )

    total_unmatched = int(
        image_df[
            "unmatched_predictions"
        ].sum()
    )

    total_duplicates = int(
        image_df[
            "duplicate_boxes"
        ].sum()
    )

    total_merged = int(
        image_df[
            "merged_boxes"
        ].sum()
    )

    total_singleton_matches = int(
        image_df[
            "singleton_matches"
        ].sum()
    )

    total_target_bearing = int(
        image_df[
            "target_bearing_predictions"
        ].sum()
    )

    total_unassigned_gt = int(
        image_df[
            "unassigned_gt"
        ].sum()
    )


    global_precision = (
        total_matches
        / total_predictions
        if total_predictions
        else 0.0
    )


    global_recall = (
        total_matches
        / total_gt
        if total_gt
        else 0.0
    )


    global_coverage = (
        total_covered
        / total_gt
        if total_gt
        else 0.0
    )

    target_bearing_prediction_rate = (
        total_target_bearing / total_predictions
        if total_predictions
        else 0.0
    )

    singleton_match_rate = (
        total_singleton_matches / total_predictions
        if total_predictions
        else 0.0
    )


    if (
        global_precision
        + global_recall
        > 0
    ):

        global_f1 = (

            2
            * global_precision
            * global_recall

            / (
                global_precision
                + global_recall
            )
        )

    else:

        global_f1 = 0.0


    summary = {

        "threshold":
            args.threshold,

        "images":
            len(image_df),

        "skipped":
            skipped,

        "total_gt":
            total_gt,

        "total_predictions":
            total_predictions,

        "one_to_one_matches":
            total_matches,

        "singleton_matches":
            total_singleton_matches,

        "target_bearing_predictions":
            total_target_bearing,

        "unassigned_gt":
            total_unassigned_gt,

        "covered_gt":
            total_covered,

        "missed_gt":
            total_missed,

        "unmatched_predictions":
            total_unmatched,

        "duplicate_boxes":
            total_duplicates,

        "merged_boxes":
            total_merged,

        "gt_coverage_recall":
            global_coverage,

        "target_bearing_prediction_rate":
            target_bearing_prediction_rate,

        "singleton_match_rate":
            singleton_match_rate,

        # These are one-to-one assignment metrics. MERGED_BOX counts
        # as one assigned detection, so do not interpret this F1 as
        # strict count-valid localization quality.
        "localization_precision":
            global_precision,

        "localization_recall":
            global_recall,

        "localization_f1":
            global_f1,

        "bbox_parse_modes":
            bbox_modes,
    }


    summary_path = (
        output_root
        / "summary.json"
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


    # ========================================================
    # Print result
    # ========================================================

    print()
    print("=" * 90)
    print(
        "LOCALIZATION SUMMARY"
    )
    print("=" * 90)

    for key, value in summary.items():

        print(
            f"{key:32s}: {value}"
        )


    print()
    print("=" * 90)
    print(
        f"TOP {min(args.topk, len(image_df))} "
        "LOCALIZATION FAILURES"
    )
    print("=" * 90)


    columns = [

        "file_name",
        "query",
        "gt_count",
        "pred_count",
        "count_error",
        "covered_gt",
        "missed_gt",
        "unassigned_gt",
        "one_to_one_matches",
        "singleton_matches",
        "unmatched_predictions",
        "duplicate_boxes",
        "merged_boxes",
        "localization_precision",
        "localization_recall",
        "localization_f1",

    ]


    if len(image_df):

        print(
            image_df[
                columns
            ]
            .head(args.topk)
            .to_string(
                index=False
            )
        )


    print()
    print("=" * 90)
    print(
        "SANITY CHECK"
    )
    print("=" * 90)

    print(
        "Expected prediction count "
        "at threshold 0.40: 3543"
    )

    print(
        "Actual prediction count:",
        total_predictions,
    )

    if total_predictions == 3543:

        print(
            "PASS: threshold filtering "
            "matches previous analysis."
        )

    else:

        print(
            "WARNING: prediction count "
            "does NOT match previous "
            "threshold analysis."
        )

    print()
    print(
        "Per-image CSV:",
        image_output,
    )

    print(
        "Per-detection CSV:",
        detection_output,
    )

    print(
        "Summary:",
        summary_path,
    )

    print(
        "Visualizations:",
        visualization_root,
    )

    print()
    print(
        "DONE"
    )
    print("=" * 90)


if __name__ == "__main__":

    main()

