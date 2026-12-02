import os
import sys
import json
import math
import argparse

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

CHECKPOINT = (
    "third_party/CountGDPlusPlus/"
    "checkpoints/countgd_plusplus.pth"
)

OUT_DIR = (
    "outputs/pecv_countgd_baseline"
)


def load_annotations():

    with open(
        ANNOTATION,
        "r",
    ) as f:

        return json.load(f)


def build_annotation_map(data):

    return {
        name: item
        for name, item in data.items()
    }


def make_positive_prompts(
    image,
    annotation,
):

    points = []

    boxes = annotation[
        "box_examples_coordinates"
    ]

    # Use exactly 3 real FSC147 exemplars.
    boxes = boxes[:3]

    for box in boxes:

        x1 = float(box[0][0])
        y1 = float(box[0][1])

        x2 = float(box[2][0])
        y2 = float(box[2][1])

        # CountGD++ exemplar format:
        # [x1, y1, 2.0, x2, y2, 3.0]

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


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="0 = all samples",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("COUNTGD++ PECV - 3 FSC147 EXEMPLARS")
    print("=" * 70)

    # ------------------------------------------------------------
    # LOAD METADATA
    # ------------------------------------------------------------

    df = pd.read_csv(META)

    if args.limit > 0:
        df = df.head(args.limit).copy()

    print("Metadata samples:", len(df))

    print(
        "Positive:",
        int((df["gt_presence"] == 1).sum())
    )

    print(
        "Negative:",
        int((df["gt_presence"] == 0).sum())
    )

    # ------------------------------------------------------------
    # LOAD FSC147 ANNOTATIONS
    # ------------------------------------------------------------

    annotations = load_annotations()

    annotation_map = build_annotation_map(
        annotations
    )

    # ------------------------------------------------------------
    # LOAD MODEL ONCE
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("Loading CountGD++")
    print("=" * 70)

    parser_app = get_args_parser()
    app_args = parser_app.parse_args([])

    device = get_device()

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

    model = model.to(device)
    model.eval()

    print("Device:", device)
    print("Model ready.")

    # ------------------------------------------------------------
    # INFERENCE
    # ------------------------------------------------------------

    results = []

    print()
    print("=" * 70)
    print("RUNNING PECV")
    print("=" * 70)

    for idx, row in df.iterrows():

        file_name = str(
            row["file_name"]
        )

        query = str(
            row["query"]
        )

        gt_presence = int(
            row["gt_presence"]
        )

        gt_count = int(
            row["gt_count"]
        )

        pair_type = str(
            row["pair_type"]
        )

        scene_class = str(
            row["scene_class"]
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

        # --------------------------------------------------------
        # POSITIVE:
        # use 3 real FSC147 visual exemplars
        # --------------------------------------------------------

        if gt_presence == 1:

            if file_name not in annotation_map:

                print(
                    f"[{idx + 1:03d}] SKIP {file_name}: "
                    "annotation not found"
                )

                continue

            annotation = annotation_map[
                file_name
            ]

            positive_prompts = (
                make_positive_prompts(
                    image,
                    annotation,
                )
            )

            num_exemplars = len(
                positive_prompts["points"]
            )

        # --------------------------------------------------------
        # NEGATIVE:
        # NO target exemplar
        # --------------------------------------------------------

        else:

            positive_prompts = (
                make_empty_prompts(
                    image
                )
            )

            num_exemplars = 0

        # --------------------------------------------------------
        # CountGD++ prediction
        # --------------------------------------------------------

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

        pred_count = len(boxes)

        if len(scores):

            max_score = float(scores.max())

        else:

            max_score = 0.0

        error = (
            pred_count -
            gt_count
        )

        abs_error = abs(error)

        print(
            f"[{idx + 1:03d}/{len(df):03d}] "
            f"{file_name:>10} | "
            f"{query:<30} | "
            f"GT={gt_count:<4} "
            f"PRED={pred_count:<4} "
            f"ERR={error:+4} "
            f"score={max_score:.4f} "
            f"ex={num_exemplars}"
        )

        results.append(
            {
                "sample_id":
                    int(row["sample_id"]),

                "file_name":
                    file_name,

                "scene_class":
                    scene_class,

                "query":
                    query,

                "pair_type":
                    pair_type,

                "gt_presence":
                    gt_presence,

                "gt_count":
                    gt_count,

                "pred_count":
                    pred_count,

                "error":
                    error,

                "abs_error":
                    abs_error,

                "max_score":
                    max_score,

                "num_exemplars":
                    num_exemplars,
            }
        )

    # ------------------------------------------------------------
    # RESULTS DATAFRAME
    # ------------------------------------------------------------

    result_df = pd.DataFrame(
        results
    )

    if len(result_df) == 0:

        raise RuntimeError(
            "No valid predictions."
        )

    result_df["exact"] = (
        result_df["pred_count"]
        ==
        result_df["gt_count"]
    )

    result_df["within_1"] = (
        result_df["abs_error"]
        <= 1
    )

    # ------------------------------------------------------------
    # METRICS
    # ------------------------------------------------------------

    mae = float(
        result_df["abs_error"].mean()
    )

    rmse = math.sqrt(
        float(
            (
                result_df["error"] ** 2
            ).mean()
        )
    )

    exact_accuracy = float(
        result_df["exact"].mean()
    )

    within_1_accuracy = float(
        result_df["within_1"].mean()
    )

    over_count_rate = float(
        (
            result_df["error"] > 0
        ).mean()
    )

    under_count_rate = float(
        (
            result_df["error"] < 0
        ).mean()
    )

    zero_count_accuracy = float(
        (
            result_df["pred_count"] == 0
        ).mean()
    )

    positive = result_df[
        result_df["gt_count"] > 0
    ]

    negative = result_df[
        result_df["gt_count"] == 0
    ]

    if len(positive):

        positive_mae = float(
            positive["abs_error"].mean()
        )

        positive_exact = float(
            positive["exact"].mean()
        )

    else:

        positive_mae = float("nan")
        positive_exact = float("nan")

    if len(negative):

        negative_zero_accuracy = float(
            (
                negative["pred_count"] == 0
            ).mean()
        )

    else:

        negative_zero_accuracy = float(
            "nan"
        )

    summary = {

        "num_samples":
            int(len(result_df)),

        "positive_samples":
            int(len(positive)),

        "negative_samples":
            int(len(negative)),

        "exact_count_accuracy":
            exact_accuracy,

        "within_1_accuracy":
            within_1_accuracy,

        "mae":
            mae,

        "rmse":
            rmse,

        "over_count_rate":
            over_count_rate,

        "under_count_rate":
            under_count_rate,

        "zero_count_accuracy":
            zero_count_accuracy,

        "positive_mae":
            positive_mae,

        "positive_exact_count_accuracy":
            positive_exact,

        "negative_zero_accuracy":
            negative_zero_accuracy,
    }

    # ------------------------------------------------------------
    # SAVE
    # ------------------------------------------------------------

    os.makedirs(
        OUT_DIR,
        exist_ok=True
    )

    prediction_path = os.path.join(
        OUT_DIR,
        "exemplar_154_predictions.csv"
    )

    summary_path = os.path.join(
        OUT_DIR,
        "exemplar_154_summary.json"
    )

    result_df.to_csv(
        prediction_path,
        index=False
    )

    with open(
        summary_path,
        "w"
    ) as f:

        json.dump(
            summary,
            f,
            indent=2
        )

    # ------------------------------------------------------------
    # SUMMARY
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    for key, value in summary.items():

        print(
            f"{key:<35}: {value}"
        )

    # ------------------------------------------------------------
    # TOP ERRORS
    # ------------------------------------------------------------

    print()
    print("=" * 70)
    print("TOP 20 COUNTING ERRORS")
    print("=" * 70)

    print(
        result_df
        .sort_values(
            "abs_error",
            ascending=False
        )
        [
            [
                "file_name",
                "query",
                "gt_presence",
                "gt_count",
                "pred_count",
                "error",
                "max_score",
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print("NEGATIVE SAMPLES WITH HIGHEST HALLUCINATED COUNTS")
    print("=" * 70)

    print(
        negative
        .sort_values(
            "pred_count",
            ascending=False
        )
        [
            [
                "file_name",
                "query",
                "gt_count",
                "pred_count",
                "error",
                "max_score",
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print("POSITIVE SAMPLES WITH HIGHEST COUNTING ERRORS")
    print("=" * 70)

    print(
        positive
        .sort_values(
            "abs_error",
            ascending=False
        )
        [
            [
                "file_name",
                "query",
                "gt_count",
                "pred_count",
                "error",
                "max_score",
            ]
        ]
        .head(20)
        .to_string(
            index=False
        )
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        "Predictions:",
        prediction_path
    )

    print(
        "Summary:",
        summary_path
    )


if __name__ == "__main__":
    main()
