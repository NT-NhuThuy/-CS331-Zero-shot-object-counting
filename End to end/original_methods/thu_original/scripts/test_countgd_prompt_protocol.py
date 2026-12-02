import os
import sys
import json
import random
import argparse
import contextlib
import io

import numpy as np
import pandas as pd
import torch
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

OUT_DIR = (
    "outputs/pecv_countgd_baseline"
)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# PROMPTS
# ============================================================

def empty_prompt(image):

    return {
        "image": image,
        "points": [],
    }


def make_exemplar_prompt(
    image,
    annotation,
    num_exemplars=3,
):

    points = []

    boxes = annotation[
        "box_examples_coordinates"
    ][:num_exemplars]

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


# ============================================================
# RUN PREDICT QUIETLY
# ============================================================

def run_predict(
    model,
    transform,
    image,
    positive_text,
    positive_prompt,
    negative_texts,
    negative_prompts,
    device,
    seed=42,
):

    set_seed(seed)

    buffer = io.StringIO()

    try:

        with contextlib.redirect_stdout(buffer):

            boxes, scores = predict(
                model,
                transform,
                image,
                positive_text,
                positive_prompt,
                negative_texts,
                negative_prompts,
                device,
            )

    except Exception:

        print(buffer.getvalue())
        raise

    pred_count = len(boxes)

    if len(scores):

        max_score = float(
            np.max(scores)
        )

    else:

        max_score = 0.0

    return (
        pred_count,
        max_score,
    )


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

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    print("=" * 70)
    print("COUNTGD++ PECV - CORRECT PROMPT PROTOCOL")
    print("=" * 70)

    df = pd.read_csv(
        META
    )

    df = df.head(
        args.limit
    ).copy()

    with open(
        ANNOTATION,
        "r",
    ) as f:

        annotations = json.load(f)

    print(
        "Samples:",
        len(df),
    )

    print(
        "Positive:",
        int(
            (df["gt_presence"] == 1).sum()
        ),
    )

    print(
        "Negative:",
        int(
            (df["gt_presence"] == 0).sum()
        ),
    )

    # ========================================================
    # LOAD MODEL
    # ========================================================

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

    model = model.to(
        device
    )

    model.eval()

    print(
        "Device:",
        device,
    )

    print(
        "Model ready."
    )

    # ========================================================
    # RESULTS
    # ========================================================

    results = []

    # ========================================================
    # LOOP
    # ========================================================

    print()
    print("=" * 70)
    print("RUNNING")
    print("=" * 70)

    for sample_idx, (_, row) in enumerate(
        df.iterrows(),
        start=1,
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

        gt_presence = int(
            row["gt_presence"]
        )

        gt_count = int(
            row["gt_count"]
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

        if file_name not in annotations:

            print(
                "SKIP:",
                file_name,
                "annotation missing",
            )

            continue

        annotation = annotations[
            file_name
        ]

        scene_exemplar = (
            make_exemplar_prompt(
                image,
                annotation,
                3,
            )
        )

        empty = empty_prompt(
            image
        )

        row_result = {
            "file_name": file_name,
            "query": query,
            "scene_class": scene_class,
            "gt_presence": gt_presence,
            "gt_count": gt_count,
        }

        # ====================================================
        # BASE TEXT ONLY
        # ====================================================

        text_count, text_score = run_predict(
            model,
            transform,
            image,
            query,
            empty,
            [],
            [],
            device,
            args.seed,
        )

        row_result[
            "text_only_count"
        ] = text_count

        row_result[
            "text_only_score"
        ] = text_score

        # ====================================================
        # POSITIVE SAMPLE
        # ====================================================

        if gt_presence == 1:

            # ------------------------------------------------
            # Positive exemplar only
            # ------------------------------------------------

            pos_ex_count, pos_ex_score = (
                run_predict(
                    model,
                    transform,
                    image,
                    "",
                    scene_exemplar,
                    [],
                    [],
                    device,
                    args.seed,
                )
            )

            row_result[
                "positive_exemplar_only_count"
            ] = pos_ex_count

            row_result[
                "positive_exemplar_only_score"
            ] = pos_ex_score

            # ------------------------------------------------
            # Positive text + positive exemplar
            # ------------------------------------------------

            pos_both_count, pos_both_score = (
                run_predict(
                    model,
                    transform,
                    image,
                    query,
                    scene_exemplar,
                    [],
                    [],
                    device,
                    args.seed,
                )
            )

            row_result[
                "positive_text_exemplar_count"
            ] = pos_both_count

            row_result[
                "positive_text_exemplar_score"
            ] = pos_both_score

            print(
                f"[{sample_idx:03d}/{len(df):03d}] "
                f"{file_name:<10} | "
                f"POS | "
                f"{query:<20} | "
                f"GT={gt_count:<4} | "
                f"text={text_count:<4} | "
                f"ex={pos_ex_count:<4} | "
                f"text+ex={pos_both_count:<4}"
            )

        # ====================================================
        # NEGATIVE SAMPLE
        # ====================================================

        else:

            # ------------------------------------------------
            # Negative text only
            # ------------------------------------------------

            neg_text_count, neg_text_score = (
                run_predict(
                    model,
                    transform,
                    image,
                    query,
                    empty,
                    [scene_class],
                    [],
                    device,
                    args.seed,
                )
            )

            row_result[
                "negative_text_count"
            ] = neg_text_count

            row_result[
                "negative_text_score"
            ] = neg_text_score

            # ------------------------------------------------
            # Negative text + negative exemplar
            #
            # IMPORTANT:
            #
            # positive = query
            # negative = actual scene object
            #
            # This is the intended contrastive setup.
            # ------------------------------------------------

            neg_both_count, neg_both_score = (
                run_predict(
                    model,
                    transform,
                    image,
                    query,
                    empty,
                    [scene_class],
                    [scene_exemplar],
                    device,
                    args.seed,
                )
            )

            row_result[
                "negative_text_exemplar_count"
            ] = neg_both_count

            row_result[
                "negative_text_exemplar_score"
            ] = neg_both_score

            print(
                f"[{sample_idx:03d}/{len(df):03d}] "
                f"{file_name:<10} | "
                f"NEG | "
                f"{query:<20} | "
                f"GT=0    | "
                f"text={text_count:<4} | "
                f"neg_text={neg_text_count:<4} | "
                f"neg_text+ex={neg_both_count:<4}"
            )

        results.append(
            row_result
        )

    # ========================================================
    # DATAFRAME
    # ========================================================

    result_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 70)
    print("RESULT TABLE")
    print("=" * 70)

    print(
        result_df.to_string(
            index=False
        )
    )

    # ========================================================
    # POSITIVE SUMMARY
    # ========================================================

    pos = result_df[
        result_df["gt_presence"] == 1
    ]

    if len(pos):

        print()
        print("=" * 70)
        print("POSITIVE SUMMARY")
        print("=" * 70)

        text_mae = (
            pos["text_only_count"]
            - pos["gt_count"]
        ).abs().mean()

        ex_mae = (
            pos["positive_exemplar_only_count"]
            - pos["gt_count"]
        ).abs().mean()

        both_mae = (
            pos["positive_text_exemplar_count"]
            - pos["gt_count"]
        ).abs().mean()

        print(
            f"Text only MAE       : {text_mae:.4f}"
        )

        print(
            f"Exemplar only MAE   : {ex_mae:.4f}"
        )

        print(
            f"Text + exemplar MAE : {both_mae:.4f}"
        )

    # ========================================================
    # NEGATIVE SUMMARY
    # ========================================================

    neg = result_df[
        result_df["gt_presence"] == 0
    ]

    if len(neg):

        print()
        print("=" * 70)
        print("NEGATIVE SUMMARY")
        print("=" * 70)

        print(
            "Text only mean count       :",
            neg["text_only_count"].mean()
        )

        print(
            "Negative text mean count   :",
            neg["negative_text_count"].mean()
        )

        print(
            "Negative text + exemplar   :",
            neg[
                "negative_text_exemplar_count"
            ].mean()
        )

        print()

        print(
            "Text only zero accuracy    :",
            (
                neg["text_only_count"] == 0
            ).mean()
        )

        print(
            "Negative text zero accuracy:",
            (
                neg["negative_text_count"] == 0
            ).mean()
        )

        print(
            "Negative text+ex zero acc. :",
            (
                neg[
                    "negative_text_exemplar_count"
                ] == 0
            ).mean()
        )

    # ========================================================
    # SAVE
    # ========================================================

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    out_csv = os.path.join(
        OUT_DIR,
        "proper_prompt_protocol_results.csv",
    )

    result_df.to_csv(
        out_csv,
        index=False,
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        "Saved:",
        out_csv,
    )


if __name__ == "__main__":
    main()
