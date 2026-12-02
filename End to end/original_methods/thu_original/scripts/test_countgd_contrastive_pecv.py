import os
import sys
import json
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


# ============================================================
# BUILD EXEMPLAR PROMPT
# ============================================================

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


def empty_prompt(image):

    return {
        "image": image,
        "points": [],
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

    print("=" * 70)
    print("COUNTGD++ PECV CONTRASTIVE PROMPT TEST")
    print("=" * 70)

    df = pd.read_csv(META)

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

    model = model.to(device)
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
    # RUN
    # ========================================================

    print()
    print("=" * 70)
    print("RUNNING THREE PROMPT MODES")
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

        # ----------------------------------------------------
        # REAL EXEMPLAR OF THE OBJECT PRESENT IN THE IMAGE
        # ----------------------------------------------------

        scene_exemplar = (
            make_exemplar_prompt(
                image,
                annotation,
                num_exemplars=3,
            )
        )

        # ----------------------------------------------------
        # MODE A
        #
        # Original current setup
        #
        # query only
        # ----------------------------------------------------

        positive_prompt_A = (
            empty_prompt(image)
        )

        boxes_A, scores_A = predict(
            model,
            transform,
            image,
            query,
            positive_prompt_A,
            [],
            [],
            device,
        )

        pred_A = len(boxes_A)

        # ----------------------------------------------------
        # MODE B
        #
        # query + negative text
        #
        # No negative visual exemplar yet
        # ----------------------------------------------------

        positive_prompt_B = (
            empty_prompt(image)
        )

        boxes_B, scores_B = predict(
            model,
            transform,
            image,
            query,
            positive_prompt_B,
            [scene_class],
            [],
            device,
        )

        pred_B = len(boxes_B)

        # ----------------------------------------------------
        # MODE C
        #
        # query
        # +
        # negative text
        # +
        # negative visual exemplar
        #
        # For negative PECV sample:
        # scene_class is the actual object in image.
        # Its 3 FSC147 exemplars are used as NEGATIVE
        # visual exemplars.
        #
        # For positive sample:
        # use normal positive visual exemplars.
        # ----------------------------------------------------

        if gt_presence == 1:

            positive_prompt_C = (
                scene_exemplar
            )

            negative_texts_C = []

            negative_prompts_C = []

        else:

            positive_prompt_C = (
                empty_prompt(image)
            )

            negative_texts_C = [
                scene_class
            ]

            negative_prompts_C = [
                scene_exemplar
            ]

        boxes_C, scores_C = predict(
            model,
            transform,
            image,
            query,
            positive_prompt_C,
            negative_texts_C,
            negative_prompts_C,
            device,
        )

        pred_C = len(boxes_C)

        # ----------------------------------------------------
        # PRINT
        # ----------------------------------------------------

        print()
        print(
            f"[{sample_idx:03d}/{len(df):03d}] "
            f"{file_name:<10} | "
            f"query={query:<20} | "
            f"scene={scene_class:<25}"
        )

        print(
            f"    GT       : {gt_count}"
        )

        print(
            f"    Mode A   : {pred_A}"
        )

        print(
            f"    Mode B   : {pred_B}"
        )

        print(
            f"    Mode C   : {pred_C}"
        )

        if gt_presence == 0:

            print(
                "    NEGATIVE : "
                "query object is absent"
            )

            print(
                f"    A/B/C    : "
                f"{pred_A} -> "
                f"{pred_B} -> "
                f"{pred_C}"
            )

        else:

            print(
                "    POSITIVE : "
                "query object is present"
            )

            print(
                f"    error A/B/C: "
                f"{pred_A - gt_count:+d} / "
                f"{pred_B - gt_count:+d} / "
                f"{pred_C - gt_count:+d}"
            )

        results.append(
            {
                "file_name":
                    file_name,

                "query":
                    query,

                "scene_class":
                    scene_class,

                "gt_presence":
                    gt_presence,

                "gt_count":
                    gt_count,

                "mode_A_count":
                    pred_A,

                "mode_B_count":
                    pred_B,

                "mode_C_count":
                    pred_C,

                "mode_A_max_score":
                    (
                        float(scores_A.max())
                        if len(scores_A)
                        else 0.0
                    ),

                "mode_B_max_score":
                    (
                        float(scores_B.max())
                        if len(scores_B)
                        else 0.0
                    ),

                "mode_C_max_score":
                    (
                        float(scores_C.max())
                        if len(scores_C)
                        else 0.0
                    ),
            }
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    result_df = pd.DataFrame(
        results
    )

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print()

    print(
        result_df.to_string(
            index=False
        )
    )

    # --------------------------------------------------------
    # Positive
    # --------------------------------------------------------

    pos = result_df[
        result_df["gt_presence"] == 1
    ]

    neg = result_df[
        result_df["gt_presence"] == 0
    ]

    if len(pos):

        print()
        print(
            "POSITIVE SAMPLES"
        )

        print(
            "Mode A MAE:",
            (
                pos["mode_A_count"]
                - pos["gt_count"]
            ).abs().mean()
        )

        print(
            "Mode B MAE:",
            (
                pos["mode_B_count"]
                - pos["gt_count"]
            ).abs().mean()
        )

        print(
            "Mode C MAE:",
            (
                pos["mode_C_count"]
                - pos["gt_count"]
            ).abs().mean()
        )

    # --------------------------------------------------------
    # Negative
    # --------------------------------------------------------

    if len(neg):

        print()
        print(
            "NEGATIVE SAMPLES"
        )

        print(
            "Mode A mean count:",
            neg["mode_A_count"].mean()
        )

        print(
            "Mode B mean count:",
            neg["mode_B_count"].mean()
        )

        print(
            "Mode C mean count:",
            neg["mode_C_count"].mean()
        )

        print(
            "Mode A zero accuracy:",
            (
                neg["mode_A_count"] == 0
            ).mean()
        )

        print(
            "Mode B zero accuracy:",
            (
                neg["mode_B_count"] == 0
            ).mean()
        )

        print(
            "Mode C zero accuracy:",
            (
                neg["mode_C_count"] == 0
            ).mean()
        )

    # ========================================================
    # SAVE
    # ========================================================

    out_path = (
        "outputs/pecv_countgd_baseline/"
        "contrastive_4_results.csv"
    )

    result_df.to_csv(
        out_path,
        index=False,
    )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)

    print(
        "Saved:",
        out_path,
    )


if __name__ == "__main__":
    main()
