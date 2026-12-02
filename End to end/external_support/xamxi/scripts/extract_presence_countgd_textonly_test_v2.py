#!/usr/bin/env python3

import argparse
import contextlib
import csv
import io
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image


ROOT = Path(".").resolve()

COUNTGD_ROOT = (
    ROOT /
    "third_party/CountGDPlusPlus"
)

DATA_ROOT = (
    ROOT /
    "generated/fsc147_presence_v4"
)

OUT_ROOT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "official_test_v2"
)


sys.path.insert(
    0,
    str(COUNTGD_ROOT),
)

import app as countgd_app


RAW = {}


def empty_prompt(image):

    return {
        "image": image,
        "points": [],
    }


def capture_prediction(
    model_output,
):

    input_ids = (
        model_output[
            "input_ids"
        ][0]
        .detach()
    )

    logits = (
        model_output[
            "pred_logits"
        ]
        .sigmoid()[0]
        .detach()
    )

    boxes = (
        model_output[
            "pred_boxes"
        ][0]
        .detach()
    )

    period = (
        input_ids
        ==
        1012
    ).nonzero(
        as_tuple=False
    ).flatten()

    if len(period) == 0:
        raise RuntimeError(
            "No period token 1012."
        )

    split_idx = int(
        period[0].item()
    )

    pos_logits = logits[
        :,
        : split_idx + 1
    ]

    rest_logits = logits[
        :,
        split_idx + 1:
    ]

    pos_score = (
        pos_logits
        .max(
            dim=-1
        )
        .values
    )

    if rest_logits.shape[1] > 0:

        rest_score = (
            rest_logits
            .max(
                dim=-1
            )
            .values
        )

    else:

        rest_score = (
            torch.zeros_like(
                pos_score
            )
        )

    threshold = float(
        countgd_app.CONF_THRESH
    )

    stage1 = (
        pos_score
        >
        threshold
    )

    stage2 = (
        stage1
        &
        (
            pos_score
            >
            rest_score
        )
    )

    scores = (
        pos_score[
            stage2
        ]
    )

    RAW.clear()

    RAW.update({
        "input_ids":
            input_ids.cpu(),

        "logits":
            logits.cpu(),

        "boxes":
            boxes.cpu(),

        "split_idx":
            split_idx,

        "pos_score":
            pos_score.cpu(),

        "rest_score":
            rest_score.cpu(),

        "stage1":
            stage1.cpu(),

        "stage2":
            stage2.cpu(),
    })

    return (
        boxes[
            stage2
        ]
        .cpu()
        .numpy(),

        scores
        .cpu()
        .numpy(),
    )


def topk_mean(
    x,
    k,
):

    x = np.asarray(
        x,
        dtype=np.float32,
    )

    k = min(
        k,
        len(x),
    )

    if k == 0:
        return 0.0

    ind = np.argpartition(
        x,
        -k,
    )[-k:]

    return float(
        x[ind].mean()
    )


def extract_features():

    pos = (
        RAW["pos_score"]
        .numpy()
        .astype(
            np.float32
        )
    )

    rest = (
        RAW["rest_score"]
        .numpy()
        .astype(
            np.float32
        )
    )

    logits = (
        RAW["logits"]
        .numpy()
        .astype(
            np.float32
        )
    )

    split_idx = int(
        RAW[
            "split_idx"
        ]
    )

    stage1 = (
        RAW["stage1"]
        .numpy()
        .astype(bool)
    )

    stage2 = (
        RAW["stage2"]
        .numpy()
        .astype(bool)
    )

    if split_idx > 1:

        content = (
            logits[
                :,
                1:split_idx
            ]
            .max(
                axis=1
            )
        )

    else:

        content = (
            pos.copy()
        )

    margin = (
        pos -
        rest
    )

    return {
        "native_threshold":
            float(
                countgd_app.CONF_THRESH
            ),

        "native_count":
            int(
                stage2.sum()
            ),

        "stage1_count":
            int(
                stage1.sum()
            ),

        "stage1_fraction":
            float(
                stage1.mean()
            ),

        "stage2_fraction":
            float(
                stage2.mean()
            ),

        "pos_max":
            float(
                pos.max()
            ),

        "pos_mean":
            float(
                pos.mean()
            ),

        "pos_std":
            float(
                pos.std()
            ),

        "pos_q90":
            float(
                np.quantile(
                    pos,
                    0.90,
                )
            ),

        "pos_q95":
            float(
                np.quantile(
                    pos,
                    0.95,
                )
            ),

        "pos_q99":
            float(
                np.quantile(
                    pos,
                    0.99,
                )
            ),

        "pos_top5_mean":
            topk_mean(
                pos,
                5,
            ),

        "pos_top10_mean":
            topk_mean(
                pos,
                10,
            ),

        "content_max":
            float(
                content.max()
            ),

        "content_top5_mean":
            topk_mean(
                content,
                5,
            ),

        "content_top10_mean":
            topk_mean(
                content,
                10,
            ),

        "margin_max":
            float(
                margin.max()
            ),

        "margin_mean":
            float(
                margin.mean()
            ),

        "margin_top5_mean":
            topk_mean(
                margin,
                5,
            ),

        "margin_top10_mean":
            topk_mean(
                margin,
                10,
            ),
    }


def load_model():

    parser = (
        countgd_app
        .get_args_parser()
    )

    args = (
        parser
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

        args.pretrain_model_path = (
            "checkpoints/"
            "countgd_plusplus.pth"
        )

        model, transform = (
            countgd_app
            .build_model_and_transforms(
                args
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

    return (
        model,
        transform,
        device,
    )


def main():

    p = argparse.ArgumentParser()

    p.add_argument(
        "--split",
        required=True,
        choices=[
            "test",
        ],
    )

    p.add_argument(
        "--resume",
        action="store_true",
    )

    p.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    args = p.parse_args()

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    src = (
        DATA_ROOT /
        "test_pairs_1301.csv"
    )

    out = (
        OUT_ROOT /
        "test_countgd_features.csv"
    )

    df = pd.read_csv(
        src
    )

    # Presence bottleneck only:
    # positive vs semantic-hard negative.
    df = df[
        df[
            "pair_type"
        ].isin([
            "VERIFIED_PRESENT_FSC147",
            "VERIFIED_ABSENT_HARD_NEGATIVE",
        ])
    ].copy()

    df = df.reset_index(
        drop=True
    )

    if args.limit > 0:

        df = df.head(
            args.limit
        ).copy()

    done = set()

    if (
        args.resume
        and
        out.exists()
    ):

        old = pd.read_csv(
            out
        )

        done = set(
            old[
                "pair_id"
            ]
            .astype(str)
        )

        print(
            "Resume rows:",
            len(done),
        )

    model, transform, device = (
        load_model()
    )

    print(
        "Device:",
        device
    )

    print(
        "Split:",
        args.split
    )

    print(
        "Pairs:",
        len(df)
    )

    print(
        "Native threshold:",
        countgd_app.CONF_THRESH
    )

    if abs(
        float(
            countgd_app.CONF_THRESH
        )
        -
        0.23
    ) > 1e-8:

        raise RuntimeError(
            "Expected frozen native "
            "threshold 0.23."
        )

    original = (
        countgd_app
        .get_boxes_from_prediction
    )

    countgd_app.get_boxes_from_prediction = (
        capture_prediction
    )

    fieldnames = [
        "pair_id",
        "split",
        "file_name",
        "source_class",
        "query",
        "pair_type",
        "presence_label",

        "native_threshold",
        "native_count",
        "stage1_count",
        "stage1_fraction",
        "stage2_fraction",

        "pos_max",
        "pos_mean",
        "pos_std",
        "pos_q90",
        "pos_q95",
        "pos_q99",
        "pos_top5_mean",
        "pos_top10_mean",

        "content_max",
        "content_top5_mean",
        "content_top10_mean",

        "margin_max",
        "margin_mean",
        "margin_top5_mean",
        "margin_top10_mean",
    ]

    write_header = (
        not out.exists()
        or
        not args.resume
    )

    mode = (
        "a"
        if
        args.resume
        and
        out.exists()
        else
        "w"
    )

    try:

        with out.open(
            mode,
            newline="",
        ) as f:

            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
            )

            if write_header:
                writer.writeheader()

            processed = 0

            for idx, row in (
                df.iterrows()
            ):

                pair_id = str(
                    row["pair_id"]
                )

                if pair_id in done:
                    continue

                image = (
                    Image.open(
                        str(
                            row[
                                "image_path"
                            ]
                        )
                    )
                    .convert("RGB")
                )

                RAW.clear()

                with torch.no_grad():

                    # app.py is verbose;
                    # keep the extraction log readable.
                    with contextlib.redirect_stdout(
                        io.StringIO()
                    ):

                        countgd_app.predict(
                            model,
                            transform,
                            image,
                            str(
                                row["query"]
                            ),

                            # SAME protocol for
                            # positive and negative.
                            empty_prompt(
                                image
                            ),

                            [],
                            [],
                            device,
                        )

                if not RAW:
                    raise RuntimeError(
                        f"Raw capture failed: "
                        f"{pair_id}"
                    )

                feat = (
                    extract_features()
                )

                record = {
                    "pair_id":
                        pair_id,

                    "split":
                        args.split,

                    "file_name":
                        str(
                            row[
                                "file_name"
                            ]
                        ),

                    "source_class":
                        str(
                            row[
                                "source_class"
                            ]
                        ),

                    "query":
                        str(
                            row["query"]
                        ),

                    "pair_type":
                        str(
                            row[
                                "pair_type"
                            ]
                        ),

                    "presence_label":
                        int(
                            row[
                                "presence_label"
                            ]
                        ),

                    **feat,
                }

                writer.writerow(
                    record
                )

                f.flush()

                processed += 1

                if (
                    processed == 1
                    or
                    processed % 100 == 0
                ):

                    print(
                        f"{args.split}: "
                        f"{processed} new / "
                        f"{len(df)} total | "
                        f"{pair_id} | "
                        f"native_count="
                        f"{feat['native_count']} | "
                        f"pos_max="
                        f"{feat['pos_max']:.4f}"
                    )

    finally:

        countgd_app.get_boxes_from_prediction = (
            original
        )

    result = pd.read_csv(
        out
    )

    expected = 1301

    if args.limit == 0:

        unique = (
            result[
                "pair_id"
            ]
            .nunique()
        )

        if len(result) != expected:
            raise RuntimeError(
                f"Expected {expected} rows, "
                f"got {len(result)}"
            )

        if unique != expected:
            raise RuntimeError(
                f"Expected {expected} "
                f"unique pairs, got "
                f"{unique}"
            )

    print()
    print(
        "Saved:",
        out
    )

    print(
        "Rows:",
        len(result)
    )


if __name__ == "__main__":
    main()
