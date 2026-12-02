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

ROOT = Path(".").resolve()
COUNTGD_ROOT = ROOT / "third_party/CountGDPlusPlus"

sys.path.insert(0, str(COUNTGD_ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import app as countgd_app
import audit_decoder_query_embeddings as audit


PAIR_DIR = ROOT / "generated/query_semantic_v2"

OUT_DIR = (
    ROOT
    / "generated/query_semantic_v2/countgd_text_only"
)

ANNOTATION = (
    ROOT
    / "data/fscd147/FSC147_384_V2/"
      "annotations/annotation_FSC147_384.json"
)

IMAGE_ROOT = (
    ROOT
    / "data/fscd147/FSC147_384_V2/"
      "images_384_VarV2"
)


def build_model():

    args = (
        countgd_app
        .get_args_parser()
        .parse_args([])
    )

    device = countgd_app.get_device()

    old_cwd = os.getcwd()

    try:
        os.chdir(COUNTGD_ROOT)

        args.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )

        model, transform = (
            countgd_app
            .build_model_and_transforms(args)
        )

    finally:
        os.chdir(old_cwd)

    model = model.to(device)
    model.eval()

    return model, transform, device


def save_csv(rows, path):

    df = pd.DataFrame(rows)

    tmp = str(path) + ".tmp"

    df.to_csv(
        tmp,
        index=False,
    )

    os.replace(
        tmp,
        path,
    )


def count_inside(
    box,
    points,
):

    x0, y0, x1, y1 = map(
        float,
        box,
    )

    n = 0

    for p in points:

        x = float(p[0])
        y = float(p[1])

        if (
            x0 <= x <= x1
            and
            y0 <= y <= y1
        ):
            n += 1

    return n


def get_image_path(row):

    if (
        "image_path" in row.index
        and
        pd.notna(
            row["image_path"]
        )
    ):
        p = Path(
            str(row["image_path"])
        )

        if p.exists():
            return p

    p = (
        IMAGE_ROOT
        / str(row["file_name"])
    )

    if not p.exists():
        raise FileNotFoundError(p)

    return p


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        choices=["train", "val"],
        required=True,
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.23,
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
    )

    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=50,
    )

    args = parser.parse_args()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    pair_path = (
        PAIR_DIR
        / f"{args.split}_pairs.csv"
    )

    pairs = pd.read_csv(
        pair_path
    ).reset_index(drop=True)

    pairs["pair_id"] = [
        f"{args.split}_{i:06d}"
        for i in range(len(pairs))
    ]

    if args.limit > 0:

        pairs = (
            pairs
            .head(args.limit)
            .copy()
        )

        query_out = (
            OUT_DIR
            / f"{args.split}_queries_dryrun{args.limit}.csv"
        )

        summary_out = (
            OUT_DIR
            / f"{args.split}_pair_summary_dryrun{args.limit}.csv"
        )

    else:

        query_out = (
            OUT_DIR
            / f"{args.split}_queries.csv"
        )

        summary_out = (
            OUT_DIR
            / f"{args.split}_pair_summary.csv"
        )

    with open(
        ANNOTATION,
        "r",
    ) as f:
        annotations = json.load(f)

    print("=" * 100)
    print(
        "SEMANTIC V2 — COUNTGD TEXT-ONLY"
    )
    print("=" * 100)

    print("Split     :", args.split)
    print("Pairs     :", len(pairs))
    print("Threshold :", args.threshold)
    print("Protocol  : text_only")
    print("TEST      : NOT ACCESSED")
    print()

    query_rows = []
    summary_rows = []
    completed = set()

    if (
        not args.fresh
        and query_out.exists()
    ):
        old = pd.read_csv(query_out)

        query_rows = (
            old.to_dict("records")
        )

        print(
            "Resume query rows:",
            len(query_rows),
        )

    if (
        not args.fresh
        and summary_out.exists()
    ):
        old = pd.read_csv(summary_out)

        summary_rows = (
            old.to_dict("records")
        )

        completed = set(
            old["pair_id"]
            .astype(str)
            .tolist()
        )

        print(
            "Resume completed pairs:",
            len(completed),
        )

    model, transform, device = (
        build_model()
    )

    print("Device:", device)
    print()

    original_get_boxes = (
        countgd_app
        .get_boxes_from_prediction
    )

    countgd_app.get_boxes_from_prediction = (
        audit.capture_raw_prediction
    )

    newly_done = 0

    try:

        for _, row in pairs.iterrows():

            pair_id = str(
                row["pair_id"]
            )

            if pair_id in completed:
                continue

            file_name = str(
                row["file_name"]
            )

            scene_class = str(
                row["scene_class"]
            )

            query = str(
                row["query"]
            )

            pair_type = str(
                row["pair_type"]
            )

            proxy = int(
                row[
                    "semantic_label_proxy"
                ]
            )

            image = (
                Image.open(
                    get_image_path(row)
                )
                .convert("RGB")
            )

            width, height = image.size

            annotation = (
                annotations.get(
                    file_name
                )
            )

            if annotation is None:
                raise RuntimeError(
                    f"Missing annotation: "
                    f"{file_name}"
                )

            points = annotation.get(
                "points",
                [],
            )

            # Critical:
            # BOTH positive and negative pairs
            # use no exemplars.
            positive_prompts = (
                audit.make_empty_prompts(
                    image
                )
            )

            audit.RAW_CAPTURE.clear()

            with torch.no_grad():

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
                    f"Raw capture failed: "
                    f"{pair_id}"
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

            period = np.where(
                input_ids == 1012
            )[0]

            if len(period) == 0:
                raise RuntimeError(
                    f"No '.' token: "
                    f"{pair_id}"
                )

            split_idx = int(
                period[0]
            )

            pos_score = (
                logits[
                    :,
                    :split_idx + 1,
                ]
                .max(axis=1)
            )

            rest = (
                logits[
                    :,
                    split_idx + 1:
                ]
            )

            if rest.shape[1]:

                rest_score = (
                    rest.max(axis=1)
                )

            else:

                rest_score = (
                    np.zeros_like(
                        pos_score
                    )
                )

            keep = (
                (pos_score > args.threshold)
                &
                (pos_score > rest_score)
            )

            kept = np.where(
                keep
            )[0]

            boxes_xyxy = (
                audit.cxcywh_to_xyxy(
                    boxes_norm,
                    width,
                    height,
                )
            )

            target_bearing = 0
            uncertain = 0

            for qidx in kept:

                box = (
                    boxes_xyxy[qidx]
                )

                inside = count_inside(
                    box,
                    points,
                )

                if proxy == 1:

                    if inside >= 1:

                        label = 1

                        status = (
                            "TARGET_BEARING"
                        )

                        target_bearing += 1

                    else:

                        label = -1

                        status = (
                            "UNCERTAIN_ZERO_POINT"
                        )

                        uncertain += 1

                else:

                    # proxy negative only;
                    # NOT verified absence.
                    label = 0

                    status = (
                        "CONSTRUCTED_NEGATIVE"
                    )

                query_rows.append({
                    "pair_id":
                        pair_id,

                    "split":
                        args.split,

                    "file_name":
                        file_name,

                    "scene_class":
                        scene_class,

                    "query":
                        query,

                    "pair_type":
                        pair_type,

                    "absence_status":
                        str(
                            row[
                                "absence_status"
                            ]
                        ),

                    "pair_semantic_label_proxy":
                        proxy,

                    "semantic_label":
                        label,

                    "semantic_status":
                        status,

                    "query_index":
                        int(qidx),

                    "pos_official_score":
                        float(
                            pos_score[qidx]
                        ),

                    "rest_score":
                        float(
                            rest_score[qidx]
                        ),

                    "score_margin":
                        float(
                            pos_score[qidx]
                            -
                            rest_score[qidx]
                        ),

                    "box_x0":
                        float(box[0]),

                    "box_y0":
                        float(box[1]),

                    "box_x1":
                        float(box[2]),

                    "box_y1":
                        float(box[3]),

                    "scene_gt_inside_count":
                        int(inside),
                })

            summary_rows.append({
                "pair_id":
                    pair_id,

                "split":
                    args.split,

                "file_name":
                    file_name,

                "scene_class":
                    scene_class,

                "query":
                    query,

                "pair_type":
                    pair_type,

                "pair_semantic_label_proxy":
                    proxy,

                "retained_queries":
                    int(len(kept)),

                "target_bearing_queries":
                    int(target_bearing),

                "uncertain_zero_point_queries":
                    int(uncertain),

                "native_scene_gt_count":
                    int(len(points)),
            })

            completed.add(
                pair_id
            )

            newly_done += 1

            print(
                f"[{len(completed):5d}/"
                f"{len(pairs):5d}] "
                f"{file_name:>10} | "
                f"{query:<28} | "
                f"kept={len(kept):4d} "
                f"TB={target_bearing:4d} "
                f"UNC={uncertain:4d}"
            )

            if (
                newly_done
                %
                args.checkpoint_every
                == 0
            ):

                save_csv(
                    query_rows,
                    query_out,
                )

                save_csv(
                    summary_rows,
                    summary_out,
                )

                print(
                    "  checkpoint saved"
                )

    finally:

        countgd_app.get_boxes_from_prediction = (
            original_get_boxes
        )

    save_csv(
        query_rows,
        query_out,
    )

    save_csv(
        summary_rows,
        summary_out,
    )

    qdf = pd.DataFrame(
        query_rows
    )

    sdf = pd.DataFrame(
        summary_rows
    )

    print()
    print("=" * 100)
    print("FINAL")
    print("=" * 100)

    print(
        "Completed pairs:",
        len(sdf),
    )

    print(
        "Retained query rows:",
        len(qdf),
    )

    if len(qdf):

        print()
        print(
            qdf[
                "semantic_status"
            ]
            .value_counts()
            .to_string()
        )

        print()

        pos = (
            sdf[
                "pair_semantic_label_proxy"
            ]
            == 1
        )

        neg = (
            sdf[
                "pair_semantic_label_proxy"
            ]
            == 0
        )

        print(
            "Positive mean retained:",
            float(
                sdf.loc[
                    pos,
                    "retained_queries",
                ].mean()
            ),
        )

        print(
            "Constructed-negative mean retained:",
            float(
                sdf.loc[
                    neg,
                    "retained_queries",
                ].mean()
            ),
        )

        print(
            "Zero-query positive pairs:",
            int(
                (
                    sdf.loc[
                        pos,
                        "retained_queries",
                    ]
                    == 0
                ).sum()
            ),
        )

        print(
            "Zero-query constructed-negative pairs:",
            int(
                (
                    sdf.loc[
                        neg,
                        "retained_queries",
                    ]
                    == 0
                ).sum()
            ),
        )

    print()
    print("Saved:", query_out)
    print("Saved:", summary_out)

    print()
    print(
        "Constructed negatives are "
        "UNVERIFIED proxy negatives."
    )

    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
