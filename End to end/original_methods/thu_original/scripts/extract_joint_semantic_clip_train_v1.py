#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
import open_clip


ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = ROOT / "scripts"

TRAIN_PAIRS = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "lvis_train_semantic_pairs_v1.csv"
)

IMAGE_ROOT = (
    ROOT
    / "data/lvis_v1/images/semantic_v1/train"
)

OUT_ROOT = (
    ROOT
    / "generated/joint_semantic_counting_v1"
)

SUMMARY_ROOT = (
    ROOT
    / "outputs/joint_semantic_counting_v1"
    / "clip_train_v1"
)

EXPECTED_TRAIN_SHA = (
    "ca0044258c74ad2706c7e066528010b9"
    "35c375f542b51426291f7e6693c35808"
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        while True:
            x = f.read(1024 * 1024)

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--limit-images",
        type=int,
        default=0,
        help="0 = all 10k TRAIN images",
    )

    args = ap.parse_args()

    # ========================================================
    # IMPORT EXACT FROZEN S0-B CLIP IMPLEMENTATION
    # ========================================================

    sys.path.insert(
        0,
        str(SCRIPTS),
    )

    import evaluate_joint_semantic_s0_clip_dev_v1 as s0clip

    assert (
        s0clip.MODEL_NAME
        ==
        "ViT-B-32-quickgelu"
    )

    assert (
        s0clip.PRETRAINED
        ==
        "openai"
    )

    # ========================================================
    # FROZEN TRAIN CHECK
    # ========================================================

    actual_sha = sha256_file(
        TRAIN_PAIRS
    )

    if actual_sha != EXPECTED_TRAIN_SHA:

        raise RuntimeError(
            "TRAIN pair SHA mismatch.\n"
            f"Expected: {EXPECTED_TRAIN_SHA}\n"
            f"Actual:   {actual_sha}"
        )

    work = (
        pd.read_csv(
            TRAIN_PAIRS
        )
        .reset_index()
        .rename(
            columns={
                "index":
                    "pair_index"
            }
        )
    )

    if len(work) != 20000:
        raise RuntimeError(
            f"Expected 20000 TRAIN pairs, got {len(work)}"
        )

    if work["image_id"].nunique() != 10000:
        raise RuntimeError(
            "Expected 10000 TRAIN images."
        )

    per_image = (
        work
        .groupby("image_id")
        .size()
    )

    if not (
        (per_image == 2).all()
    ):
        raise RuntimeError(
            "Expected exactly 2 semantic pairs/image."
        )

    # Optional smoke subset:
    # select complete images, never half a pair-group.
    suffix = ""

    if args.limit_images > 0:

        image_ids = (
            work["image_id"]
            .drop_duplicates()
            .iloc[
                :args.limit_images
            ]
            .tolist()
        )

        work = work[
            work["image_id"].isin(
                image_ids
            )
        ].copy()

        suffix = (
            f"_smoke{args.limit_images}"
        )

    work[
        "query_normalized"
    ] = (
        work["query"]
        .map(
            s0clip.normalize_text
        )
    )

    work[
        "image_path"
    ] = (
        work["file_name"]
        .map(
            lambda x:
                str(
                    IMAGE_ROOT
                    /
                    str(x)
                )
        )
    )

    missing = [
        p
        for p in (
            work["image_path"]
            .drop_duplicates()
        )
        if not Path(p).exists()
    ]

    if missing:

        raise RuntimeError(
            f"Missing {len(missing)} images. "
            f"Example: {missing[0]}"
        )

    image_table = (
        work[
            [
                "file_name",
                "image_path",
            ]
        ]
        .drop_duplicates(
            "file_name"
        )
        .reset_index(
            drop=True
        )
    )

    queries = (
        work[
            "query_normalized"
        ]
        .drop_duplicates()
        .tolist()
    )

    print("=" * 100)
    print("JOINT SEMANTIC CLIP TRAIN V1")
    print("=" * 100)

    print(
        "Rows:",
        len(work),
    )

    print(
        "Unique images:",
        len(image_table),
    )

    print(
        "Unique normalized queries:",
        len(queries),
    )

    print(
        "Model:",
        s0clip.MODEL_NAME,
    )

    print(
        "Pretrained:",
        s0clip.PRETRAINED,
    )

    print(
        'Prompt: "a photo of {query}"'
    )

    print(
        "TRAIN pair SHA:",
        actual_sha,
    )

    print(
        "Semantic TEST accessed: NO"
    )

    # ========================================================
    # LOAD EXACT S0-B MODEL/PREPROCESS
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    model, _, preprocess = (
        open_clip
        .create_model_and_transforms(
            s0clip.MODEL_NAME,
            pretrained=s0clip.PRETRAINED,
        )
    )

    model = (
        model
        .to(device)
        .eval()
    )

    tokenizer = (
        open_clip
        .get_tokenizer(
            s0clip.MODEL_NAME
        )
    )

    # ========================================================
    # IMAGE EMBEDDINGS — ONE PER UNIQUE IMAGE
    # ========================================================

    print()
    print(
        "Encoding unique TRAIN images..."
    )

    image_features = (
        s0clip.encode_images(
            model,
            preprocess,
            image_table[
                "image_path"
            ].tolist(),
            device,
        )
    )

    if len(image_features) != len(image_table):

        raise RuntimeError(
            "Image feature count mismatch."
        )

    image_map = {
        str(
            image_table.iloc[i][
                "file_name"
            ]
        ):
            image_features[i]

        for i in range(
            len(image_table)
        )
    }

    # ========================================================
    # TEXT EMBEDDINGS — ONE PER UNIQUE NORMALIZED QUERY
    # ========================================================

    print()
    print(
        "Encoding unique TRAIN queries..."
    )

    text_features = (
        s0clip.encode_texts(
            model,
            tokenizer,
            queries,
            device,
        )
    )

    if len(text_features) != len(queries):

        raise RuntimeError(
            "Text feature count mismatch."
        )

    text_map = {
        q:
            text_features[i]

        for i, q in enumerate(
            queries
        )
    }

    # ========================================================
    # PAIR COSINE
    # ========================================================

    scores = []

    for _, row in work.iterrows():

        im = image_map[
            str(
                row[
                    "file_name"
                ]
            )
        ]

        tx = text_map[
            str(
                row[
                    "query_normalized"
                ]
            )
        ]

        scores.append(
            float(
                np.dot(
                    im,
                    tx,
                )
            )
        )

    work[
        "clip_cosine"
    ] = np.asarray(
        scores,
        dtype=np.float32,
    )

    if not np.isfinite(
        work[
            "clip_cosine"
        ].to_numpy()
    ).all():

        raise RuntimeError(
            "Non-finite CLIP score."
        )

    # ========================================================
    # OUTPUT
    # ========================================================

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    SUMMARY_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pred_path = (
        OUT_ROOT
        /
        f"clip_train_scores_v1{suffix}.csv"
    )

    summary_path = (
        SUMMARY_ROOT
        /
        f"clip_train_summary_v1{suffix}.json"
    )

    work.to_csv(
        pred_path,
        index=False,
    )

    y = (
        work[
            "label_present"
        ]
        .astype(int)
        .to_numpy()
    )

    score = (
        work[
            "clip_cosine"
        ]
        .astype(float)
        .to_numpy()
    )

    summary = {
        "rows":
            int(
                len(work)
            ),

        "unique_images":
            int(
                work[
                    "image_id"
                ].nunique()
            ),

        "unique_queries":
            int(
                work[
                    "query_normalized"
                ].nunique()
            ),

        "present_pairs":
            int(
                (y == 1).sum()
            ),

        "absent_pairs":
            int(
                (y == 0).sum()
            ),

        "model_name":
            s0clip.MODEL_NAME,

        "pretrained":
            s0clip.PRETRAINED,

        "prompt":
            "a photo of {query}",

        "score":
            (
                "cosine between L2-normalized "
                "image/text embeddings"
            ),

        "train_pairs_sha256":
            actual_sha,

        "s0b_source_script_sha256":
            sha256_file(
                SCRIPTS
                /
                "evaluate_joint_semantic_s0_clip_dev_v1.py"
            ),

        "present_score_mean":
            float(
                score[
                    y == 1
                ].mean()
            ),

        "absent_score_mean":
            float(
                score[
                    y == 0
                ].mean()
            ),

        "semantic_test_accessed":
            False,

        "limit_images":
            int(
                args.limit_images
            ),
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
    print("=" * 100)
    print("EXTRACTION COMPLETE")
    print("=" * 100)

    print(
        "Scores:",
        pred_path,
    )

    print(
        "Summary:",
        summary_path,
    )

    print(
        "Score min/max:",
        float(score.min()),
        float(score.max()),
    )

    print(
        "Present mean:",
        summary[
            "present_score_mean"
        ],
    )

    print(
        "Absent mean:",
        summary[
            "absent_score_mean"
        ],
    )

    print(
        "SEMANTIC TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
