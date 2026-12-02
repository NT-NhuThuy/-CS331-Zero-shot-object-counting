#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import open_clip

from PIL import Image


ROOT = Path(".").resolve()

DATA = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "test_pairs_1301.csv"
)

OUT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "official_test_v2"
)

MODEL_NAME = (
    "ViT-B-32-quickgelu"
)

PRETRAINED = "openai"

IMAGE_BATCH = 64
TEXT_BATCH = 128


def norm(x):

    return " ".join(
        str(x)
        .strip()
        .lower()
        .split()
    )


def main():

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        DATA
    )

    if len(df) != 1301:
        raise RuntimeError(
            f"Expected 1301 pairs, got {len(df)}"
        )

    if (
        df["presence_label"] == 1
    ).sum() != 1190:

        raise RuntimeError(
            "Expected 1190 positive pairs"
        )

    if (
        df["presence_label"] == 0
    ).sum() != 111:

        raise RuntimeError(
            "Expected 111 absent pairs"
        )

    df["query"] = (
        df["query"]
        .map(norm)
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device
    )

    print(
        "Model:",
        MODEL_NAME,
        PRETRAINED,
    )

    model, _, preprocess = (
        open_clip
        .create_model_and_transforms(
            MODEL_NAME,
            pretrained=PRETRAINED,
            device=device,
        )
    )

    tokenizer = (
        open_clip.get_tokenizer(
            MODEL_NAME
        )
    )

    model.eval()

    # ========================================================
    # UNIQUE IMAGES
    # ========================================================

    images = (
        df[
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

    print(
        "Unique images:",
        len(images)
    )

    image_features = []

    for start in range(
        0,
        len(images),
        IMAGE_BATCH,
    ):

        part = images.iloc[
            start:
            start + IMAGE_BATCH
        ]

        batch = []

        for path in (
            part["image_path"]
            .astype(str)
        ):

            image = (
                Image.open(path)
                .convert("RGB")
            )

            batch.append(
                preprocess(image)
            )

        x = torch.stack(
            batch
        ).to(device)

        with torch.no_grad():

            z = model.encode_image(
                x
            )

            z = (
                z /
                z.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

        image_features.append(
            z.cpu().numpy()
        )

        print(
            " images:",
            min(
                start + len(part),
                len(images),
            ),
            "/",
            len(images),
        )

    image_features = np.concatenate(
        image_features,
        axis=0,
    )

    image_map = {
        str(name):
            image_features[i]

        for i, name in enumerate(
            images["file_name"]
        )
    }

    # ========================================================
    # UNIQUE TEXT
    # ========================================================

    queries = sorted(
        df["query"]
        .unique()
        .tolist()
    )

    print(
        "Unique queries:",
        len(queries)
    )

    prompts = [
        f"a photo of {q}"
        for q in queries
    ]

    text_features = []

    for start in range(
        0,
        len(prompts),
        TEXT_BATCH,
    ):

        part = prompts[
            start:
            start + TEXT_BATCH
        ]

        tokens = (
            tokenizer(part)
            .to(device)
        )

        with torch.no_grad():

            z = model.encode_text(
                tokens
            )

            z = (
                z /
                z.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

        text_features.append(
            z.cpu().numpy()
        )

    text_features = np.concatenate(
        text_features,
        axis=0,
    )

    text_map = {
        q:
            text_features[i]

        for i, q in enumerate(
            queries
        )
    }

    # ========================================================
    # PAIR SCORES
    # ========================================================

    scores = []

    for _, row in df.iterrows():

        image_feat = image_map[
            str(
                row["file_name"]
            )
        ]

        text_feat = text_map[
            str(
                row["query"]
            )
        ]

        scores.append(
            float(
                np.dot(
                    image_feat,
                    text_feat,
                )
            )
        )

    out = df[
        [
            "pair_id",
            "file_name",
            "source_class",
            "query",
            "pair_type",
            "presence_label",
        ]
    ].copy()

    out[
        "clip_cosine"
    ] = scores

    path = (
        OUT /
        "test_clip_scores.csv"
    )

    out.to_csv(
        path,
        index=False,
    )

    print()
    print(
        "Rows:",
        len(out)
    )

    print(
        "Saved:",
        path
    )

    print()
    print(
        "TEST CLIP EXTRACTION: PASS"
    )


if __name__ == "__main__":
    main()
