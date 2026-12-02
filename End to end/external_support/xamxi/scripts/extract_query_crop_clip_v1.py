#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image


CSV_IN = (
    "generated/query_semantic_v1/"
    "pecv_text_only_query_boxes.csv"
)

IMAGE_ROOT = (
    "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)

OUT_DIR = Path(
    "generated/query_semantic_v1"
)

OUT_CSV = (
    OUT_DIR /
    "pecv_text_only_query_clip.csv"
)

OUT_NPY = (
    OUT_DIR /
    "clip_target_similarity.npy"
)

BATCH_SIZE = 128


def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not os.path.exists(CSV_IN):
        raise FileNotFoundError(
            f"Missing input: {CSV_IN}"
        )

    df = pd.read_csv(CSV_IN)

    print("=" * 90)
    print("QUERY SEMANTIC V1 — CROP/TEXT CLIP")
    print("=" * 90)
    print("Rows:", len(df))
    print(
        "Clean supervised:",
        int(
            (
                df["semantic_label"] >= 0
            ).sum()
        ),
    )
    print("TEST: NOT ACCESSED")
    print()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # ---------------------------------------------------------
    # CLIP
    # ---------------------------------------------------------

    model, _, preprocess = (
        open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = (
        open_clip.get_tokenizer(
            "ViT-B-32"
        )
    )

    model.eval()

    # ---------------------------------------------------------
    # Encode each target text once
    # ---------------------------------------------------------

    unique_queries = sorted(
        df["query"]
        .astype(str)
        .unique()
        .tolist()
    )

    query_to_idx = {
        q: i
        for i, q
        in enumerate(unique_queries)
    }

    prompts = [
        f"a photo of {q}"
        for q in unique_queries
    ]

    print(
        "Unique target texts:",
        len(unique_queries),
    )

    with torch.no_grad():

        tokens = (
            tokenizer(prompts)
            .to(device)
        )

        text_features = (
            model.encode_text(tokens)
        )

        text_features = (
            text_features
            /
            text_features.norm(
                dim=-1,
                keepdim=True,
            )
        )

    # ---------------------------------------------------------
    # Image cache
    # ---------------------------------------------------------

    image_cache = {}

    def get_image(file_name):

        if file_name not in image_cache:

            path = os.path.join(
                IMAGE_ROOT,
                file_name,
            )

            image_cache[file_name] = (
                Image.open(path)
                .convert("RGB")
            )

        return image_cache[file_name]

    # ---------------------------------------------------------
    # Crop-text similarity
    # ---------------------------------------------------------

    similarities = np.zeros(
        len(df),
        dtype=np.float32,
    )

    for start in range(
        0,
        len(df),
        BATCH_SIZE,
    ):

        end = min(
            start + BATCH_SIZE,
            len(df),
        )

        crops = []
        query_ids = []

        for row_idx in range(
            start,
            end,
        ):

            row = df.iloc[row_idx]

            file_name = str(
                row["file_name"]
            )

            query = str(
                row["query"]
            )

            image = get_image(
                file_name
            )

            W, H = image.size

            x0 = int(
                np.floor(
                    float(
                        row["box_x0"]
                    )
                )
            )

            y0 = int(
                np.floor(
                    float(
                        row["box_y0"]
                    )
                )
            )

            x1 = int(
                np.ceil(
                    float(
                        row["box_x1"]
                    )
                )
            )

            y1 = int(
                np.ceil(
                    float(
                        row["box_y1"]
                    )
                )
            )

            # Legal crop bounds
            x0 = max(
                0,
                min(x0, W - 1),
            )

            y0 = max(
                0,
                min(y0, H - 1),
            )

            x1 = max(
                x0 + 1,
                min(x1, W),
            )

            y1 = max(
                y0 + 1,
                min(y1, H),
            )

            crop = image.crop(
                (
                    x0,
                    y0,
                    x1,
                    y1,
                )
            )

            crops.append(
                preprocess(crop)
            )

            query_ids.append(
                query_to_idx[query]
            )

        batch = (
            torch.stack(crops)
            .to(device)
        )

        qids = torch.tensor(
            query_ids,
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():

            image_features = (
                model.encode_image(
                    batch
                )
            )

            image_features = (
                image_features
                /
                image_features.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

            selected_text = (
                text_features[qids]
            )

            sim = (
                image_features
                *
                selected_text
            ).sum(dim=1)

        similarities[
            start:end
        ] = (
            sim
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        print(
            f"[{end:5d}/{len(df):5d}] "
            f"batch_mean="
            f"{similarities[start:end].mean():.4f}"
        )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    df[
        "clip_target_similarity"
    ] = similarities

    np.save(
        OUT_NPY,
        similarities,
    )

    df.to_csv(
        OUT_CSV,
        index=False,
    )

    pos = (
        df["semantic_label"] == 1
    )

    neg = (
        df["semantic_label"] == 0
    )

    uncertain = (
        df["semantic_label"] < 0
    )

    print()
    print("=" * 90)
    print("FINAL")
    print("=" * 90)

    print(
        "Positive queries:",
        int(pos.sum()),
    )

    print(
        "Negative queries:",
        int(neg.sum()),
    )

    print(
        "Ignored uncertain:",
        int(uncertain.sum()),
    )

    print()

    print(
        "Positive mean CLIP:",
        float(
            df.loc[
                pos,
                "clip_target_similarity"
            ].mean()
        ),
    )

    print(
        "Negative mean CLIP:",
        float(
            df.loc[
                neg,
                "clip_target_similarity"
            ].mean()
        ),
    )

    print(
        "Positive median CLIP:",
        float(
            df.loc[
                pos,
                "clip_target_similarity"
            ].median()
        ),
    )

    print(
        "Negative median CLIP:",
        float(
            df.loc[
                neg,
                "clip_target_similarity"
            ].median()
        ),
    )

    print()
    print("Saved:", OUT_CSV)
    print("Saved:", OUT_NPY)

    print()
    print("TEST split was NOT accessed.")


if __name__ == "__main__":
    main()
