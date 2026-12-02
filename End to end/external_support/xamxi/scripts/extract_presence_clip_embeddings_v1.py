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
    "generated/fsc147_presence_v4"
)

OUT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_embeddings_v1"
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

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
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

    for split in [
        "train",
        "val",
    ]:

        print()
        print("=" * 100)
        print(
            split.upper()
        )
        print("=" * 100)

        df = pd.read_csv(
            DATA /
            f"{split}_pairs.csv"
        )

        df["query"] = (
            df["query"]
            .map(norm)
        )

        # ====================================================
        # UNIQUE IMAGE EMBEDDINGS
        # ====================================================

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

        image_emb = []

        for start in range(
            0,
            len(images),
            IMAGE_BATCH,
        ):

            part = images.iloc[
                start:
                start + IMAGE_BATCH
            ]

            tensors = []

            for path in (
                part[
                    "image_path"
                ]
                .astype(str)
            ):

                im = (
                    Image.open(path)
                    .convert("RGB")
                )

                tensors.append(
                    preprocess(im)
                )

            x = torch.stack(
                tensors
            ).to(device)

            with torch.no_grad():

                z = (
                    model
                    .encode_image(x)
                )

                z = (
                    z
                    /
                    z.norm(
                        dim=-1,
                        keepdim=True,
                    )
                )

            image_emb.append(
                z.cpu().numpy()
            )

        image_emb = (
            np.concatenate(
                image_emb,
                axis=0,
            )
            .astype(
                np.float32
            )
        )

        # ====================================================
        # UNIQUE TEXT EMBEDDINGS
        # ====================================================

        queries = sorted(
            df["query"]
            .unique()
            .tolist()
        )

        prompts = [
            f"a photo of {x}"
            for x in queries
        ]

        text_emb = []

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

                z = (
                    model
                    .encode_text(tokens)
                )

                z = (
                    z
                    /
                    z.norm(
                        dim=-1,
                        keepdim=True,
                    )
                )

            text_emb.append(
                z.cpu().numpy()
            )

        text_emb = (
            np.concatenate(
                text_emb,
                axis=0,
            )
            .astype(
                np.float32
            )
        )

        image_index = {
            x: i
            for i, x
            in enumerate(
                images[
                    "file_name"
                ].astype(str)
            )
        }

        text_index = {
            x: i
            for i, x
            in enumerate(
                queries
            )
        }

        pair_image_idx = np.asarray(
            [
                image_index[
                    str(x)
                ]
                for x in
                df["file_name"]
            ],
            dtype=np.int64,
        )

        pair_text_idx = np.asarray(
            [
                text_index[
                    str(x)
                ]
                for x in
                df["query"]
            ],
            dtype=np.int64,
        )

        np.save(
            OUT /
            f"{split}_image_embeddings.npy",
            image_emb,
        )

        np.save(
            OUT /
            f"{split}_text_embeddings.npy",
            text_emb,
        )

        np.savez_compressed(
            OUT /
            f"{split}_pair_indices.npz",

            image_index=
                pair_image_idx,

            text_index=
                pair_text_idx,
        )

        images.to_csv(
            OUT /
            f"{split}_images.csv",
            index=False,
        )

        pd.DataFrame({
            "query":
                queries
        }).to_csv(
            OUT /
            f"{split}_queries.csv",
            index=False,
        )

        df.to_csv(
            OUT /
            f"{split}_pairs.csv",
            index=False,
        )

        print(
            "pairs:",
            len(df),
        )

        print(
            "images:",
            image_emb.shape,
        )

        print(
            "texts:",
            text_emb.shape,
        )

    summary = {
        "model":
            MODEL_NAME,

        "pretrained":
            PRETRAINED,

        "prompt":
            "a photo of {query}",

        "test_used":
            False,
    }

    (
        OUT /
        "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
