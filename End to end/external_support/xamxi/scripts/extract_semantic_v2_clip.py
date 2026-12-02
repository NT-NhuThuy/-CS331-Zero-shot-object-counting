#!/usr/bin/env python3

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip
from PIL import Image


ROOT = Path(".")

IN_DIR = (
    ROOT /
    "generated/query_semantic_v2/countgd_text_only"
)

OUT_DIR = (
    ROOT /
    "generated/query_semantic_v2/clip"
)

IMAGE_ROOT = (
    ROOT /
    "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)


class ImageCache:

    def __init__(self, max_items=16):
        self.max_items = max_items
        self.cache = OrderedDict()

    def get(self, file_name):

        if file_name in self.cache:

            image = self.cache.pop(
                file_name
            )

            self.cache[
                file_name
            ] = image

            return image

        path = (
            IMAGE_ROOT /
            file_name
        )

        image = (
            Image.open(path)
            .convert("RGB")
        )

        self.cache[
            file_name
        ] = image

        while (
            len(self.cache)
            >
            self.max_items
        ):
            self.cache.popitem(
                last=False
            )

        return image


def crop_from_row(
    image,
    row,
):

    W, H = image.size

    x0 = int(
        np.floor(
            float(row["box_x0"])
        )
    )

    y0 = int(
        np.floor(
            float(row["box_y0"])
        )
    )

    x1 = int(
        np.ceil(
            float(row["box_x1"])
        )
    )

    y1 = int(
        np.ceil(
            float(row["box_y1"])
        )
    )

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

    return image.crop(
        (
            x0,
            y0,
            x1,
            y1,
        )
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        required=True,
        choices=[
            "train",
            "val",
        ],
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--fresh",
        action="store_true",
    )

    args = parser.parse_args()

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_in = (
        IN_DIR /
        f"{args.split}_queries.csv"
    )

    npy_out = (
        OUT_DIR /
        f"{args.split}_clip_target_similarity.npy"
    )

    csv_out = (
        OUT_DIR /
        f"{args.split}_queries_clip.csv"
    )

    df = pd.read_csv(
        csv_in
    )

    n = len(df)

    print("=" * 100)
    print(
        "SEMANTIC V2 — CLIP CROP/TEXT EXTRACTION"
    )
    print("=" * 100)

    print(
        "Split:",
        args.split,
    )

    print(
        "Rows:",
        n,
    )

    print(
        "Unique images:",
        df[
            "file_name"
        ].nunique(),
    )

    print(
        "Unique queries:",
        df[
            "query"
        ].nunique(),
    )

    print(
        "Batch size:",
        args.batch_size,
    )

    print(
        "TEST: NOT ACCESSED"
    )

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    # ---------------------------------------------------------
    # CLIP
    # ---------------------------------------------------------

    model_name = (
        "ViT-B-32"
    )

    model, _, preprocess = (
        open_clip
        .create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = (
        open_clip.get_tokenizer(
            model_name
        )
    )

    model.eval()

    queries = sorted(
        df[
            "query"
        ]
        .astype(str)
        .unique()
        .tolist()
    )

    query_to_idx = {
        q: i
        for i, q
        in enumerate(queries)
    }

    prompts = [
        f"a photo of {q}"
        for q in queries
    ]

    with torch.no_grad():

        tokens = (
            tokenizer(prompts)
            .to(device)
        )

        text_feat = (
            model.encode_text(
                tokens
            )
        )

        text_feat = (
            text_feat
            /
            text_feat.norm(
                dim=-1,
                keepdim=True,
            )
        )

    # ---------------------------------------------------------
    # RESUMABLE NPY
    # ---------------------------------------------------------

    if (
        args.fresh
        or
        not npy_out.exists()
    ):

        scores = (
            np.lib.format
            .open_memmap(
                npy_out,
                mode="w+",
                dtype=np.float32,
                shape=(n,),
            )
        )

        scores[:] = np.nan
        scores.flush()

        start = 0

    else:

        scores = (
            np.lib.format
            .open_memmap(
                npy_out,
                mode="r+",
            )
        )

        if scores.shape != (n,):

            raise RuntimeError(
                f"NPY shape mismatch: "
                f"{scores.shape} vs {(n,)}"
            )

        missing = np.where(
            np.isnan(scores)
        )[0]

        if len(missing) == 0:

            start = n

        else:

            start = int(
                missing[0]
            )

        print(
            "Resume row:",
            start,
        )

    cache = ImageCache(
        max_items=16
    )

    # ---------------------------------------------------------
    # EXTRACTION
    # ---------------------------------------------------------

    for batch_start in range(
        start,
        n,
        args.batch_size,
    ):

        batch_end = min(
            batch_start
            +
            args.batch_size,
            n,
        )

        crops = []
        query_ids = []

        for i in range(
            batch_start,
            batch_end,
        ):

            row = df.iloc[i]

            file_name = str(
                row[
                    "file_name"
                ]
            )

            query = str(
                row[
                    "query"
                ]
            )

            image = cache.get(
                file_name
            )

            crop = crop_from_row(
                image,
                row,
            )

            crops.append(
                preprocess(
                    crop
                )
            )

            query_ids.append(
                query_to_idx[
                    query
                ]
            )

        batch = (
            torch.stack(
                crops
            )
            .to(
                device,
                non_blocking=True,
            )
        )

        qids = torch.tensor(
            query_ids,
            dtype=torch.long,
            device=device,
        )

        with torch.no_grad():

            image_feat = (
                model.encode_image(
                    batch
                )
            )

            image_feat = (
                image_feat
                /
                image_feat.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

            selected_text = (
                text_feat[
                    qids
                ]
            )

            sim = (
                image_feat
                *
                selected_text
            ).sum(
                dim=1
            )

        values = (
            sim
            .detach()
            .cpu()
            .numpy()
            .astype(
                np.float32
            )
        )

        scores[
            batch_start:
            batch_end
        ] = values

        scores.flush()

        if (
            batch_end % 5000
            <
            args.batch_size
            or
            batch_end == n
        ):

            done = (
                batch_end
                /
                n
                *
                100.0
            )

            print(
                f"[{batch_end:7d}/"
                f"{n:7d}] "
                f"{done:6.2f}% "
                f"batch_mean="
                f"{values.mean():.4f}"
            )

    final_scores = np.asarray(
        scores,
        dtype=np.float32,
    ).copy()

    if np.isnan(
        final_scores
    ).any():

        raise RuntimeError(
            "Extraction incomplete: "
            "NaN scores remain."
        )

    # ---------------------------------------------------------
    # SAVE AUGMENTED CSV
    # ---------------------------------------------------------

    df[
        "clip_target_similarity"
    ] = final_scores

    df.to_csv(
        csv_out,
        index=False,
    )

    pos = (
        df[
            "semantic_status"
        ]
        ==
        "TARGET_BEARING"
    )

    neg = (
        df[
            "semantic_status"
        ]
        ==
        "CONSTRUCTED_NEGATIVE"
    )

    uncertain = (
        df[
            "semantic_status"
        ]
        ==
        "UNCERTAIN_ZERO_POINT"
    )

    print()
    print("=" * 100)
    print("FINAL")
    print("=" * 100)

    print(
        "Rows:",
        len(df),
    )

    print(
        "Target-bearing:",
        int(pos.sum()),
    )

    print(
        "Constructed-negative:",
        int(neg.sum()),
    )

    print(
        "Ignored uncertain:",
        int(
            uncertain.sum()
        ),
    )

    print()

    print(
        "Positive CLIP mean:",
        float(
            df.loc[
                pos,
                "clip_target_similarity",
            ].mean()
        ),
    )

    print(
        "Negative CLIP mean:",
        float(
            df.loc[
                neg,
                "clip_target_similarity",
            ].mean()
        ),
    )

    print(
        "Positive CLIP median:",
        float(
            df.loc[
                pos,
                "clip_target_similarity",
            ].median()
        ),
    )

    print(
        "Negative CLIP median:",
        float(
            df.loc[
                neg,
                "clip_target_similarity",
            ].median()
        ),
    )

    print()
    print(
        "Saved:",
        npy_out,
    )

    print(
        "Saved:",
        csv_out,
    )

    print()
    print(
        "Constructed negatives remain "
        "UNVERIFIED proxy negatives."
    )

    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
