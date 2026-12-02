#!/usr/bin/env python3

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip

from PIL import Image
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = Path(".").resolve()

DATA_ROOT = (
    ROOT /
    "generated/fsc147_presence_v4"
)

OUT_ROOT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_baseline_v1"
)

MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED = "openai"

IMAGE_BATCH = 64
TEXT_BATCH = 128


def normalize_text(x):
    return " ".join(
        str(x)
        .strip()
        .lower()
        .split()
    )


def safe_auc(y, score):
    y = np.asarray(y)
    score = np.asarray(score)

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(
        roc_auc_score(
            y,
            score,
        )
    )


def safe_ap(y, score):
    y = np.asarray(y)
    score = np.asarray(score)

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(
        average_precision_score(
            y,
            score,
        )
    )


def encode_images(
    model,
    preprocess,
    paths,
    device,
):

    feats = []

    model.eval()

    for start in range(
        0,
        len(paths),
        IMAGE_BATCH,
    ):

        batch_paths = paths[
            start:
            start + IMAGE_BATCH
        ]

        images = []

        for p in batch_paths:

            image = (
                Image.open(p)
                .convert("RGB")
            )

            images.append(
                preprocess(image)
            )

        x = torch.stack(
            images,
            dim=0,
        ).to(device)

        with torch.no_grad():

            z = model.encode_image(x)

            z = (
                z
                /
                z.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

        feats.append(
            z.cpu().numpy()
        )

        if (
            start == 0
            or
            (
                start
                +
                len(batch_paths)
            )
            %
            512
            <
            IMAGE_BATCH
        ):
            print(
                "  images:",
                min(
                    start
                    +
                    len(batch_paths),
                    len(paths),
                ),
                "/",
                len(paths),
            )

    return np.concatenate(
        feats,
        axis=0,
    )


def encode_texts(
    model,
    tokenizer,
    queries,
    device,
):

    feats = []

    prompts = [
        f"a photo of {q}"
        for q in queries
    ]

    for start in range(
        0,
        len(prompts),
        TEXT_BATCH,
    ):

        batch = prompts[
            start:
            start + TEXT_BATCH
        ]

        tokens = tokenizer(
            batch
        ).to(device)

        with torch.no_grad():

            z = model.encode_text(
                tokens
            )

            z = (
                z
                /
                z.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

        feats.append(
            z.cpu().numpy()
        )

    return np.concatenate(
        feats,
        axis=0,
    )


def add_scores(
    df,
    model,
    preprocess,
    tokenizer,
    device,
):

    df = df.copy()

    df["query"] = (
        df["query"]
        .map(normalize_text)
    )

    # --------------------------------------------------------
    # Encode each image ONCE
    # --------------------------------------------------------

    image_table = (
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
        len(image_table),
    )

    image_features = encode_images(
        model,
        preprocess,
        image_table[
            "image_path"
        ].astype(str).tolist(),
        device,
    )

    image_map = {
        file_name:
            image_features[i]

        for i, file_name
        in enumerate(
            image_table[
                "file_name"
            ].astype(str)
        )
    }

    # --------------------------------------------------------
    # Encode each query ONCE
    # --------------------------------------------------------

    queries = sorted(
        df[
            "query"
        ]
        .unique()
        .tolist()
    )

    print(
        "Unique queries:",
        len(queries),
    )

    text_features = encode_texts(
        model,
        tokenizer,
        queries,
        device,
    )

    text_map = {
        q:
            text_features[i]

        for i, q
        in enumerate(queries)
    }

    # --------------------------------------------------------
    # Pairwise cosine
    # --------------------------------------------------------

    scores = []

    for _, row in df.iterrows():

        im = image_map[
            str(
                row["file_name"]
            )
        ]

        tx = text_map[
            str(
                row["query"]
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

    df[
        "clip_cosine"
    ] = scores

    return df


def report_split(
    df,
    split,
):

    y = (
        df[
            "presence_label"
        ]
        .astype(int)
        .to_numpy()
    )

    s = (
        df[
            "clip_cosine"
        ]
        .astype(float)
        .to_numpy()
    )

    positive = (
        df[
            df[
                "pair_type"
            ]
            ==
            "POSITIVE"
        ]
    )

    hard = (
        df[
            df[
                "pair_type"
            ]
            ==
            "PROXY_HARD_ABSENT"
        ]
    )

    easy = (
        df[
            df[
                "pair_type"
            ]
            ==
            "PROXY_EASY_ABSENT"
        ]
    )

    # Positive vs hard only.
    ph = pd.concat(
        [
            positive,
            hard,
        ],
        ignore_index=True,
    )

    # Positive vs easy only.
    pe = pd.concat(
        [
            positive,
            easy,
        ],
        ignore_index=True,
    )

    metrics = {
        "split":
            split,

        "all_auc":
            safe_auc(
                y,
                s,
            ),

        "all_ap":
            safe_ap(
                y,
                s,
            ),

        "positive_vs_hard_auc":
            safe_auc(
                ph[
                    "presence_label"
                ],
                ph[
                    "clip_cosine"
                ],
            ),

        "positive_vs_hard_ap":
            safe_ap(
                ph[
                    "presence_label"
                ],
                ph[
                    "clip_cosine"
                ],
            ),

        "positive_vs_easy_auc":
            safe_auc(
                pe[
                    "presence_label"
                ],
                pe[
                    "clip_cosine"
                ],
            ),

        "positive_vs_easy_ap":
            safe_ap(
                pe[
                    "presence_label"
                ],
                pe[
                    "clip_cosine"
                ],
            ),

        "positive_mean":
            float(
                positive[
                    "clip_cosine"
                ].mean()
            ),

        "hard_negative_mean":
            float(
                hard[
                    "clip_cosine"
                ].mean()
            ),

        "easy_negative_mean":
            float(
                easy[
                    "clip_cosine"
                ].mean()
            ),

        "positive_median":
            float(
                positive[
                    "clip_cosine"
                ].median()
            ),

        "hard_negative_median":
            float(
                hard[
                    "clip_cosine"
                ].median()
            ),

        "easy_negative_median":
            float(
                easy[
                    "clip_cosine"
                ].median()
            ),
    }

    print()
    print("=" * 100)
    print(
        f"{split.upper()} CLIP PRESENCE"
    )
    print("=" * 100)

    for k, v in (
        metrics.items()
    ):

        if isinstance(
            v,
            float,
        ):
            print(
                f"{k:30s}: "
                f"{v:.6f}"
            )
        else:
            print(
                f"{k:30s}: "
                f"{v}"
            )

    return metrics


def choose_train_threshold(
    train,
    target_recall=0.99,
):

    pos = (
        train.loc[
            train[
                "presence_label"
            ]
            ==
            1,
            "clip_cosine",
        ]
        .to_numpy(
            dtype=float
        )
    )

    # threshold such that ~99% TRAIN positives survive.
    q = (
        1.0
        -
        target_recall
    )

    threshold = float(
        np.quantile(
            pos,
            q,
        )
    )

    return threshold


def threshold_report(
    df,
    threshold,
    split,
):

    pos = (
        df[
            df[
                "presence_label"
            ]
            ==
            1
        ]
    )

    hard = (
        df[
            df[
                "pair_type"
            ]
            ==
            "PROXY_HARD_ABSENT"
        ]
    )

    easy = (
        df[
            df[
                "pair_type"
            ]
            ==
            "PROXY_EASY_ABSENT"
        ]
    )

    def recall(x):

        return float(
            (
                x[
                    "clip_cosine"
                ]
                >=
                threshold
            ).mean()
        )

    def rejection(x):

        return float(
            (
                x[
                    "clip_cosine"
                ]
                <
                threshold
            ).mean()
        )

    out = {
        "split":
            split,

        "threshold":
            threshold,

        "positive_recall":
            recall(pos),

        "hard_negative_rejection":
            rejection(hard),

        "easy_negative_rejection":
            rejection(easy),
    }

    print()
    print(
        f"{split.upper()} @ "
        f"TRAIN-DERIVED THRESHOLD "
        f"{threshold:.6f}"
    )

    print(
        "positive recall         :",
        f"{100*out['positive_recall']:.3f}%",
    )

    print(
        "hard-negative rejection:",
        f"{100*out['hard_negative_rejection']:.3f}%",
    )

    print(
        "easy-negative rejection:",
        f"{100*out['easy_negative_rejection']:.3f}%",
    )

    return out


def main():

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if
        torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device,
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
        open_clip
        .get_tokenizer(
            MODEL_NAME
        )
    )

    scored = {}

    for split in [
        "train",
        "val",
    ]:

        path = (
            DATA_ROOT /
            f"{split}_pairs.csv"
        )

        df = pd.read_csv(
            path
        )

        print()
        print("=" * 100)
        print(
            f"ENCODING {split.upper()}"
        )
        print("=" * 100)

        df = add_scores(
            df,
            model,
            preprocess,
            tokenizer,
            device,
        )

        out_path = (
            OUT_ROOT /
            f"{split}_clip_scores.csv"
        )

        df.to_csv(
            out_path,
            index=False,
        )

        scored[
            split
        ] = df

        print(
            "Saved:",
            out_path,
        )

    train_metrics = report_split(
        scored["train"],
        "train",
    )

    val_metrics = report_split(
        scored["val"],
        "val",
    )

    threshold = (
        choose_train_threshold(
            scored["train"],
            target_recall=0.99,
        )
    )

    train_threshold = (
        threshold_report(
            scored["train"],
            threshold,
            "train",
        )
    )

    val_threshold = (
        threshold_report(
            scored["val"],
            threshold,
            "val",
        )
    )

    summary = {
        "model":
            MODEL_NAME,

        "pretrained":
            PRETRAINED,

        "prompt":
            "a photo of {query}",

        "train":
            train_metrics,

        "val":
            val_metrics,

        "threshold_protocol":
            (
                "1st-percentile of TRAIN "
                "positive scores "
                "(~99% TRAIN recall)"
            ),

        "threshold":
            threshold,

        "train_threshold_metrics":
            train_threshold,

        "val_threshold_metrics":
            val_threshold,

        "test_used":
            False,

        "important_note":
            (
                "TRAIN/VAL negative labels "
                "are proxy absence labels."
            ),
    }

    summary_path = (
        OUT_ROOT /
        "summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("=" * 100)
    print("DONE")
    print("=" * 100)

    print(
        "Summary:",
        summary_path,
    )


if __name__ == "__main__":
    main()
