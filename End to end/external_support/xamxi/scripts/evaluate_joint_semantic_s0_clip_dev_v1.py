#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch
import open_clip

from PIL import Image

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    f1_score,
)


ROOT = Path(__file__).resolve().parents[1]

META = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "lvis_semantic_dev_pairs_v1.csv"
)

IMAGE_ROOT = (
    ROOT
    / "data/lvis_v1/images/semantic_v1/val"
)

MANIFEST = (
    ROOT
    / "generated/joint_semantic_counting_v1"
    / "lvis_semantic_dev_test_v1_manifest.json"
)

EXPECTED_MANIFEST_SHA = (
    "ba8318da534edf41bf7d9c47ff1e6bca"
    "c3180b7e6fd84ed26c82beec8b3550ba"
)

OUT_ROOT = (
    ROOT
    / "outputs/joint_semantic_counting_v1"
    / "s0_clip_dev_v1"
)

MODEL_NAME = "ViT-B-32-quickgelu"
PRETRAINED = "openai"

IMAGE_BATCH = 64
TEXT_BATCH = 128


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            x = f.read(1024 * 1024)

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def normalize_text(x):

    return " ".join(
        str(x)
        .strip()
        .lower()
        .split()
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

        images = [
            preprocess(
                Image.open(p)
                .convert("RGB")
            )
            for p in batch_paths
        ]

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

        print(
            f"images "
            f"{min(start + len(batch_paths), len(paths))}"
            f"/{len(paths)}",
            flush=True,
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

    # EXACT prompt convention from existing baseline.
    prompts = [
        f"a photo of {q}"
        for q in queries
    ]

    feats = []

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


def choose_balanced_threshold(
    y,
    score,
):

    fpr, tpr, thresholds = (
        roc_curve(
            y,
            score,
        )
    )

    specificity = (
        1.0
        -
        fpr
    )

    balanced = (
        tpr
        +
        specificity
    ) / 2.0

    best = np.nanmax(
        balanced
    )

    candidates = np.where(
        np.isclose(
            balanced,
            best,
        )
    )[0]

    # Tie-break:
    # prefer higher specificity.
    idx = candidates[
        np.argmin(
            fpr[
                candidates
            ]
        )
    ]

    return (
        float(
            thresholds[idx]
        ),
        float(
            balanced[idx]
        ),
    )


def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--limit",
        type=int,
        default=0,
    )

    args = ap.parse_args()

    manifest_sha = sha256_file(
        MANIFEST
    )

    if (
        manifest_sha
        !=
        EXPECTED_MANIFEST_SHA
    ):

        raise RuntimeError(
            "Frozen semantic manifest SHA mismatch."
        )

    if "test" in META.name.lower():

        raise RuntimeError(
            "Refusing semantic TEST access."
        )

    df = pd.read_csv(
        META
    )

    if len(df) != 2000:

        raise RuntimeError(
            f"Expected 2000 DEV pairs, got {len(df)}"
        )

    if (
        (df["label_present"] == 1).sum()
        !=
        1000
        or
        (df["label_present"] == 0).sum()
        !=
        1000
    ):

        raise RuntimeError(
            "DEV class inventory mismatch."
        )

    if args.limit > 0:

        work = (
            df.head(
                args.limit
            )
            .copy()
        )

        suffix = (
            f"_smoke{args.limit}"
        )

    else:

        work = df.copy()
        suffix = ""

    work[
        "query_normalized"
    ] = (
        work[
            "query"
        ]
        .map(
            normalize_text
        )
    )

    work[
        "image_path"
    ] = [
        str(
            IMAGE_ROOT
            /
            str(x)
        )
        for x in work[
            "file_name"
        ]
    ]

    for p in work[
        "image_path"
    ]:

        if not Path(p).exists():
            raise FileNotFoundError(p)

    print("=" * 100)
    print(
        "S0-B FROZEN CLIP — SEMANTIC DEV"
    )
    print("=" * 100)

    print(
        "Pairs:",
        len(work),
    )

    print(
        "Model:",
        MODEL_NAME,
        PRETRAINED,
    )

    print(
        'Prompt: "a photo of {query}"'
    )

    print(
        "Score: L2-normalized image/text cosine"
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device,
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

    print(
        "Unique images:",
        len(image_table),
    )

    image_features = encode_images(
        model,
        preprocess,
        image_table[
            "image_path"
        ].tolist(),
        device,
    )

    image_map = {
        str(row.file_name):
            image_features[i]

        for i, row in (
            image_table
            .iterrows()
        )
    }

    queries = sorted(
        work[
            "query_normalized"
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

        for i, q in enumerate(
            queries
        )
    }

    scores = []

    for _, row in (
        work.iterrows()
    ):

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
    ] = scores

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

    auc = float(
        roc_auc_score(
            y,
            score,
        )
    )

    ap_score = float(
        average_precision_score(
            y,
            score,
        )
    )

    threshold, best_ba = (
        choose_balanced_threshold(
            y,
            score,
        )
    )

    pred = (
        score
        >=
        threshold
    ).astype(int)

    present_recall = float(
        pred[
            y == 1
        ].mean()
    )

    absent_rejection = float(
        (
            pred[
                y == 0
            ]
            ==
            0
        ).mean()
    )

    balanced_accuracy = float(
        0.5
        *
        (
            present_recall
            +
            absent_rejection
        )
    )

    summary = {

        "protocol":
            "S0-B frozen global CLIP",

        "num_pairs":
            int(
                len(work)
            ),

        "num_present":
            int(
                (y == 1).sum()
            ),

        "num_absent":
            int(
                (y == 0).sum()
            ),

        "model_name":
            MODEL_NAME,

        "pretrained":
            PRETRAINED,

        "prompt_template":
            "a photo of {query}",

        "score":
            "cosine between L2-normalized image/text embeddings",

        "auroc":
            auc,

        "average_precision":
            ap_score,

        "dev_selected_threshold":
            threshold,

        "dev_balanced_accuracy":
            balanced_accuracy,

        "dev_present_recall":
            present_recall,

        "dev_absent_rejection":
            absent_rejection,

        "dev_f1":
            float(
                f1_score(
                    y,
                    pred,
                )
            ),

        "present_score_mean":
            float(
                score[
                    y == 1
                ].mean()
            ),

        "present_score_median":
            float(
                np.median(
                    score[
                        y == 1
                    ]
                )
            ),

        "absent_score_mean":
            float(
                score[
                    y == 0
                ].mean()
            ),

        "absent_score_median":
            float(
                np.median(
                    score[
                        y == 0
                    ]
                )
            ),

        "semantic_split_manifest_sha256":
            manifest_sha,

        "dev_pairs_sha256":
            sha256_file(
                META
            ),

        "semantic_test_accessed":
            False,

        "limit":
            int(
                args.limit
            ),
    }

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    pred_path = (
        OUT_ROOT
        /
        f"clip_dev_scores_v1{suffix}.csv"
    )

    summary_path = (
        OUT_ROOT
        /
        f"clip_dev_summary_v1{suffix}.json"
    )

    work.to_csv(
        pred_path,
        index=False,
    )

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
    print("S0-B SUMMARY")
    print("=" * 100)

    for k, v in summary.items():

        if isinstance(v, float):

            print(
                f"{k:40s}: "
                f"{v:.6f}"
            )

        else:

            print(
                f"{k:40s}: "
                f"{v}"
            )

    print()
    print(
        "Scores:",
        pred_path,
    )

    print(
        "Summary:",
        summary_path,
    )

    print()
    print(
        "SEMANTIC TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
