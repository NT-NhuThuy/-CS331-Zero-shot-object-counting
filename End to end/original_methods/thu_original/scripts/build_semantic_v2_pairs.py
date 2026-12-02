#!/usr/bin/env python3

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip


ROOT = Path(".")

TRAIN_META = (
    ROOT /
    "generated/fsc147_instance_reasoning/train.csv"
)

VAL_META = (
    ROOT /
    "generated/fsc147_instance_reasoning/val.csv"
)

OUT_DIR = (
    ROOT /
    "generated/query_semantic_v2"
)

OUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# Relationships we do NOT want to call clean negatives.
AMBIGUOUS = {
    frozenset(("bird", "seagull")),
    frozenset(("bird", "flamingo")),
    frozenset(("oyster", "oyster shell")),
    frozenset(("donut", "donut holder")),
    frozenset(("flower", "flower pot")),
    frozenset((
        "package of fresh cut fruit",
        "grape",
    )),
    frozenset((
        "package of fresh cut fruit",
        "kiwi",
    )),
    frozenset((
        "package of fresh cut fruit",
        "peach",
    )),
}


def allowed(a, b):

    if a == b:
        return False

    if frozenset((a, b)) in AMBIGUOUS:
        return False

    return True


def normalize_meta(
    path,
    split,
):

    df = pd.read_csv(path)

    required = [
        "file_name",
        "query",
        "gt_count",
        "image_path",
    ]

    missing = [
        c
        for c in required
        if c not in df.columns
    ]

    if missing:
        raise RuntimeError(
            f"{path} missing columns: {missing}"
        )

    # One FSC147 counting target per image.
    # Remove accidental proposal-level duplication if any.
    base = (
        df[
            [
                "file_name",
                "query",
                "gt_count",
                "image_path",
            ]
        ]
        .drop_duplicates()
        .copy()
    )

    conflict = (
        base.groupby("file_name")["query"]
        .nunique()
    )

    if (conflict > 1).any():
        bad = conflict[
            conflict > 1
        ]

        raise RuntimeError(
            f"{split}: images with >1 native query:\n"
            f"{bad.head(20)}"
        )

    base = (
        base
        .drop_duplicates("file_name")
        .reset_index(drop=True)
    )

    base["split"] = split

    return base


def encode_labels(
    labels,
    model,
    tokenizer,
    device,
):

    prompts = [
        f"a photo of {x}"
        for x in labels
    ]

    with torch.no_grad():

        tokens = (
            tokenizer(prompts)
            .to(device)
        )

        feat = model.encode_text(
            tokens
        )

        feat = (
            feat
            /
            feat.norm(
                dim=-1,
                keepdim=True,
            )
        )

    return feat


def build_split(
    base,
    split,
    model,
    tokenizer,
    device,
):

    classes = sorted(
        base["query"]
        .astype(str)
        .unique()
        .tolist()
    )

    print()
    print("=" * 100)
    print(
        f"BUILDING {split.upper()}"
    )
    print("=" * 100)

    print(
        "Images:",
        len(base),
    )

    print(
        "Classes:",
        len(classes),
    )

    features = encode_labels(
        classes,
        model,
        tokenizer,
        device,
    )

    similarity = (
        features
        @
        features.T
    )

    class_to_idx = {
        c: i
        for i, c
        in enumerate(classes)
    }

    nearest = {}

    for scene in classes:

        i = class_to_idx[
            scene
        ]

        order = (
            torch.argsort(
                similarity[i],
                descending=True,
            )
            .detach()
            .cpu()
            .tolist()
        )

        candidates = []

        for j in order:

            candidate = classes[j]

            if not allowed(
                scene,
                candidate,
            ):
                continue

            candidates.append(
                (
                    candidate,
                    float(
                        similarity[
                            i,
                            j,
                        ].item()
                    ),
                )
            )

        if not candidates:
            raise RuntimeError(
                f"No negative candidate "
                f"for class {scene}"
            )

        nearest[
            scene
        ] = candidates[0]

    rows = []

    for _, r in base.iterrows():

        scene = str(
            r["query"]
        )

        neg_query, neg_sim = (
            nearest[scene]
        )

        # --------------------------
        # Positive
        # --------------------------

        rows.append({
            "split":
                split,

            "file_name":
                str(
                    r["file_name"]
                ),

            "image_path":
                str(
                    r["image_path"]
                ),

            "scene_class":
                scene,

            "query":
                scene,

            "pair_type":
                "POSITIVE_NATIVE",

            "semantic_label_proxy":
                1,

            "absence_status":
                "PRESENT_NATIVE_GT",

            "semantic_rank":
                0,

            "semantic_similarity":
                1.0,

            "gt_count":
                int(
                    r["gt_count"]
                ),
        })

        # --------------------------
        # Constructed negative
        # --------------------------

        rows.append({
            "split":
                split,

            "file_name":
                str(
                    r["file_name"]
                ),

            "image_path":
                str(
                    r["image_path"]
                ),

            "scene_class":
                scene,

            "query":
                neg_query,

            "pair_type":
                "NEGATIVE_CONSTRUCTED",

            "semantic_label_proxy":
                0,

            "absence_status":
                "UNVERIFIED_CONSTRUCTED",

            "semantic_rank":
                1,

            "semantic_similarity":
                neg_sim,

            "gt_count":
                0,
        })

    out = pd.DataFrame(
        rows
    )

    mapping = (
        pd.DataFrame(
            [
                {
                    "scene_class":
                        scene,

                    "negative_query":
                        nearest[scene][0],

                    "text_similarity":
                        nearest[scene][1],
                }
                for scene
                in classes
            ]
        )
        .sort_values(
            "scene_class"
        )
        .reset_index(
            drop=True
        )
    )

    return (
        out,
        mapping,
        classes,
    )


def main():

    print("=" * 100)
    print(
        "SEMANTIC V2 — CLASS-DISJOINT "
        "PAIR CONSTRUCTION"
    )
    print("=" * 100)

    print(
        "TEST split: NOT ACCESSED"
    )

    train = normalize_meta(
        TRAIN_META,
        "train",
    )

    val = normalize_meta(
        VAL_META,
        "val",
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

    model_name = (
        "ViT-B-32"
    )

    model, _, _ = (
        open_clip
        .create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = (
        open_clip
        .get_tokenizer(
            model_name
        )
    )

    model.eval()

    (
        train_pairs,
        train_map,
        train_classes,
    ) = build_split(
        train,
        "train",
        model,
        tokenizer,
        device,
    )

    (
        val_pairs,
        val_map,
        val_classes,
    ) = build_split(
        val,
        "val",
        model,
        tokenizer,
        device,
    )

    overlap = (
        set(train_classes)
        &
        set(val_classes)
    )

    if overlap:
        raise RuntimeError(
            "TRAIN/VAL class leakage: "
            f"{sorted(overlap)}"
        )

    train_out = (
        OUT_DIR /
        "train_pairs.csv"
    )

    val_out = (
        OUT_DIR /
        "val_pairs.csv"
    )

    train_map_out = (
        OUT_DIR /
        "train_negative_mapping.csv"
    )

    val_map_out = (
        OUT_DIR /
        "val_negative_mapping.csv"
    )

    train_pairs.to_csv(
        train_out,
        index=False,
    )

    val_pairs.to_csv(
        val_out,
        index=False,
    )

    train_map.to_csv(
        train_map_out,
        index=False,
    )

    val_map.to_csv(
        val_map_out,
        index=False,
    )

    print()
    print("=" * 100)
    print("FINAL")
    print("=" * 100)

    print(
        "TRAIN images:",
        train["file_name"].nunique(),
    )

    print(
        "TRAIN classes:",
        len(train_classes),
    )

    print(
        "TRAIN pairs:",
        len(train_pairs),
    )

    print(
        "  positive:",
        int(
            (
                train_pairs[
                    "semantic_label_proxy"
                ]
                == 1
            ).sum()
        ),
    )

    print(
        "  constructed negative:",
        int(
            (
                train_pairs[
                    "semantic_label_proxy"
                ]
                == 0
            ).sum()
        ),
    )

    print()

    print(
        "VAL images:",
        val["file_name"].nunique(),
    )

    print(
        "VAL classes:",
        len(val_classes),
    )

    print(
        "VAL pairs:",
        len(val_pairs),
    )

    print(
        "  positive:",
        int(
            (
                val_pairs[
                    "semantic_label_proxy"
                ]
                == 1
            ).sum()
        ),
    )

    print(
        "  constructed negative:",
        int(
            (
                val_pairs[
                    "semantic_label_proxy"
                ]
                == 0
            ).sum()
        ),
    )

    print()

    print(
        "TRAIN ∩ VAL classes:",
        len(overlap),
    )

    print()
    print(
        "Negative labels are "
        "UNVERIFIED_CONSTRUCTED."
    )

    print(
        "They must NOT be described "
        "as verified absence."
    )

    print()
    print(
        "Saved:",
        train_out,
    )

    print(
        "Saved:",
        val_out,
    )

    print(
        "Saved:",
        train_map_out,
    )

    print(
        "Saved:",
        val_map_out,
    )

    print()
    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
