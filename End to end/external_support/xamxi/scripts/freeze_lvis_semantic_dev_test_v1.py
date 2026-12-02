#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import pandas as pd


ROOT = Path.cwd()

DATA = (
    ROOT
    / "generated/joint_semantic_counting_v1"
)

PAIRS = (
    DATA
    / "lvis_val_semantic_pairs_v1.csv"
)

IMAGES = (
    DATA
    / "lvis_val_selected_images_v1.csv"
)

SOURCE_DATASET_MANIFEST = (
    DATA
    / "joint_semantic_dataset_v1_manifest.json"
)

EXPECTED_DATASET_MANIFEST_SHA = (
    "3f7cced7c31827778506f58aa3ea8130616a2d27"
    "aae383661eb4ca8a6f04764d"
)

SALT = (
    "JOINT_SEMANTIC_COUNTING_V1"
    "::LVIS_VAL_DEV_TEST_V1"
    "::2026-10-17"
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            x = f.read(
                1024 * 1024
            )

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def split_key(image_id):

    s = (
        f"{SALT}::{int(image_id)}"
    ).encode()

    return hashlib.sha256(
        s
    ).hexdigest()


# ============================================================
# VERIFY FROZEN SOURCE DATASET
# ============================================================

source_manifest_sha = sha256_file(
    SOURCE_DATASET_MANIFEST
)

if (
    source_manifest_sha
    !=
    EXPECTED_DATASET_MANIFEST_SHA
):

    raise RuntimeError(
        "Joint Semantic Dataset V1 manifest SHA mismatch.\n"
        f"Expected: {EXPECTED_DATASET_MANIFEST_SHA}\n"
        f"Actual:   {source_manifest_sha}"
    )


pairs = pd.read_csv(
    PAIRS
)

images = pd.read_csv(
    IMAGES
)


print("=" * 100)
print("SOURCE AUDIT")
print("=" * 100)

print(
    "Images:",
    len(images),
)

print(
    "Pairs:",
    len(pairs),
)


if len(images) != 2000:
    raise RuntimeError(
        "Expected exactly 2000 VAL images."
    )

if len(pairs) != 4000:
    raise RuntimeError(
        "Expected exactly 4000 VAL pairs."
    )


if (
    images["image_id"].nunique()
    !=
    2000
):
    raise RuntimeError(
        "VAL image_id is not unique."
    )


pair_counts = (
    pairs
    .groupby(
        "image_id"
    )
    .size()
)

if not (
    pair_counts
    ==
    2
).all():

    raise RuntimeError(
        "Every image must have exactly 2 semantic pairs."
    )


present_counts = (
    pairs
    .groupby(
        "image_id"
    )[
        "label_present"
    ]
    .sum()
)

if not (
    present_counts
    ==
    1
).all():

    raise RuntimeError(
        "Every image must contain "
        "1 positive + 1 negative pair."
    )


if (
    set(
        images[
            "image_id"
        ].astype(int)
    )
    !=
    set(
        pairs[
            "image_id"
        ].astype(int)
    )
):

    raise RuntimeError(
        "Image inventory mismatch."
    )


# ============================================================
# DETERMINISTIC IMAGE-LEVEL SPLIT
#
# Hash ordering rather than RNG:
# - deterministic across machines / numpy versions
# - both semantic pairs always remain together
# ============================================================

ids = sorted(
    images[
        "image_id"
    ]
    .astype(int)
    .tolist(),
    key=split_key,
)


dev_ids = set(
    ids[:1000]
)

test_ids = set(
    ids[1000:]
)


if (
    dev_ids
    &
    test_ids
):

    raise RuntimeError(
        "DEV/TEST overlap."
    )


if (
    len(dev_ids) != 1000
    or
    len(test_ids) != 1000
):

    raise RuntimeError(
        "Unexpected split sizes."
    )


# ============================================================
# MATERIALIZE CSVs
# ============================================================

dev_images = (
    images[
        images[
            "image_id"
        ]
        .astype(int)
        .isin(
            dev_ids
        )
    ]
    .sort_values(
        "image_id"
    )
    .reset_index(
        drop=True
    )
)

test_images = (
    images[
        images[
            "image_id"
        ]
        .astype(int)
        .isin(
            test_ids
        )
    ]
    .sort_values(
        "image_id"
    )
    .reset_index(
        drop=True
    )
)


dev_pairs = (
    pairs[
        pairs[
            "image_id"
        ]
        .astype(int)
        .isin(
            dev_ids
        )
    ]
    .sort_values(
        [
            "image_id",
            "label_present",
        ],
        ascending=[
            True,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)

test_pairs = (
    pairs[
        pairs[
            "image_id"
        ]
        .astype(int)
        .isin(
            test_ids
        )
    ]
    .sort_values(
        [
            "image_id",
            "label_present",
        ],
        ascending=[
            True,
            False,
        ],
    )
    .reset_index(
        drop=True
    )
)


if len(dev_pairs) != 2000:
    raise RuntimeError(
        "DEV must contain 2000 pairs."
    )

if len(test_pairs) != 2000:
    raise RuntimeError(
        "TEST must contain 2000 pairs."
    )


outputs = {
    "dev_pairs":
        DATA
        / "lvis_semantic_dev_pairs_v1.csv",

    "test_pairs":
        DATA
        / "lvis_semantic_test_pairs_v1.csv",

    "dev_images":
        DATA
        / "lvis_semantic_dev_images_v1.csv",

    "test_images":
        DATA
        / "lvis_semantic_test_images_v1.csv",
}


dev_pairs.to_csv(
    outputs["dev_pairs"],
    index=False,
)

test_pairs.to_csv(
    outputs["test_pairs"],
    index=False,
)

dev_images.to_csv(
    outputs["dev_images"],
    index=False,
)

test_images.to_csv(
    outputs["test_images"],
    index=False,
)


# ============================================================
# SUMMARY
# ============================================================

def stats(df):

    pos = df[
        df[
            "label_present"
        ]
        ==
        1
    ]

    neg = df[
        df[
            "label_present"
        ]
        ==
        0
    ]

    return {
        "pairs":
            int(
                len(df)
            ),

        "present_pairs":
            int(
                len(pos)
            ),

        "absent_pairs":
            int(
                len(neg)
            ),

        "positive_category_coverage":
            int(
                pos[
                    "category_id"
                ]
                .nunique()
            ),

        "negative_category_coverage":
            int(
                neg[
                    "category_id"
                ]
                .nunique()
            ),

        "all_category_coverage":
            int(
                df[
                    "category_id"
                ]
                .nunique()
            ),

        "positive_count_min":
            int(
                pos[
                    "gt_count"
                ].min()
            ),

        "positive_count_max":
            int(
                pos[
                    "gt_count"
                ].max()
            ),

        "positive_count_mean":
            float(
                pos[
                    "gt_count"
                ].mean()
            ),
    }


manifest = {
    "name":
        "lvis_semantic_dev_test_v1",

    "source":
        str(
            PAIRS
        ),

    "source_pairs_sha256":
        sha256_file(
            PAIRS
        ),

    "source_images_sha256":
        sha256_file(
            IMAGES
        ),

    "joint_semantic_dataset_manifest_sha256":
        source_manifest_sha,

    "split_method":
        "SHA256(image_id + fixed salt)",

    "salt":
        SALT,

    "dev":
        {
            "images":
                len(
                    dev_images
                ),

            **stats(
                dev_pairs
            ),
        },

    "test":
        {
            "images":
                len(
                    test_images
                ),

            **stats(
                test_pairs
            ),
        },

    "dev_test_image_overlap":
        0,

    "semantic_test_status":
        "SEALED",

    "semantic_test_must_not_be_used_for":
        [
            "architecture selection",
            "checkpoint selection",
            "threshold selection",
            "hyperparameter tuning",
        ],

    "fsc_original_val_used":
        False,

    "fsc_test_accessed":
        False,
}


manifest_path = (
    DATA
    / "lvis_semantic_dev_test_v1_manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    )
    +
    "\n"
)


manifest_sha = sha256_file(
    manifest_path
)


sha_path = (
    DATA
    / "lvis_semantic_dev_test_v1_manifest.sha256"
)

sha_path.write_text(
    f"{manifest_sha}  "
    f"{manifest_path.name}\n"
)


print()
print("=" * 100)
print("SEMANTIC DEV")
print("=" * 100)

print(
    json.dumps(
        manifest["dev"],
        indent=2,
    )
)


print()
print("=" * 100)
print("SEMANTIC TEST — SEALED")
print("=" * 100)

print(
    json.dumps(
        manifest["test"],
        indent=2,
    )
)


print()
print("=" * 100)
print("FROZEN")
print("=" * 100)

print(
    "DEV/TEST overlap:",
    0,
)

print(
    "Manifest:",
    manifest_path,
)

print(
    "Manifest SHA256:",
    manifest_sha,
)

print()
print(
    "DO NOT use semantic TEST "
    "for model or threshold selection."
)
