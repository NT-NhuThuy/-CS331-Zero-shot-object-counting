#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path.cwd()

ANN_ROOT = (
    ROOT
    / "data/lvis_v1/annotations"
)

JOINT_ROOT = (
    ROOT
    / "generated/joint_semantic_counting_v1"
)

HOLDOUT_PATH = (
    ROOT
    / "Experiment/research/"
      "JOINT_SEMANTIC_COUNTING_V1/"
      "semantic_holdout_fsc_dev18_v1.json"
)

EXPECTED_HOLDOUT_SHA = (
    "6fa0888da755bc16971f9bc3ce734fd1c"
    "52abdb85add9edb8b70ad2d259290d2"
)


def sha256_file(path):

    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

        while True:

            x = f.read(
                1024 * 1024
            )

            if not x:
                break

            h.update(x)

    return h.hexdigest()


def norm_query(x):

    return (
        str(x)
        .replace("_", " ")
        .strip()
    )


def choose_rarest(
    ids,
    freq,
    rng,
):

    ids = sorted(
        set(
            int(x)
            for x in ids
        )
    )

    if not ids:
        raise RuntimeError(
            "choose_rarest() got empty list."
        )

    min_freq = min(
        freq[x]
        for x in ids
    )

    candidates = [
        x
        for x in ids
        if freq[x] == min_freq
    ]

    return int(
        rng.choice(
            candidates
        )
    )


def build_split(
    split,
    num_images,
    seed,
    blocked_ids,
):

    ann_path = (
        ANN_ROOT
        /
        f"lvis_v1_{split}.json"
    )

    print()
    print("=" * 110)
    print(
        f"LOAD LVIS {split.upper()}"
    )
    print("=" * 110)

    with open(
        ann_path,
        "r",
    ) as f:

        d = json.load(f)

    images = d["images"]
    anns = d["annotations"]
    cats = d["categories"]

    cat_by_id = {
        int(c["id"]): c
        for c in cats
    }

    # ========================================================
    # POSITIVE INSTANCE COUNTS
    # ========================================================

    positive_count = defaultdict(
        Counter
    )

    for a in anns:

        image_id = int(
            a["image_id"]
        )

        category_id = int(
            a["category_id"]
        )

        positive_count[
            image_id
        ][
            category_id
        ] += 1

    # ========================================================
    # FIRST PASS:
    # find images that have BOTH
    #   - allowed positive query
    #   - allowed verified negative query
    #
    # Blocked categories are excluded from BOTH sides.
    # ========================================================

    eligible = []

    pos_freq = Counter()
    neg_freq = Counter()

    for img in images:

        image_id = int(
            img["id"]
        )

        coco_url = str(
            img.get(
                "coco_url",
                "",
            )
        )

        if not coco_url:
            continue

        pos_ids = [
            int(cid)
            for cid in (
                positive_count[
                    image_id
                ].keys()
            )
            if (
                int(cid)
                not in blocked_ids
                and
                int(cid)
                in cat_by_id
            )
        ]

        neg_ids = [
            int(cid)
            for cid in img.get(
                "neg_category_ids",
                [],
            )
            if (
                int(cid)
                not in blocked_ids
                and
                int(cid)
                in cat_by_id
            )
        ]

        # Defensive checks.
        overlap = (
            set(pos_ids)
            &
            set(neg_ids)
        )

        if overlap:

            raise RuntimeError(
                f"LVIS {split} image {image_id} "
                f"has POS/NEG conflict: "
                f"{sorted(overlap)}"
            )

        if (
            not pos_ids
            or
            not neg_ids
        ):
            continue

        eligible.append(
            {
                "image":
                    img,

                "image_id":
                    image_id,

                "positive_ids":
                    pos_ids,

                "negative_ids":
                    neg_ids,
            }
        )

        for cid in pos_ids:
            pos_freq[cid] += 1

        for cid in neg_ids:
            neg_freq[cid] += 1

    print(
        "Eligible images:",
        len(eligible),
    )

    if len(eligible) < num_images:

        raise RuntimeError(
            f"Requested {num_images} images "
            f"but only {len(eligible)} eligible."
        )

    # ========================================================
    # DETERMINISTIC IMAGE SAMPLE
    # ========================================================

    rng = np.random.default_rng(
        seed
    )

    selected_indices = (
        rng.choice(
            len(eligible),
            size=num_images,
            replace=False,
        )
    )

    selected_indices = sorted(
        int(x)
        for x in selected_indices
    )

    selected = [
        eligible[i]
        for i in selected_indices
    ]

    # ========================================================
    # ONE POSITIVE + ONE VERIFIED NEGATIVE PER IMAGE
    #
    # Within each selected image, prefer globally rarer
    # categories to improve semantic coverage.
    # ========================================================

    rows = []

    selected_pos_freq = Counter()
    selected_neg_freq = Counter()

    for pair_group_id, item in enumerate(
        selected
    ):

        img = item[
            "image"
        ]

        image_id = item[
            "image_id"
        ]

        pos_id = choose_rarest(
            item[
                "positive_ids"
            ],
            pos_freq,
            rng,
        )

        neg_id = choose_rarest(
            item[
                "negative_ids"
            ],
            neg_freq,
            rng,
        )

        selected_pos_freq[
            pos_id
        ] += 1

        selected_neg_freq[
            neg_id
        ] += 1

        pos_cat = cat_by_id[
            pos_id
        ]

        neg_cat = cat_by_id[
            neg_id
        ]

        coco_url = str(
            img[
                "coco_url"
            ]
        )

        file_name = (
            coco_url
            .rstrip("/")
            .split("/")[-1]
        )

        common = {
            "split":
                split,

            "pair_group_id":
                pair_group_id,

            "image_id":
                image_id,

            "file_name":
                file_name,

            "coco_url":
                coco_url,

            "width":
                int(
                    img["width"]
                ),

            "height":
                int(
                    img["height"]
                ),
        }

        # PRESENT pair.
        rows.append(
            {
                **common,

                "label_present":
                    1,

                "category_id":
                    pos_id,

                "category_name":
                    pos_cat["name"],

                "query":
                    norm_query(
                        pos_cat["name"]
                    ),

                "gt_count":
                    int(
                        positive_count[
                            image_id
                        ][
                            pos_id
                        ]
                    ),

                "pair_source":
                    "annotated_positive",
            }
        )

        # VERIFIED ABSENT pair.
        rows.append(
            {
                **common,

                "label_present":
                    0,

                "category_id":
                    neg_id,

                "category_name":
                    neg_cat["name"],

                "query":
                    norm_query(
                        neg_cat["name"]
                    ),

                "gt_count":
                    0,

                "pair_source":
                    "verified_negative",
            }
        )

    pairs = pd.DataFrame(
        rows
    )

    # ========================================================
    # HARD SANITY CHECKS
    # ========================================================

    if len(pairs) != (
        num_images * 2
    ):

        raise RuntimeError(
            "Unexpected pair count."
        )

    counts_per_group = (
        pairs
        .groupby(
            "pair_group_id"
        )
        .size()
    )

    if not (
        counts_per_group
        ==
        2
    ).all():

        raise RuntimeError(
            "Every image must have exactly 2 pairs."
        )

    present_per_group = (
        pairs
        .groupby(
            "pair_group_id"
        )[
            "label_present"
        ]
        .sum()
    )

    if not (
        present_per_group
        ==
        1
    ).all():

        raise RuntimeError(
            "Every image must have "
            "1 positive + 1 negative."
        )

    used_ids = set(
        pairs[
            "category_id"
        ].astype(int)
    )

    leaked = (
        used_ids
        &
        blocked_ids
    )

    if leaked:

        raise RuntimeError(
            "SEMANTIC HOLDOUT LEAKAGE: "
            f"{sorted(leaked)}"
        )

    pos_rows = pairs[
        pairs[
            "label_present"
        ]
        ==
        1
    ]

    neg_rows = pairs[
        pairs[
            "label_present"
        ]
        ==
        0
    ]

    if not (
        neg_rows[
            "gt_count"
        ]
        ==
        0
    ).all():

        raise RuntimeError(
            "Negative pair with non-zero GT."
        )

    if not (
        pos_rows[
            "gt_count"
        ]
        >
        0
    ).all():

        raise RuntimeError(
            "Positive pair with zero GT."
        )

    # ========================================================
    # SAVE
    # ========================================================

    JOINT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    csv_path = (
        JOINT_ROOT
        /
        f"lvis_{split}_semantic_pairs_v1.csv"
    )

    pairs.to_csv(
        csv_path,
        index=False,
    )

    images_path = (
        JOINT_ROOT
        /
        f"lvis_{split}_selected_images_v1.csv"
    )

    (
        pairs[
            [
                "image_id",
                "file_name",
                "coco_url",
                "width",
                "height",
            ]
        ]
        .drop_duplicates(
            subset=[
                "image_id"
            ]
        )
        .to_csv(
            images_path,
            index=False,
        )
    )

    manifest = {
        "name":
            "joint_semantic_dataset_v1",

        "split":
            split,

        "seed":
            seed,

        "source_annotation":
            str(
                ann_path
            ),

        "source_annotation_sha256":
            sha256_file(
                ann_path
            ),

        "semantic_holdout_sha256":
            EXPECTED_HOLDOUT_SHA,

        "semantic_holdout_blocked_ids":
            sorted(
                blocked_ids
            ),

        "num_selected_images":
            num_images,

        "num_pairs":
            len(pairs),

        "num_present_pairs":
            len(pos_rows),

        "num_verified_absent_pairs":
            len(neg_rows),

        "positive_category_coverage":
            int(
                pos_rows[
                    "category_id"
                ]
                .nunique()
            ),

        "negative_category_coverage":
            int(
                neg_rows[
                    "category_id"
                ]
                .nunique()
            ),

        "all_category_coverage":
            int(
                pairs[
                    "category_id"
                ]
                .nunique()
            ),

        "positive_gt_count": {
            "min":
                int(
                    pos_rows[
                        "gt_count"
                    ].min()
                ),

            "max":
                int(
                    pos_rows[
                        "gt_count"
                    ].max()
                ),

            "mean":
                float(
                    pos_rows[
                        "gt_count"
                    ].mean()
                ),

            "median":
                float(
                    pos_rows[
                        "gt_count"
                    ].median()
                ),
        },

        "blocked_category_leakage":
            [],

        "unknown_pairs_used_as_negative":
            0,

        "one_positive_one_negative_per_image":
            True,

        "fsc_original_val_used":
            False,

        "fsc_test_accessed":
            False,
    }

    manifest_path = (
        JOINT_ROOT
        /
        f"lvis_{split}_semantic_pairs_v1_manifest.json"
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

    dataset_sha = sha256_file(
        csv_path
    )

    sha_path = (
        JOINT_ROOT
        /
        f"lvis_{split}_semantic_pairs_v1.sha256"
    )

    sha_path.write_text(
        f"{dataset_sha}  "
        f"{csv_path.name}\n"
    )

    # ========================================================
    # REPORT
    # ========================================================

    print()
    print("=" * 110)
    print(
        f"SEMANTIC DATASET V1 — {split.upper()}"
    )
    print("=" * 110)

    print(
        "Selected images:",
        num_images,
    )

    print(
        "Pairs:",
        len(pairs),
    )

    print(
        "Present pairs:",
        len(pos_rows),
    )

    print(
        "Verified absent pairs:",
        len(neg_rows),
    )

    print(
        "Positive category coverage:",
        manifest[
            "positive_category_coverage"
        ],
    )

    print(
        "Negative category coverage:",
        manifest[
            "negative_category_coverage"
        ],
    )

    print(
        "All category coverage:",
        manifest[
            "all_category_coverage"
        ],
    )

    print(
        "Positive count stats:",
        manifest[
            "positive_gt_count"
        ],
    )

    print(
        "Blocked leakage:",
        manifest[
            "blocked_category_leakage"
        ],
    )

    print(
        "CSV SHA256:",
        dataset_sha,
    )

    print()
    print(
        "CSV:",
        csv_path,
    )

    print(
        "Images:",
        images_path,
    )

    print(
        "Manifest:",
        manifest_path,
    )

    return {
        "manifest":
            manifest,

        "csv_path":
            str(
                csv_path
            ),

        "dataset_sha":
            dataset_sha,
    }


def main():

    holdout_sha = sha256_file(
        HOLDOUT_PATH
    )

    if holdout_sha != EXPECTED_HOLDOUT_SHA:

        raise RuntimeError(
            "Frozen semantic holdout SHA mismatch.\n"
            f"Expected: {EXPECTED_HOLDOUT_SHA}\n"
            f"Actual:   {holdout_sha}"
        )

    holdout = json.loads(
        HOLDOUT_PATH.read_text()
    )

    blocked_ids = set(
        int(x)
        for x in holdout[
            "blocked_lvis_category_ids"
        ]
    )

    print("=" * 110)
    print("FROZEN SEMANTIC HOLDOUT VERIFIED")
    print("=" * 110)

    print(
        "SHA256:",
        holdout_sha,
    )

    print(
        "Blocked IDs:",
        sorted(
            blocked_ids
        ),
    )

    train = build_split(
        split="train",
        num_images=10000,
        seed=42,
        blocked_ids=blocked_ids,
    )

    val = build_split(
        split="val",
        num_images=2000,
        seed=4242,
        blocked_ids=blocked_ids,
    )

    combined = {
        "name":
            "joint_semantic_dataset_v1",

        "train":
            train,

        "val":
            val,

        "semantic_holdout_sha256":
            holdout_sha,

        "fsc_original_val_used":
            False,

        "fsc_test_accessed":
            False,
    }

    combined_path = (
        JOINT_ROOT
        /
        "joint_semantic_dataset_v1_manifest.json"
    )

    combined_path.write_text(
        json.dumps(
            combined,
            indent=2,
            ensure_ascii=False,
        )
        +
        "\n"
    )

    combined_sha = sha256_file(
        combined_path
    )

    (
        JOINT_ROOT
        /
        "joint_semantic_dataset_v1_manifest.sha256"
    ).write_text(
        f"{combined_sha}  "
        f"{combined_path.name}\n"
    )

    print()
    print("=" * 110)
    print("JOINT SEMANTIC DATASET V1 FROZEN")
    print("=" * 110)

    print(
        "Manifest:",
        combined_path,
    )

    print(
        "Manifest SHA256:",
        combined_sha,
    )

    print()
    print(
        "NO IMAGE HAS BEEN DOWNLOADED YET."
    )


if __name__ == "__main__":
    main()
