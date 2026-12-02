#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import gc
import json


ROOT = Path(
    "data/lvis_v1/annotations"
)

OUT = Path(
    "Experiment/research/JOINT_SEMANTIC_COUNTING_V1"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


def summarize(split):

    path = (
        ROOT
        /
        f"lvis_v1_{split}.json"
    )

    print()
    print("=" * 110)
    print(split.upper())
    print("=" * 110)

    with open(
        path,
        "r",
    ) as f:
        d = json.load(f)

    images = d["images"]
    anns = d["annotations"]
    cats = d["categories"]

    cat_by_id = {
        int(c["id"]): c["name"]
        for c in cats
    }

    # ========================================================
    # POSITIVE PAIRS
    # ========================================================

    positive_count = Counter()

    for a in anns:

        positive_count[
            (
                int(a["image_id"]),
                int(a["category_id"]),
            )
        ] += 1

    positive_pairs = set(
        positive_count.keys()
    )

    positive_categories = {
        cid
        for _, cid
        in positive_pairs
    }

    # ========================================================
    # VERIFIED NEGATIVES
    # ========================================================

    verified_negative_pairs = set()

    negative_per_image = []

    images_with_neg = 0

    neg_category_freq = Counter()

    not_exhaustive_pairs = set()

    conflicts_pos_neg = []
    conflicts_neg_notex = []

    for img in images:

        image_id = int(
            img["id"]
        )

        neg = set(
            int(x)
            for x in img.get(
                "neg_category_ids",
                [],
            )
        )

        notex = set(
            int(x)
            for x in img.get(
                "not_exhaustive_category_ids",
                [],
            )
        )

        if len(neg) > 0:
            images_with_neg += 1

        negative_per_image.append(
            len(neg)
        )

        for cid in neg:

            pair = (
                image_id,
                cid,
            )

            verified_negative_pairs.add(
                pair
            )

            neg_category_freq[
                cid
            ] += 1

            if pair in positive_pairs:
                conflicts_pos_neg.append(
                    pair
                )

        for cid in notex:

            pair = (
                image_id,
                cid,
            )

            not_exhaustive_pairs.add(
                pair
            )

            if cid in neg:

                conflicts_neg_notex.append(
                    pair
                )

    negative_categories = {
        cid
        for _, cid
        in verified_negative_pairs
    }

    # ========================================================
    # COUNT DISTRIBUTION FOR POSITIVES
    # ========================================================

    count_hist = Counter(
        positive_count.values()
    )

    count_values = list(
        positive_count.values()
    )

    count_values_sorted = sorted(
        count_values
    )

    def percentile(q):

        if not count_values_sorted:
            return None

        idx = int(
            round(
                q
                *
                (
                    len(
                        count_values_sorted
                    )
                    -
                    1
                )
            )
        )

        return int(
            count_values_sorted[
                idx
            ]
        )

    # ========================================================
    # CATEGORY COVERAGE
    # ========================================================

    all_category_ids = set(
        cat_by_id.keys()
    )

    both = (
        positive_categories
        &
        negative_categories
    )

    only_positive = (
        positive_categories
        -
        negative_categories
    )

    only_negative = (
        negative_categories
        -
        positive_categories
    )

    neither = (
        all_category_ids
        -
        (
            positive_categories
            |
            negative_categories
        )
    )

    # ========================================================
    # NEGATIVE FREQUENCY
    # ========================================================

    most_common_neg = []

    for cid, n in (
        neg_category_freq
        .most_common(20)
    ):

        most_common_neg.append(
            {
                "category_id":
                    cid,

                "category_name":
                    cat_by_id.get(
                        cid,
                        "UNKNOWN",
                    ),

                "verified_negative_pairs":
                    n,
            }
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    summary = {
        "split":
            split,

        "images":
            len(images),

        "annotations":
            len(anns),

        "categories":
            len(cats),

        "positive_pairs":
            len(
                positive_pairs
            ),

        "verified_negative_pairs":
            len(
                verified_negative_pairs
            ),

        "not_exhaustive_pairs":
            len(
                not_exhaustive_pairs
            ),

        "images_with_verified_negatives":
            images_with_neg,

        "positive_category_coverage":
            len(
                positive_categories
            ),

        "negative_category_coverage":
            len(
                negative_categories
            ),

        "categories_with_both_pos_and_neg":
            len(
                both
            ),

        "categories_only_positive":
            len(
                only_positive
            ),

        "categories_only_negative":
            len(
                only_negative
            ),

        "categories_neither":
            len(
                neither
            ),

        "positive_negative_conflicts":
            len(
                conflicts_pos_neg
            ),

        "negative_notexhaustive_conflicts":
            len(
                conflicts_neg_notex
            ),

        "positive_gt_count_stats": {
            "min":
                min(
                    count_values
                ),

            "max":
                max(
                    count_values
                ),

            "mean":
                sum(
                    count_values
                )
                /
                len(
                    count_values
                ),

            "p50":
                percentile(
                    0.50
                ),

            "p90":
                percentile(
                    0.90
                ),

            "p95":
                percentile(
                    0.95
                ),

            "p99":
                percentile(
                    0.99
                ),
        },

        "most_common_verified_negative_categories":
            most_common_neg,
    }

    print(
        "Images:",
        summary["images"],
    )

    print(
        "Categories:",
        summary[
            "categories"
        ],
    )

    print(
        "Positive image-query pairs:",
        summary[
            "positive_pairs"
        ],
    )

    print(
        "Verified-negative image-query pairs:",
        summary[
            "verified_negative_pairs"
        ],
    )

    print(
        "Images with verified negatives:",
        summary[
            "images_with_verified_negatives"
        ],
    )

    print(
        "Positive category coverage:",
        summary[
            "positive_category_coverage"
        ],
    )

    print(
        "Negative category coverage:",
        summary[
            "negative_category_coverage"
        ],
    )

    print(
        "Categories with BOTH pos + neg supervision:",
        summary[
            "categories_with_both_pos_and_neg"
        ],
    )

    print(
        "POS/NEG conflicts:",
        summary[
            "positive_negative_conflicts"
        ],
    )

    print(
        "NEG/not-exhaustive conflicts:",
        summary[
            "negative_notexhaustive_conflicts"
        ],
    )

    print()
    print(
        "Positive GT count stats:",
        summary[
            "positive_gt_count_stats"
        ],
    )

    print()
    print(
        "Top verified-negative categories:"
    )

    for x in most_common_neg[
        :10
    ]:

        print(
            f"  {x['category_id']:4d} "
            f"{x['category_name']:<35s} "
            f"{x['verified_negative_pairs']}"
        )

    # Release giant JSON before VAL.
    del d
    del images
    del anns

    gc.collect()

    return summary


results = {}

for split in [
    "train",
    "val",
]:

    results[
        split
    ] = summarize(
        split
    )


out = (
    OUT
    /
    "lvis_annotation_audit_v1.json"
)

out.write_text(
    json.dumps(
        results,
        indent=2,
        ensure_ascii=False,
    )
    +
    "\n"
)

print()
print("=" * 110)
print("SAVED")
print("=" * 110)

print(out)
