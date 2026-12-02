#!/usr/bin/env python3

import json
from collections import defaultdict, Counter
from pathlib import Path

import pandas as pd


ROOT = Path(".")

ANN = (
    ROOT /
    "data/fscd147/countgd_val_fscd147.json"
)

FILES = [
    (
        "V4_CLEAN",
        ROOT /
        "generated/presence/val_pairs_v4_clean.csv",
        "target",
    ),
    (
        "COUNTGD_HARDMINE_META",
        ROOT /
        "generated/presence/countgd_hardmine_k5_meta.csv",
        "query",
    ),
    (
        "PECV_FINAL",
        ROOT /
        "generated/presence/pecv_count_ground_truth.csv",
        "query",
    ),
]


def main():

    with open(ANN) as f:
        coco = json.load(f)

    id_to_name = {
        int(c["id"]): str(c["name"])
        for c in coco["categories"]
    }

    file_to_id = {
        str(x["file_name"]): int(x["id"])
        for x in coco["images"]
    }

    categories_by_image = defaultdict(list)

    for ann in coco["annotations"]:
        categories_by_image[
            int(ann["image_id"])
        ].append(
            id_to_name[
                int(ann["category_id"])
            ]
        )

    annotated_sets = {
        image_id: set(names)
        for image_id, names
        in categories_by_image.items()
    }

    print("=" * 100)
    print("SEMANTIC NEGATIVE VALIDITY AUDIT")
    print("=" * 100)

    multi = {
        k: v
        for k, v
        in annotated_sets.items()
        if len(v) > 1
    }

    print(
        "Images with annotations:",
        len(annotated_sets),
    )

    print(
        "Multi-category images:",
        len(multi),
    )

    print()

    if multi:
        print("Examples of multi-category images:")
        for image_id, cats in list(
            multi.items()
        )[:20]:
            print(
                image_id,
                sorted(cats),
            )

    all_bad = []

    for label, path, query_col in FILES:

        if not path.exists():
            print()
            print(
                f"[{label}] missing:",
                path,
            )
            continue

        df = pd.read_csv(path)

        # only constructed negatives where possible
        if "gt_presence" in df.columns:
            sdf = df[
                df["gt_presence"] == 0
            ].copy()
        else:
            sdf = df.copy()

        rows = []

        for _, r in sdf.iterrows():

            if "original_image_id" in r.index:
                image_id = int(
                    r["original_image_id"]
                )
            elif "image_id" in r.index:
                image_id = int(
                    r["image_id"]
                )
            elif "file_name" in r.index:
                image_id = file_to_id.get(
                    str(r["file_name"])
                )
            else:
                image_id = None

            query = str(
                r[query_col]
            )

            cats = (
                annotated_sets.get(
                    image_id,
                    set(),
                )
                if image_id is not None
                else set()
            )

            collision = (
                query in cats
            )

            rows.append({
                "source": label,
                "image_id": image_id,
                "file_name":
                    str(
                        r.get(
                            "file_name",
                            "",
                        )
                    ),
                "scene_class":
                    str(
                        r.get(
                            "scene_class",
                            "",
                        )
                    ),
                "query": query,
                "annotated_categories":
                    "|".join(
                        sorted(cats)
                    ),
                "negative_query_is_annotated":
                    collision,
            })

        out = pd.DataFrame(rows)

        n_bad = int(
            out[
                "negative_query_is_annotated"
            ].sum()
        )

        print()
        print("=" * 100)
        print(label)
        print("=" * 100)

        print(
            "Negative rows:",
            len(out),
        )

        print(
            "Query appears in annotated "
            "categories:",
            n_bad,
        )

        print(
            "Collision rate:",
            (
                n_bad / len(out)
                if len(out)
                else 0.0
            ),
        )

        bad = out[
            out[
                "negative_query_is_annotated"
            ]
        ].copy()

        if len(bad):

            print()
            print("COLLISIONS:")

            print(
                bad.to_string(
                    index=False
                )
            )

            all_bad.append(
                bad
            )

    if all_bad:

        bad_all = pd.concat(
            all_bad,
            ignore_index=True,
        )

        out_path = (
            ROOT /
            "generated/presence/"
            "semantic_negative_annotation_collisions.csv"
        )

        bad_all.to_csv(
            out_path,
            index=False,
        )

        print()
        print(
            "Saved collisions:",
            out_path,
        )

    print()
    print("=" * 100)
    print("INTERPRETATION")
    print("=" * 100)

    print(
        "Collision > 0 means some constructed "
        "negatives contradict available annotations."
    )

    print(
        "Collision = 0 does NOT prove true visual absence, "
        "because FSC147 annotations may not exhaustively "
        "label every object category visible in the image."
    )

    print()
    print("TEST split was NOT accessed.")


if __name__ == "__main__":
    main()
