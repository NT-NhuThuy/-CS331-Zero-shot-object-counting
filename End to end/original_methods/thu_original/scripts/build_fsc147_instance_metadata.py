#!/usr/bin/env python3

import os
import json
import pandas as pd


SPLIT_FILE = (
    "data/fscd147/"
    "Train_Test_Val_FSC_147.json"
)

CLASS_FILE = (
    "data/fscd147/"
    "ImageClasses_FSC147.txt"
)

ANNOTATION = (
    "data/fscd147/FSC147_384_V2/"
    "annotations/annotation_FSC147_384.json"
)

IMAGE_ROOT = (
    "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)

OUT_DIR = (
    "generated/fsc147_instance_reasoning"
)


def norm(x):
    x = os.path.basename(
        str(x)
    )

    if not x.lower().endswith(
        ".jpg"
    ):
        x += ".jpg"

    return x


def load_classes():

    mapping = {}

    with open(
        CLASS_FILE
    ) as f:

        for line in f:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            file_name = norm(
                parts[0]
            )

            query = " ".join(
                parts[1:]
            ).strip()

            mapping[
                file_name
            ] = query

    return mapping


def main():

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    with open(
        SPLIT_FILE
    ) as f:

        split_data = json.load(f)

    with open(
        ANNOTATION
    ) as f:

        annotations = json.load(f)

    class_map = (
        load_classes()
    )

    all_rows = []

    expected = {
        "train": 3659,
        "val": 1286,
        "test": 1190,
    }

    print("=" * 100)
    print(
        "BUILD FSC147 INSTANCE-REASONING METADATA"
    )
    print("=" * 100)

    for split_name in [
        "train",
        "val",
        "test",
    ]:

        names = sorted(
            {
                norm(x)
                for x in split_data[
                    split_name
                ]
            }
        )

        assert (
            len(names)
            ==
            expected[
                split_name
            ]
        )

        rows = []

        for file_name in names:

            if file_name not in annotations:

                raise RuntimeError(
                    f"Missing annotation: "
                    f"{file_name}"
                )

            if file_name not in class_map:

                raise RuntimeError(
                    f"Missing class: "
                    f"{file_name}"
                )

            image_path = os.path.join(
                IMAGE_ROOT,
                file_name,
            )

            if not os.path.exists(
                image_path
            ):

                raise RuntimeError(
                    f"Missing image: "
                    f"{image_path}"
                )

            ann = annotations[
                file_name
            ]

            gt_count = len(
                ann["points"]
            )

            num_exemplars = len(
                ann[
                    "box_examples_coordinates"
                ]
            )

            row = {
                "split":
                    split_name,

                "file_name":
                    file_name,

                "query":
                    class_map[
                        file_name
                    ],

                "gt_count":
                    gt_count,

                "num_exemplars":
                    num_exemplars,

                "image_path":
                    image_path,
            }

            rows.append(
                row
            )

            all_rows.append(
                row
            )

        df = pd.DataFrame(
            rows
        )

        out_path = os.path.join(
            OUT_DIR,
            f"{split_name}.csv",
        )

        df.to_csv(
            out_path,
            index=False,
        )

        print()
        print(
            split_name.upper(),
            "images:",
            len(df),
        )

        print(
            "unique classes:",
            df["query"].nunique(),
        )

        print(
            "GT count mean:",
            round(
                df[
                    "gt_count"
                ].mean(),
                3,
            ),
        )

        print(
            "GT count median:",
            float(
                df[
                    "gt_count"
                ].median()
            ),
        )

        print(
            "GT count max:",
            int(
                df[
                    "gt_count"
                ].max()
            ),
        )

        print(
            "saved:",
            out_path,
        )

    # --------------------------------------------------
    # Full metadata
    # --------------------------------------------------

    full = pd.DataFrame(
        all_rows
    )

    full_path = os.path.join(
        OUT_DIR,
        "all_official.csv",
    )

    full.to_csv(
        full_path,
        index=False,
    )

    # --------------------------------------------------
    # Verify class-disjoint protocol
    # --------------------------------------------------

    train_cls = set(
        full.loc[
            full["split"] == "train",
            "query",
        ]
    )

    val_cls = set(
        full.loc[
            full["split"] == "val",
            "query",
        ]
    )

    test_cls = set(
        full.loc[
            full["split"] == "test",
            "query",
        ]
    )

    print()
    print("=" * 100)
    print(
        "CLASS-DISJOINT CHECK"
    )
    print("=" * 100)

    print(
        "train classes:",
        len(train_cls),
    )

    print(
        "val classes:",
        len(val_cls),
    )

    print(
        "test classes:",
        len(test_cls),
    )

    print(
        "train ∩ val:",
        len(
            train_cls & val_cls
        ),
    )

    print(
        "train ∩ test:",
        len(
            train_cls & test_cls
        ),
    )

    print(
        "val ∩ test:",
        len(
            val_cls & test_cls
        ),
    )

    assert not (
        train_cls & val_cls
    )

    assert not (
        train_cls & test_cls
    )

    assert not (
        val_cls & test_cls
    )

    print()
    print(
        "Total official images:",
        len(full),
    )

    print(
        "Metadata protocol is clean."
    )


if __name__ == "__main__":
    main()
