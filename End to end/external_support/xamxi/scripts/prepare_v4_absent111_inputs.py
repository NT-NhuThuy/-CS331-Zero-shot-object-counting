#!/usr/bin/env python3

from pathlib import Path
import copy
import json

import pandas as pd


ROOT = Path(".").resolve()

TEST_META = (
    ROOT /
    "generated/fsc147_instance_reasoning/"
    "test.csv"
)

ABSENT = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "verified_absent_hard_111.csv"
)

ANNOTATION = (
    ROOT /
    "data/fscd147/FSC147_384_V2/"
    "annotations/annotation_FSC147_384.json"
)

META_OUT_DIR = (
    ROOT /
    "generated/fsc147_instance_reasoning_absent111"
)

META_OUT = (
    META_OUT_DIR /
    "val.csv"
)

ANN_OUT = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "annotation_absent111_empty.json"
)


def main():

    test = pd.read_csv(TEST_META)
    neg = pd.read_csv(ABSENT)

    assert len(test) == 1190
    assert test["file_name"].nunique() == 1190

    assert len(neg) == 111
    assert neg["pair_id"].nunique() == 111
    assert (neg["presence_label"] == 0).all()
    assert (neg["count_target"] == 0).all()

    base = (
        test.set_index(
            "file_name",
            drop=False,
        )
    )

    rows = []

    for _, r in neg.iterrows():

        file_name = str(
            r["file_name"]
        )

        if file_name not in base.index:
            raise RuntimeError(
                f"{file_name} not in official FSC147 TEST metadata"
            )

        b = (
            base.loc[file_name]
            .copy()
        )

        # Official TEST has one row/image.
        if isinstance(
            b,
            pd.DataFrame,
        ):
            raise RuntimeError(
                f"Duplicate base metadata for {file_name}"
            )

        d = b.to_dict()

        # ----------------------------------------------------
        # Keep image/source metadata from official TEST,
        # but replace the actual queried target.
        # ----------------------------------------------------

        d["split"] = "val"
        d["query"] = str(
            r["query"]
        )

        if "gt_count" in d:
            d["gt_count"] = 0

        # Extra provenance fields. Existing extractor may
        # simply carry/ignore these; either is fine.
        d["pair_id"] = str(
            r["pair_id"]
        )

        d["source_class"] = str(
            r["source_class"]
        )

        d["presence_label"] = 0
        d["count_target"] = 0

        rows.append(d)

    out = pd.DataFrame(rows)

    assert len(out) == 111
    assert out["pair_id"].nunique() == 111

    META_OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    out.to_csv(
        META_OUT,
        index=False,
    )

    # ========================================================
    # EMPTY TARGET ANNOTATION
    #
    # Critical:
    # query target is human-verified absent.
    # Therefore:
    #   - no target GT points
    #   - no visual exemplar boxes
    # ========================================================

    with ANNOTATION.open(
        "r",
        encoding="utf-8",
    ) as f:
        ann = json.load(f)

    ann_empty = {}

    for file_name in sorted(
        neg["file_name"]
        .astype(str)
        .unique()
    ):

        if file_name not in ann:
            raise RuntimeError(
                f"Missing annotation for {file_name}"
            )

        item = copy.deepcopy(
            ann[file_name]
        )

        item["points"] = []

        if (
            "box_examples_coordinates"
            in item
        ):
            item[
                "box_examples_coordinates"
            ] = []

        if (
            "box_examples_path"
            in item
        ):
            item[
                "box_examples_path"
            ] = []

        ann_empty[
            file_name
        ] = item

    ANN_OUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    ANN_OUT.write_text(
        json.dumps(
            ann_empty,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("=" * 100)
    print("V4 ABSENT111 INPUT PREPARATION")
    print("=" * 100)

    print(
        "Pairs:",
        len(out),
    )

    print(
        "Unique images:",
        out["file_name"].nunique(),
    )

    print(
        "Unique target queries:",
        out["query"].nunique(),
    )

    print(
        "Metadata:",
        META_OUT,
    )

    print(
        "Empty annotation:",
        ANN_OUT,
    )

    print()
    print(
        "All target GT points      : EMPTY"
    )

    print(
        "All target visual exemplars: EMPTY"
    )

    print()
    print(
        "PREPARE ABSENT111: PASS"
    )


if __name__ == "__main__":
    main()
