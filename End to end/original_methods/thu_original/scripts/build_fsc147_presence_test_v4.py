#!/usr/bin/env python3

import hashlib
import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(".").resolve()

POSITIVE_META = (
    ROOT /
    "generated/fsc147_instance_reasoning/test.csv"
)

ABSENT_META = (
    ROOT /
    "data/presence_annotations/"
    "FSC147_Presence_verified_absent_111.csv"
)

OUT = (
    ROOT /
    "generated/fsc147_presence_v4"
)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def norm(x):
    return " ".join(
        str(x)
        .strip()
        .lower()
        .split()
    )


def slug(x):
    x = norm(x)
    x = re.sub(
        r"[^a-z0-9]+",
        "_",
        x,
    )
    return x.strip("_")


def main():

    if not POSITIVE_META.exists():
        raise FileNotFoundError(
            POSITIVE_META
        )

    if not ABSENT_META.exists():
        raise FileNotFoundError(
            ABSENT_META
        )

    pos = pd.read_csv(
        POSITIVE_META
    )

    neg = pd.read_csv(
        ABSENT_META
    )

    # ========================================================
    # POSITIVE CONTRACT
    # ========================================================

    required_pos = {
        "file_name",
        "query",
        "gt_count",
        "num_exemplars",
        "image_path",
    }

    missing = (
        required_pos
        -
        set(pos.columns)
    )

    if missing:
        raise RuntimeError(
            "Positive TEST metadata "
            f"missing: {sorted(missing)}"
        )

    if len(pos) != 1190:
        raise RuntimeError(
            f"Expected 1190 TEST positives, "
            f"got {len(pos)}"
        )

    if pos["file_name"].duplicated().any():
        raise RuntimeError(
            "Original FSC147 TEST should "
            "contain one row per image."
        )

    # ========================================================
    # ABSENT CONTRACT
    # ========================================================

    required_neg = {
        "pair_id",
        "image_name",
        "source_class",
        "query_target",
        "presence_label",
        "count_target",
        "countgdpp_pred",
        "t2icount_pred",
        "source_gt_count",
        "origin_batch",
        "assistant_self_check",
        "final_decision",
        "benchmark_inclusion",
    }

    missing = (
        required_neg
        -
        set(neg.columns)
    )

    if missing:
        raise RuntimeError(
            "Absent annotation file "
            f"missing: {sorted(missing)}"
        )

    if len(neg) != 111:
        raise RuntimeError(
            f"Expected 111 verified absent "
            f"pairs, got {len(neg)}"
        )

    if not (
        neg["presence_label"]
        .astype(int)
        ==
        0
    ).all():
        raise RuntimeError(
            "Every verified absent pair "
            "must have presence_label=0."
        )

    if not (
        neg["count_target"]
        .astype(float)
        ==
        0
    ).all():
        raise RuntimeError(
            "Every verified absent pair "
            "must have count_target=0."
        )

    if not (
        neg["final_decision"]
        .astype(str)
        ==
        "KEEP_NEGATIVE"
    ).all():
        raise RuntimeError(
            "Found non-KEEP_NEGATIVE "
            "inside verified absent set."
        )

    if not (
        neg["benchmark_inclusion"]
        .astype(str)
        ==
        "YES"
    ).all():
        raise RuntimeError(
            "Found non-benchmark row "
            "inside verified absent set."
        )

    if neg["pair_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate absent pair_id."
        )

    key = (
        neg["image_name"].astype(str)
        +
        "||"
        +
        neg["query_target"].map(norm)
    )

    if key.duplicated().any():
        raise RuntimeError(
            "Duplicate image-query pair "
            "inside absent set."
        )

    # ========================================================
    # IMAGE / SOURCE ALIGNMENT
    # ========================================================

    pos_by_image = (
        pos.set_index(
            "file_name",
            drop=False,
        )
    )

    unknown_images = sorted(
        set(
            neg["image_name"]
            .astype(str)
        )
        -
        set(
            pos["file_name"]
            .astype(str)
        )
    )

    if unknown_images:
        raise RuntimeError(
            "Absent annotations reference "
            "images outside official TEST: "
            f"{unknown_images[:10]}"
        )

    bad_source = []

    bad_gt_count = []

    for _, row in neg.iterrows():

        file_name = str(
            row["image_name"]
        )

        src = pos_by_image.loc[
            file_name
        ]

        expected_class = norm(
            src["query"]
        )

        annotated_class = norm(
            row["source_class"]
        )

        if (
            expected_class
            !=
            annotated_class
        ):
            bad_source.append(
                (
                    file_name,
                    expected_class,
                    annotated_class,
                )
            )

        if (
            int(
                row["source_gt_count"]
            )
            !=
            int(
                src["gt_count"]
            )
        ):
            bad_gt_count.append(
                (
                    file_name,
                    int(
                        src["gt_count"]
                    ),
                    int(
                        row[
                            "source_gt_count"
                        ]
                    ),
                )
            )

        if (
            norm(
                row["query_target"]
            )
            ==
            expected_class
        ):
            raise RuntimeError(
                f"{file_name}: absent query "
                "equals positive FSC147 query."
            )

    if bad_source:
        raise RuntimeError(
            "Source class mismatch: "
            f"{bad_source[:10]}"
        )

    if bad_gt_count:
        raise RuntimeError(
            "Source GT mismatch: "
            f"{bad_gt_count[:10]}"
        )

    # ========================================================
    # BUILD POSITIVE PAIRS
    # ========================================================

    positive_rows = []

    for _, row in pos.iterrows():

        file_name = str(
            row["file_name"]
        )

        query = norm(
            row["query"]
        )

        positive_rows.append(
            {
                "pair_id":
                    (
                        f"POS__"
                        f"{Path(file_name).stem}__"
                        f"{slug(query)}"
                    ),

                "split":
                    "test",

                "file_name":
                    file_name,

                "image_path":
                    str(
                        row["image_path"]
                    ),

                "source_class":
                    query,

                "query":
                    query,

                "pair_type":
                    "VERIFIED_PRESENT_FSC147",

                "presence_label":
                    1,

                "count_target":
                    int(
                        row["gt_count"]
                    ),

                "num_exemplars":
                    int(
                        row["num_exemplars"]
                    ),

                "subset":
                    "PRESENT_STANDARD",

                "annotation_source":
                    "FSC147_GT",

                "benchmark_inclusion":
                    "YES",

                "countgdpp_pred":
                    None,

                "t2icount_pred":
                    None,
            }
        )

    positive = pd.DataFrame(
        positive_rows
    )

    # ========================================================
    # BUILD VERIFIED ABSENT PAIRS
    # ========================================================

    absent_rows = []

    for _, row in neg.iterrows():

        file_name = str(
            row["image_name"]
        )

        src = pos_by_image.loc[
            file_name
        ]

        absent_rows.append(
            {
                "pair_id":
                    str(
                        row["pair_id"]
                    ),

                "split":
                    "test",

                "file_name":
                    file_name,

                "image_path":
                    str(
                        src["image_path"]
                    ),

                "source_class":
                    norm(
                        row["source_class"]
                    ),

                "query":
                    norm(
                        row["query_target"]
                    ),

                "pair_type":
                    "VERIFIED_ABSENT_HARD_NEGATIVE",

                "presence_label":
                    0,

                "count_target":
                    0,

                # No true in-image exemplar
                # exists for an absent target.
                "num_exemplars":
                    0,

                "subset":
                    "HARD_NEGATIVE_CHALLENGE",

                "annotation_source":
                    (
                        "MANUAL_AUDIT_"
                        +
                        str(
                            row["origin_batch"]
                        )
                    ),

                "benchmark_inclusion":
                    "YES",

                "countgdpp_pred":
                    float(
                        row["countgdpp_pred"]
                    ),

                "t2icount_pred":
                    float(
                        row["t2icount_pred"]
                    ),
            }
        )

    absent = pd.DataFrame(
        absent_rows
    )

    # ========================================================
    # FINAL PAIRS
    # ========================================================

    combined = pd.concat(
        [
            positive,
            absent,
        ],
        ignore_index=True,
    )

    if len(combined) != 1301:
        raise RuntimeError(
            f"Expected 1301 total pairs, "
            f"got {len(combined)}"
        )

    if (
        combined["pair_id"]
        .duplicated()
        .any()
    ):
        raise RuntimeError(
            "Duplicate pair_id "
            "after merge."
        )

    pair_key = (
        combined[
            "file_name"
        ].astype(str)
        +
        "||"
        +
        combined[
            "query"
        ].map(norm)
    )

    if pair_key.duplicated().any():

        duplicate_rows = (
            combined.loc[
                pair_key.duplicated(
                    keep=False
                ),
                [
                    "file_name",
                    "query",
                    "pair_type",
                ],
            ]
            .sort_values(
                [
                    "file_name",
                    "query",
                ]
            )
        )

        raise RuntimeError(
            "Duplicate image-query pair:\n"
            +
            duplicate_rows
            .head(20)
            .to_string(
                index=False
            )
        )

    # ========================================================
    # SAVE
    # ========================================================

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    positive_path = (
        OUT /
        "verified_present_1190.csv"
    )

    absent_path = (
        OUT /
        "verified_absent_hard_111.csv"
    )

    combined_path = (
        OUT /
        "test_pairs_1301.csv"
    )

    positive.to_csv(
        positive_path,
        index=False,
    )

    absent.to_csv(
        absent_path,
        index=False,
    )

    combined.to_csv(
        combined_path,
        index=False,
    )

    summary = {
        "dataset":
            "FSC147-Presence-v4",

        "split":
            "test",

        "positive_pairs":
            int(
                len(positive)
            ),

        "verified_absent_pairs":
            int(
                len(absent)
            ),

        "total_pairs":
            int(
                len(combined)
            ),

        "unique_images":
            int(
                combined[
                    "file_name"
                ].nunique()
            ),

        "positive_source_classes":
            int(
                positive[
                    "source_class"
                ].nunique()
            ),

        "absent_source_classes":
            int(
                absent[
                    "source_class"
                ].nunique()
            ),

        "absent_query_targets":
            int(
                absent[
                    "query"
                ].nunique()
            ),

        "absent_subset":
            "HARD_NEGATIVE_CHALLENGE",

        "important_metric_note":
            (
                "The verified absent set was "
                "hard-mined using model errors. "
                "Do not interpret its false-positive "
                "rate as an unbiased estimate over "
                "random absent queries."
            ),

        "official_test_used_for_training":
            False,

        "original_fsc147_test_modified":
            False,
    }

    (
        OUT /
        "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    manifest = {
        "positive_metadata_path":
            str(
                POSITIVE_META
            ),

        "positive_metadata_sha256":
            sha256(
                POSITIVE_META
            ),

        "absent_annotation_path":
            str(
                ABSENT_META
            ),

        "absent_annotation_sha256":
            sha256(
                ABSENT_META
            ),

        "outputs": {
            "positive":
                str(
                    positive_path
                ),

            "absent":
                str(
                    absent_path
                ),

            "combined":
                str(
                    combined_path
                ),
        },

        "policy": {
            "original_test_metadata_untouched":
                True,

            "presence_test_is_evaluation_only":
                True,

            "train_or_threshold_tuning_allowed":
                False,
        },
    }

    (
        OUT /
        "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        )
    )

    print("=" * 100)
    print("FSC147 PRESENCE V4 — TEST EXTENSION")
    print("=" * 100)

    print(
        "Present pairs :",
        len(positive),
    )

    print(
        "Absent pairs  :",
        len(absent),
    )

    print(
        "Total pairs   :",
        len(combined),
    )

    print(
        "Images        :",
        combined[
            "file_name"
        ].nunique(),
    )

    print(
        "Absent source classes:",
        absent[
            "source_class"
        ].nunique(),
    )

    print(
        "Absent query targets :",
        absent[
            "query"
        ].nunique(),
    )

    print()
    print(
        "Original FSC147 TEST metadata "
        "was NOT modified."
    )

    print()
    print("Saved:")
    print(positive_path)
    print(absent_path)
    print(combined_path)
    print(OUT / "summary.json")
    print(OUT / "manifest.json")


if __name__ == "__main__":
    main()
