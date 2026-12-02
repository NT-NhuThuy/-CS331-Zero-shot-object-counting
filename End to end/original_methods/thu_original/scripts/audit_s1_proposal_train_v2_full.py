#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import json

import numpy as np
import pandas as pd


ROOT = Path.cwd()

D = (
    ROOT
    / "generated/joint_semantic_counting_v1/"
      "s1_proposal_train_v2"
)

OUT = (
    ROOT
    / "outputs/joint_semantic_counting_v1/"
      "s1_proposal_train_v2_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)

summary_files = sorted(
    D.glob(
        "shard_*_summary.json"
    )
)

meta_files = sorted(
    D.glob(
        "shard_*_metadata.csv"
    )
)

hs_files = sorted(
    D.glob(
        "shard_*_hs.npy"
    )
)

print("=" * 100)
print("S1 PROPOSAL TRAIN V2 — FULL AUDIT")
print("=" * 100)

print("summary shards :", len(summary_files))
print("metadata shards:", len(meta_files))
print("HS shards      :", len(hs_files))

if not (
    len(summary_files)
    ==
    len(meta_files)
    ==
    len(hs_files)
    ==
    100
):
    raise RuntimeError(
        "Expected exactly 100 complete shards."
    )


# ============================================================
# AGGREGATES
# ============================================================

summary_totals = Counter()

pair_ranges = []

sampling_reasons = Counter()
semantic_labels = Counter()

present_pair_ids = set()
absent_pair_ids = set()
nonexhaustive_pair_ids = set()

positive_per_pair = Counter()
negative_per_pair = Counter()

positive_scores = []
negative_scores = []

positive_margins = []
negative_margins = []

positive_ious = []
positive_areas = []

native_positive_total = 0
native_positive_pass = 0

instance_positive_total = 0
merged_positive_total = 0
both_positive_total = 0

absent_positive_violations = 0
nonexhaustive_negative_violations = 0

total_stored_rows = 0


# ============================================================
# SHARD-BY-SHARD INTEGRITY
# ============================================================

for shard_idx, (
    summary_path,
    meta_path,
    hs_path,
) in enumerate(
    zip(
        summary_files,
        meta_files,
        hs_files,
    )
):

    summary = json.loads(
        summary_path.read_text()
    )

    start = int(
        summary[
            "pair_start"
        ]
    )

    end = int(
        summary[
            "pair_end_exclusive"
        ]
    )

    pair_ranges.append(
        (
            start,
            end,
        )
    )

    counts = summary[
        "counts"
    ]

    for k, v in counts.items():
        summary_totals[
            k
        ] += int(v)

    # --------------------------------------------
    # Summary-level sanity
    # --------------------------------------------

    pair_count = int(
        summary[
            "pair_count"
        ]
    )

    raw_expected = (
        pair_count
        *
        900
    )

    if int(
        counts[
            "raw_proposals"
        ]
    ) != raw_expected:
        raise RuntimeError(
            f"{summary_path.name}: "
            f"raw proposal count mismatch."
        )

    raw_partition = (
        int(
            counts.get(
                "raw_positive",
                0,
            )
        )
        +
        int(
            counts.get(
                "raw_negative",
                0,
            )
        )
        +
        int(
            counts.get(
                "raw_ignore",
                0,
            )
        )
    )

    if raw_partition != raw_expected:
        raise RuntimeError(
            f"{summary_path.name}: "
            f"P/N/I partition mismatch "
            f"{raw_partition} != {raw_expected}"
        )

    # --------------------------------------------
    # Metadata + HS sanity
    # --------------------------------------------

    meta = pd.read_csv(
        meta_path
    )

    hs = np.load(
        hs_path,
        mmap_mode="r",
    )

    if hs.ndim != 2:
        raise RuntimeError(
            f"{hs_path.name}: HS ndim={hs.ndim}"
        )

    if hs.shape[1] != 256:
        raise RuntimeError(
            f"{hs_path.name}: "
            f"expected HS dim 256, got {hs.shape}"
        )

    if hs.shape[0] != len(meta):
        raise RuntimeError(
            f"{meta_path.name}: "
            f"metadata/HS mismatch "
            f"{len(meta)} != {hs.shape[0]}"
        )

    expected_stored = (
        int(
            counts.get(
                "sampled_positive",
                0,
            )
        )
        +
        int(
            counts.get(
                "sampled_negative",
                0,
            )
        )
    )

    if len(meta) != expected_stored:
        raise RuntimeError(
            f"{meta_path.name}: "
            f"stored count mismatch "
            f"{len(meta)} != {expected_stored}"
        )

    if len(meta):

        embedding_rows = (
            meta[
                "embedding_row"
            ]
            .to_numpy()
        )

        expected_rows = np.arange(
            len(meta)
        )

        if not np.array_equal(
            embedding_rows,
            expected_rows,
        ):
            raise RuntimeError(
                f"{meta_path.name}: "
                "embedding_row alignment failure."
            )

        proposal_indices = (
            meta[
                "proposal_index"
            ]
            .to_numpy()
        )

        if (
            proposal_indices.min() < 0
            or
            proposal_indices.max() >= 900
        ):
            raise RuntimeError(
                f"{meta_path.name}: "
                "proposal_index outside 0..899."
            )

        labels = (
            meta[
                "semantic_label"
            ]
            .astype(int)
        )

        invalid_labels = (
            ~labels.isin(
                [
                    0,
                    1,
                ]
            )
        )

        if invalid_labels.any():
            raise RuntimeError(
                f"{meta_path.name}: "
                "stored label outside {0,1}."
            )

    total_stored_rows += len(
        meta
    )

    # ========================================================
    # DISTRIBUTION STATS
    # ========================================================

    semantic_labels.update(
        meta[
            "semantic_label"
        ]
        .astype(int)
        .value_counts()
        .to_dict()
    )

    sampling_reasons.update(
        meta[
            "sampling_reason"
        ]
        .astype(str)
        .value_counts()
        .to_dict()
    )

    # robust bool parsing
    pair_present = (
        meta[
            "pair_label_present"
        ]
        .astype(int)
    )

    target_nonex = (
        meta[
            "target_nonexhaustive"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    native_pass = (
        meta[
            "native_pass_final"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    pos_instance = (
        meta[
            "positive_by_instance_iou"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    pos_merged = (
        meta[
            "positive_by_merged_cluster"
        ]
        .astype(str)
        .str.lower()
        .eq("true")
    )

    labels = (
        meta[
            "semantic_label"
        ]
        .astype(int)
    )

    pos_mask = (
        labels == 1
    )

    neg_mask = (
        labels == 0
    )

    absent_positive_violations += int(
        (
            pos_mask
            &
            (pair_present == 0)
        ).sum()
    )

    nonexhaustive_negative_violations += int(
        (
            neg_mask
            &
            target_nonex
            &
            (pair_present == 1)
        ).sum()
    )

    # --------------------------------------------
    # Pair inventories
    # --------------------------------------------

    pair_info = (
        meta[
            [
                "pair_index",
                "pair_label_present",
                "target_nonexhaustive",
            ]
        ]
        .drop_duplicates(
            "pair_index"
        )
    )

    for r in pair_info.itertuples(
        index=False
    ):

        pid = int(
            r.pair_index
        )

        if int(
            r.pair_label_present
        ) == 1:
            present_pair_ids.add(
                pid
            )
        else:
            absent_pair_ids.add(
                pid
            )

        if str(
            r.target_nonexhaustive
        ).lower() == "true":
            nonexhaustive_pair_ids.add(
                pid
            )

    # --------------------------------------------
    # Stored P/N per pair
    # --------------------------------------------

    pos_counts = (
        meta.loc[
            pos_mask
        ]
        .groupby(
            "pair_index"
        )
        .size()
    )

    neg_counts = (
        meta.loc[
            neg_mask
        ]
        .groupby(
            "pair_index"
        )
        .size()
    )

    for pid, n in (
        pos_counts.items()
    ):
        positive_per_pair[
            int(pid)
        ] += int(n)

    for pid, n in (
        neg_counts.items()
    ):
        negative_per_pair[
            int(pid)
        ] += int(n)

    # --------------------------------------------
    # Score distributions
    # --------------------------------------------

    if pos_mask.any():

        positive_scores.append(
            meta.loc[
                pos_mask,
                "pos_official_score",
            ].to_numpy(
                dtype=np.float32
            )
        )

        positive_margins.append(
            meta.loc[
                pos_mask,
                "semantic_margin_official",
            ].to_numpy(
                dtype=np.float32
            )
        )

        positive_ious.append(
            meta.loc[
                pos_mask,
                "gt_max_iou",
            ].to_numpy(
                dtype=np.float32
            )
        )

        positive_areas.append(
            (
                meta.loc[
                    pos_mask,
                    "w",
                ].to_numpy(
                    dtype=np.float32
                )
                *
                meta.loc[
                    pos_mask,
                    "h",
                ].to_numpy(
                    dtype=np.float32
                )
            )
        )

    if neg_mask.any():

        negative_scores.append(
            meta.loc[
                neg_mask,
                "pos_official_score",
            ].to_numpy(
                dtype=np.float32
            )
        )

        negative_margins.append(
            meta.loc[
                neg_mask,
                "semantic_margin_official",
            ].to_numpy(
                dtype=np.float32
            )
        )

    native_positive_total += int(
        pos_mask.sum()
    )

    native_positive_pass += int(
        (
            pos_mask
            &
            native_pass
        ).sum()
    )

    instance_positive_total += int(
        (
            pos_mask
            &
            pos_instance
        ).sum()
    )

    merged_positive_total += int(
        (
            pos_mask
            &
            pos_merged
        ).sum()
    )

    both_positive_total += int(
        (
            pos_mask
            &
            pos_instance
            &
            pos_merged
        ).sum()
    )

    if (
        (shard_idx + 1) % 10 == 0
        or
        shard_idx + 1 == 100
    ):
        print(
            f"[{shard_idx + 1}/100] "
            f"{meta_path.name} | "
            f"stored={len(meta)}"
        )


# ============================================================
# PAIR RANGE CONTINUITY
# ============================================================

pair_ranges = sorted(
    pair_ranges
)

expected_start = 0

for start, end in pair_ranges:

    if start != expected_start:
        raise RuntimeError(
            "Pair range gap/overlap: "
            f"expected start {expected_start}, "
            f"got {start}"
        )

    expected_start = end

if expected_start != 20000:
    raise RuntimeError(
        f"Final pair end is {expected_start}, "
        "expected 20000."
    )


# ============================================================
# CONCAT NUMERIC DISTRIBUTIONS
# ============================================================

def concat_or_empty(xs):

    if not xs:
        return np.empty(
            0,
            dtype=np.float32,
        )

    return np.concatenate(
        xs
    )


pos_score = concat_or_empty(
    positive_scores
)

neg_score = concat_or_empty(
    negative_scores
)

pos_margin = concat_or_empty(
    positive_margins
)

neg_margin = concat_or_empty(
    negative_margins
)

pos_iou = concat_or_empty(
    positive_ious
)

pos_area = concat_or_empty(
    positive_areas
)


def quantiles(
    x,
):

    if len(x) == 0:
        return {}

    qs = [
        0.00,
        0.01,
        0.05,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.95,
        0.99,
        1.00,
    ]

    vals = np.quantile(
        x,
        qs,
    )

    return {
        f"{q:.2f}":
            float(v)

        for q, v in zip(
            qs,
            vals,
        )
    }


# ============================================================
# PAIR-LEVEL STATS
# ============================================================

present_pos_counts = np.asarray(
    [
        positive_per_pair.get(
            pid,
            0,
        )
        for pid in sorted(
            present_pair_ids
        )
    ],
    dtype=np.int64,
)

absent_pos_counts = np.asarray(
    [
        positive_per_pair.get(
            pid,
            0,
        )
        for pid in sorted(
            absent_pair_ids
        )
    ],
    dtype=np.int64,
)

present_neg_counts = np.asarray(
    [
        negative_per_pair.get(
            pid,
            0,
        )
        for pid in sorted(
            present_pair_ids
        )
    ],
    dtype=np.int64,
)

absent_neg_counts = np.asarray(
    [
        negative_per_pair.get(
            pid,
            0,
        )
        for pid in sorted(
            absent_pair_ids
        )
    ],
    dtype=np.int64,
)


def basic_stats(
    x,
):

    if len(x) == 0:
        return {}

    return {
        "n":
            int(len(x)),

        "min":
            int(x.min()),

        "mean":
            float(x.mean()),

        "median":
            float(
                np.median(x)
            ),

        "p90":
            float(
                np.quantile(
                    x,
                    0.90,
                )
            ),

        "p95":
            float(
                np.quantile(
                    x,
                    0.95,
                )
            ),

        "p99":
            float(
                np.quantile(
                    x,
                    0.99,
                )
            ),

        "max":
            int(x.max()),
    }


# ============================================================
# FINAL SUMMARY
# ============================================================

audit = {
    "shards": {
        "summary":
            len(summary_files),

        "metadata":
            len(meta_files),

        "hs":
            len(hs_files),
    },

    "pair_range_complete":
        True,

    "expected_total_pairs":
        20000,

    "present_pairs_seen":
        len(
            present_pair_ids
        ),

    "absent_pairs_seen":
        len(
            absent_pair_ids
        ),

    "nonexhaustive_present_pairs_seen":
        len(
            nonexhaustive_pair_ids
        ),

    "summary_totals":
        {
            k:
                int(v)
            for k, v in sorted(
                summary_totals.items()
            )
        },

    "total_stored_rows":
        int(
            total_stored_rows
        ),

    "semantic_labels":
        {
            str(k):
                int(v)
            for k, v in sorted(
                semantic_labels.items()
            )
        },

    "sampling_reasons":
        {
            str(k):
                int(v)
            for k, v in sorted(
                sampling_reasons.items()
            )
        },

    "violations": {
        "absent_positive":
            int(
                absent_positive_violations
            ),

        "nonexhaustive_negative":
            int(
                nonexhaustive_negative_violations
            ),
    },

    "positive_sources": {
        "instance_iou":
            int(
                instance_positive_total
            ),

        "merged_cluster":
            int(
                merged_positive_total
            ),

        "both":
            int(
                both_positive_total
            ),

        "unique_positive":
            int(
                native_positive_total
            ),
    },

    "native_pass_among_stored_positives": {
        "pass":
            int(
                native_positive_pass
            ),

        "total":
            int(
                native_positive_total
            ),

        "rate":
            float(
                native_positive_pass
                /
                max(
                    native_positive_total,
                    1,
                )
            ),
    },

    "stored_positive_per_present_pair":
        basic_stats(
            present_pos_counts
        ),

    "stored_negative_per_present_pair":
        basic_stats(
            present_neg_counts
        ),

    "stored_negative_per_absent_pair":
        basic_stats(
            absent_neg_counts
        ),

    "stored_positive_per_absent_pair":
        basic_stats(
            absent_pos_counts
        ),

    "positive_score_quantiles":
        quantiles(
            pos_score
        ),

    "negative_score_quantiles":
        quantiles(
            neg_score
        ),

    "positive_margin_quantiles":
        quantiles(
            pos_margin
        ),

    "negative_margin_quantiles":
        quantiles(
            neg_margin
        ),

    "positive_iou_quantiles":
        quantiles(
            pos_iou
        ),

    "positive_area_quantiles":
        quantiles(
            pos_area
        ),

    "semantic_test_accessed":
        False,
}


# ============================================================
# CRITICAL ASSERTIONS
# ============================================================

if (
    summary_totals[
        "pairs"
    ]
    !=
    20000
):
    raise RuntimeError(
        "Expected 20000 total pairs."
    )

if (
    summary_totals[
        "raw_proposals"
    ]
    !=
    18_000_000
):
    raise RuntimeError(
        "Expected exactly 18,000,000 "
        "raw proposals."
    )

if absent_positive_violations != 0:

    raise RuntimeError(
        "FOUND POSITIVE PROPOSALS "
        "IN VERIFIED-ABSENT PAIRS."
    )

if (
    nonexhaustive_negative_violations
    !=
    0
):

    raise RuntimeError(
        "FOUND NEGATIVE PROPOSALS "
        "IN NON-EXHAUSTIVE PRESENT PAIRS."
    )


# ============================================================
# SAVE + PRINT
# ============================================================

out_path = (
    OUT
    / "s1_proposal_train_v2_full_audit.json"
)

out_path.write_text(
    json.dumps(
        audit,
        indent=2,
    )
    +
    "\n"
)

print()
print("=" * 100)
print("FULL AUDIT SUMMARY")
print("=" * 100)

print(
    "pairs:",
    summary_totals[
        "pairs"
    ],
)

print(
    "raw proposals:",
    summary_totals[
        "raw_proposals"
    ],
)

print(
    "raw positive:",
    summary_totals[
        "raw_positive"
    ],
)

print(
    "raw negative:",
    summary_totals[
        "raw_negative"
    ],
)

print(
    "raw ignore:",
    summary_totals[
        "raw_ignore"
    ],
)

print()
print(
    "sampled positive:",
    summary_totals[
        "sampled_positive"
    ],
)

print(
    "sampled negative:",
    summary_totals[
        "sampled_negative"
    ],
)

print(
    "stored rows:",
    total_stored_rows,
)

print()
print(
    "present pairs:",
    len(
        present_pair_ids
    ),
)

print(
    "absent pairs:",
    len(
        absent_pair_ids
    ),
)

print(
    "non-exhaustive present pairs:",
    len(
        nonexhaustive_pair_ids
    ),
)

print()
print(
    "absent-positive violations:",
    absent_positive_violations,
)

print(
    "nonexhaustive-negative violations:",
    nonexhaustive_negative_violations,
)

print()
print(
    "positive source — instance IoU:",
    instance_positive_total,
)

print(
    "positive source — merged cluster:",
    merged_positive_total,
)

print(
    "positive source — both:",
    both_positive_total,
)

print()
print(
    "native pass among positives:",
    f"{native_positive_pass}/"
    f"{native_positive_total}",
    "=",
    (
        native_positive_pass
        /
        max(
            native_positive_total,
            1,
        )
    ),
)

print()
print(
    "positive/present pair:",
    basic_stats(
        present_pos_counts
    ),
)

print(
    "negative/absent pair:",
    basic_stats(
        absent_neg_counts
    ),
)

print()
print(
    "positive score quantiles:"
)

for k, v in (
    quantiles(
        pos_score
    )
    .items()
):
    print(
        f"  q={k}: {v:.6f}"
    )

print()
print(
    "positive IoU quantiles:"
)

for k, v in (
    quantiles(
        pos_iou
    )
    .items()
):
    print(
        f"  q={k}: {v:.6f}"
    )

print()
print(
    "positive area quantiles:"
)

for k, v in (
    quantiles(
        pos_area
    )
    .items()
):
    print(
        f"  q={k}: {v:.6f}"
    )

print()
print(
    "AUDIT PASSED"
)

print(
    "Saved:",
    out_path,
)
