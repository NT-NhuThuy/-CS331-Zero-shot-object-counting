#!/usr/bin/env python3

import os
import glob
import json
import math

import numpy as np
import pandas as pd


BASE = (
    "outputs/fsc147_instance_reasoning_features/"
    "val/threshold_023"
)

ANNOTATION = (
    "data/fscd147/FSC147_384_V2/"
    "annotations/annotation_FSC147_384.json"
)

OUT_DIR = (
    "outputs/fsc147_instance_reasoning_oracle"
)


# ============================================================
# LOAD VAL PROPOSALS
# ============================================================

def load_val():

    files = sorted(
        glob.glob(
            BASE + "/shard_*_metadata.csv"
        )
    )

    if not files:
        raise RuntimeError(
            "No VAL metadata shards found."
        )

    df = pd.concat(
        [
            pd.read_csv(x)
            for x in files
        ],
        ignore_index=True,
    )

    return df


# ============================================================
# POINTS INSIDE BOX
# ============================================================

def gt_inside_box(
    box,
    points,
):

    if len(points) == 0:
        return set()

    pts = np.asarray(
        points,
        dtype=np.float32,
    )

    x0 = float(box["x0"])
    y0 = float(box["y0"])
    x1 = float(box["x1"])
    y1 = float(box["y1"])

    mask = (
        (pts[:, 0] >= x0)
        &
        (pts[:, 0] <= x1)
        &
        (pts[:, 1] >= y0)
        &
        (pts[:, 1] <= y1)
    )

    return set(
        np.where(mask)[0]
        .astype(int)
        .tolist()
    )


# ============================================================
# METRICS
# ============================================================

def compute_metrics(
    name,
    gt,
    pred,
):

    gt = np.asarray(
        gt,
        dtype=np.float64,
    )

    pred = np.asarray(
        pred,
        dtype=np.float64,
    )

    err = (
        pred - gt
    )

    abs_err = np.abs(
        err
    )

    return {
        "method":
            name,

        "MAE":
            float(
                abs_err.mean()
            ),

        "RMSE":
            float(
                np.sqrt(
                    np.mean(
                        err ** 2
                    )
                )
            ),

        "Exact":
            int(
                np.sum(
                    abs_err == 0
                )
            ),

        "Within1":
            int(
                np.sum(
                    abs_err <= 1
                )
            ),

        "MeanSignedError":
            float(
                err.mean()
            ),

        "TotalPred":
            int(
                pred.sum()
            ),

        "TotalGT":
            int(
                gt.sum()
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "OFFICIAL VAL — ORACLE INSTANCE RESOLUTION"
    )
    print("=" * 100)

    df = load_val()

    with open(
        ANNOTATION
    ) as f:
        annotations = json.load(f)

    print(
        "Rows:",
        len(df)
    )

    print(
        "Images:",
        df["file_name"].nunique()
    )

    print(
        "Classes:",
        df["query"].nunique()
    )

    rows = []

    # ========================================================
    # IMAGE LOOP
    # ========================================================

    for file_name, g in df.groupby(
        "file_name",
        sort=False,
    ):

        g = g.reset_index(
            drop=True
        )

        points = (
            annotations[
                file_name
            ]["points"]
        )

        gt_count = len(
            points
        )

        # ----------------------------------------------------
        # Native retained-query count in THIS extraction
        # ----------------------------------------------------

        baseline = len(g)

        n_atomic = int(
            (
                g["instance_label"]
                ==
                "ATOMIC"
            ).sum()
        )

        n_duplicate = int(
            (
                g["instance_label"]
                ==
                "DUPLICATE"
            ).sum()
        )

        n_merged = int(
            (
                g["instance_label"]
                ==
                "MERGED"
            ).sum()
        )

        n_ambiguous = int(
            (
                g["instance_label"]
                ==
                "AMBIGUOUS"
            ).sum()
        )

        # ----------------------------------------------------
        # Oracle 1:
        # Perfect duplicate suppression only
        # ----------------------------------------------------

        pred_remove_duplicate = (
            baseline
            -
            n_duplicate
        )

        # ----------------------------------------------------
        # Point-derived diagnostic:
        # remove boxes containing zero GT points
        #
        # NOTE:
        # AMBIGUOUS != semantic false positive.
        # This is diagnostic only.
        # ----------------------------------------------------

        pred_remove_ambiguous = (
            baseline
            -
            n_ambiguous
        )

        pred_remove_dup_amb = (
            baseline
            -
            n_duplicate
            -
            n_ambiguous
        )

        # ----------------------------------------------------
        # Find GT instances covered by proposals.
        # ----------------------------------------------------

        covered_any = set()

        covered_atomic = set()

        covered_merged = set()

        for _, r in g.iterrows():

            inside = gt_inside_box(
                r,
                points,
            )

            covered_any.update(
                inside
            )

            label = str(
                r[
                    "instance_label"
                ]
            )

            if label == "ATOMIC":

                covered_atomic.update(
                    inside
                )

            elif label == "MERGED":

                covered_merged.update(
                    inside
                )

        # ----------------------------------------------------
        # By construction each ATOMIC query represents
        # one point-derived unique instance.
        # ----------------------------------------------------

        atomic_unique = len(
            covered_atomic
        )

        # GTs that are NOT represented by an atomic query
        # but ARE reachable via merged predictions.
        merged_residual_gt = (
            covered_merged
            -
            covered_atomic
        )

        n_merged_residual_gt = len(
            merged_residual_gt
        )

        # ----------------------------------------------------
        # Oracle 2:
        #
        # Atomic representatives
        # +
        # physical instances recovered from merged structure.
        #
        # Equivalent to ideal unique-instance count reachable
        # from current proposal set under point supervision.
        # ----------------------------------------------------

        oracle_resolved = len(
            covered_any
        )

        missed_gt = (
            gt_count
            -
            oracle_resolved
        )

        # Raw merged boxes currently each contribute +1.
        #
        # Ideal merged contribution should instead be the
        # number of NEW physical instances not already
        # explained by atomic queries.
        merged_resolution_delta = (
            n_merged_residual_gt
            -
            n_merged
        )

        if merged_resolution_delta > 0:

            merged_case = (
                "EXPAND"
            )

        elif merged_resolution_delta < 0:

            merged_case = (
                "SUPPRESS"
            )

        else:

            merged_case = (
                "BALANCED"
            )

        rows.append(
            {
                "file_name":
                    file_name,

                "query":
                    str(
                        g.iloc[0][
                            "query"
                        ]
                    ),

                "gt_count":
                    gt_count,

                "baseline":
                    baseline,

                "n_atomic":
                    n_atomic,

                "n_duplicate":
                    n_duplicate,

                "n_merged":
                    n_merged,

                "n_ambiguous":
                    n_ambiguous,

                "remove_duplicate":
                    pred_remove_duplicate,

                "remove_ambiguous":
                    pred_remove_ambiguous,

                "remove_dup_amb":
                    pred_remove_dup_amb,

                "atomic_unique":
                    atomic_unique,

                "covered_by_any":
                    len(
                        covered_any
                    ),

                "covered_by_atomic":
                    len(
                        covered_atomic
                    ),

                "covered_by_merged":
                    len(
                        covered_merged
                    ),

                "merged_residual_gt":
                    n_merged_residual_gt,

                "merged_resolution_delta":
                    merged_resolution_delta,

                "merged_case":
                    merged_case,

                "missed_gt":
                    missed_gt,

                "oracle_resolved":
                    oracle_resolved,
            }
        )

    result = pd.DataFrame(
        rows
    )

    # ========================================================
    # COUNT-LEVEL METRICS
    # ========================================================

    gt = result[
        "gt_count"
    ].to_numpy()

    methods = {
        "BASELINE_RETAINED_QUERIES":
            result[
                "baseline"
            ].to_numpy(),

        "ORACLE_REMOVE_DUPLICATE":
            result[
                "remove_duplicate"
            ].to_numpy(),

        "POINT_REMOVE_AMBIGUOUS":
            result[
                "remove_ambiguous"
            ].to_numpy(),

        "POINT_REMOVE_DUP_AND_AMBIG":
            result[
                "remove_dup_amb"
            ].to_numpy(),

        "ATOMIC_ONLY":
            result[
                "atomic_unique"
            ].to_numpy(),

        "ORACLE_RESOLVE_EXISTING":
            result[
                "oracle_resolved"
            ].to_numpy(),
    }

    metric_rows = []

    for name, pred in methods.items():

        metric_rows.append(
            compute_metrics(
                name,
                gt,
                pred,
            )
        )

    metrics = pd.DataFrame(
        metric_rows
    )

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print("=" * 100)
    print(
        "COUNT-LEVEL ORACLE RESULTS"
    )
    print("=" * 100)

    print(
        metrics.to_string(
            index=False
        )
    )

    print()
    print("=" * 100)
    print(
        "MERGED RESOLUTION ANALYSIS"
    )
    print("=" * 100)

    merged_images = (
        result[
            result[
                "n_merged"
            ]
            >
            0
        ]
    )

    print(
        "Images with merged:",
        len(
            merged_images
        )
    )

    print(
        "Raw merged boxes:",
        int(
            result[
                "n_merged"
            ].sum()
        )
    )

    print(
        "Unique GT already explained "
        "by atomic:",
        int(
            result[
                "covered_by_atomic"
            ].sum()
        )
    )

    print(
        "Residual GT reachable "
        "through merged:",
        int(
            result[
                "merged_residual_gt"
            ].sum()
        )
    )

    print()

    print(
        "Merged cases:"
    )

    print(
        merged_images[
            "merged_case"
        ]
        .value_counts()
    )

    print()
    print(
        "Merged resolution delta summary:"
    )

    print(
        merged_images[
            "merged_resolution_delta"
        ]
        .describe(
            percentiles=[
                .25,
                .5,
                .75,
                .9,
                .95,
                .99,
            ]
        )
    )

    print()
    print("=" * 100)
    print(
        "COVERAGE / RECOVERY LIMIT"
    )
    print("=" * 100)

    total_gt = int(
        result[
            "gt_count"
        ].sum()
    )

    covered = int(
        result[
            "covered_by_any"
        ].sum()
    )

    missed = int(
        result[
            "missed_gt"
        ].sum()
    )

    print(
        "Total GT:",
        total_gt
    )

    print(
        "GT reachable by current proposals:",
        covered
    )

    print(
        "GT not reachable:",
        missed
    )

    print(
        "Coverage recall:",
        covered
        /
        max(
            total_gt,
            1
        )
    )

    print()
    print(
        "Images with 0 missed GT:",
        int(
            (
                result[
                    "missed_gt"
                ]
                ==
                0
            ).sum()
        ),
        "/",
        len(result),
    )

    print()
    print("=" * 100)
    print(
        "ERROR DECOMPOSITION TOTALS"
    )
    print("=" * 100)

    print(
        "Duplicate proposals:",
        int(
            result[
                "n_duplicate"
            ].sum()
        )
    )

    print(
        "Merged proposals:",
        int(
            result[
                "n_merged"
            ].sum()
        )
    )

    print(
        "Ambiguous proposals:",
        int(
            result[
                "n_ambiguous"
            ].sum()
        )
    )

    print(
        "Residual physical instances "
        "accessible through merged:",
        int(
            result[
                "merged_residual_gt"
            ].sum()
        )
    )

    print(
        "Physically unreachable GT:",
        missed
    )

    # ========================================================
    # SAVE
    # ========================================================

    csv_path = os.path.join(
        OUT_DIR,
        "val_oracle_instance_resolution.csv",
    )

    metrics_path = os.path.join(
        OUT_DIR,
        "val_oracle_metrics.csv",
    )

    summary_path = os.path.join(
        OUT_DIR,
        "val_oracle_summary.json",
    )

    result.to_csv(
        csv_path,
        index=False,
    )

    metrics.to_csv(
        metrics_path,
        index=False,
    )

    summary = {
        "num_images":
            len(result),

        "total_gt":
            total_gt,

        "covered_gt":
            covered,

        "missed_gt":
            missed,

        "coverage_recall":
            covered
            /
            max(
                total_gt,
                1
            ),

        "duplicate_proposals":
            int(
                result[
                    "n_duplicate"
                ].sum()
            ),

        "merged_proposals":
            int(
                result[
                    "n_merged"
                ].sum()
            ),

        "ambiguous_proposals":
            int(
                result[
                    "n_ambiguous"
                ].sum()
            ),

        "merged_residual_gt":
            int(
                result[
                    "merged_residual_gt"
                ].sum()
            ),

        "merged_case_counts":
            {
                str(k):
                    int(v)

                for k, v in (
                    merged_images[
                        "merged_case"
                    ]
                    .value_counts()
                    .items()
                )
            },

        "metrics":
            metric_rows,
    }

    with open(
        summary_path,
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print()
    print("Saved:")
    print(csv_path)
    print(metrics_path)
    print(summary_path)

    print()
    print(
        "TEST split was NOT accessed."
    )

    print("DONE")


if __name__ == "__main__":
    main()
