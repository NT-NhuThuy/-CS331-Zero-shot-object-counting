#!/usr/bin/env python3
"""
Oracle failure-contribution analysis for CountGD++ localization audit.

DIAGNOSTIC ONLY.
This script uses GT-derived audit labels/counters to quantify how much each
failure family could matter. It does NOT define a deployable method.

Input:
  per_image_localization.csv
  per_detection_localization.csv

Main counterfactuals:
  1) BASELINE             = raw proposal count at the audited threshold
  2) REMOVE_DUPLICATES    = baseline - GT-labeled duplicate boxes
  3) REMOVE_UNMATCHED     = baseline - GT-labeled unmatched boxes
  4) ASSIGNMENT_ORACLE    = one_to_one_matches
     -> perfect removal of DUPLICATE + UNMATCHED, but MERGED still counts as 1
  5) COVERAGE_ORACLE      = covered_gt
     -> number of unique GT targets physically covered by >=1 proposal
     -> upper bound from proposal set, without recovering missed targets

Do not report oracle rows as method results.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def metrics(gt, pred):
    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - gt
    ae = np.abs(err)
    return {
        "MAE": float(ae.mean()),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "Exact": int((err == 0).sum()),
        "Within1": int((ae <= 1).sum()),
        "Over": int((err > 0).sum()),
        "Under": int((err < 0).sum()),
        "MeanSignedError": float(err.mean()),
        "TotalSignedError": float(err.sum()),
        "TotalAbsoluteError": float(ae.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_image", required=True)
    ap.add_argument("--per_detection", required=True)
    ap.add_argument(
        "--out",
        default="outputs/pecv_countgd_baseline/failure_contribution"
    )
    args = ap.parse_args()

    img = pd.read_csv(args.per_image)
    det = pd.read_csv(args.per_detection)

    need_img = {
        "file_name", "query", "gt_count", "pred_count",
        "covered_gt", "missed_gt", "one_to_one_matches",
        "unmatched_predictions", "duplicate_boxes", "merged_boxes",
    }
    miss = need_img - set(img.columns)
    if miss:
        raise SystemExit(f"Missing per-image columns: {sorted(miss)}")

    need_det = {"file_name", "status", "inside_gt_count"}
    miss = need_det - set(det.columns)
    if miss:
        raise SystemExit(f"Missing per-detection columns: {sorted(miss)}")

    # Counterfactual counts.
    img = img.copy()
    img["baseline"] = img["pred_count"]
    img["remove_duplicates"] = (
        img["pred_count"] - img["duplicate_boxes"]
    )
    img["remove_unmatched"] = (
        img["pred_count"] - img["unmatched_predictions"]
    )
    img["assignment_oracle"] = img["one_to_one_matches"]
    img["coverage_oracle"] = img["covered_gt"]

    # Naive merged-cardinality diagnostic:
    # add (k - 1) for every GT-labeled merged box that contains k GT points.
    # This can double-count GTs across multiple merged proposals, so it is
    # deliberately marked as NAIVE and is not an oracle upper bound.
    merged = det[det["status"].eq("MERGED_BOX")].copy()
    merged["extra"] = (merged["inside_gt_count"].astype(float) - 1.0).clip(lower=0)
    merged_extra = merged.groupby("file_name")["extra"].sum()
    img["naive_merged_extra"] = img["file_name"].map(merged_extra).fillna(0.0)
    img["assignment_plus_naive_merged"] = (
        img["assignment_oracle"] + img["naive_merged_extra"]
    )

    methods = [
        ("BASELINE", "baseline"),
        ("REMOVE_DUPLICATES_ORACLE", "remove_duplicates"),
        ("REMOVE_UNMATCHED_ORACLE", "remove_unmatched"),
        ("ASSIGNMENT_ORACLE", "assignment_oracle"),
        ("ASSIGNMENT_PLUS_NAIVE_MERGED", "assignment_plus_naive_merged"),
        ("COVERAGE_ORACLE", "coverage_oracle"),
    ]

    rows = []
    for name, col in methods:
        m = metrics(img["gt_count"], img[col])
        m["scenario"] = name
        m["PredTotal"] = float(img[col].sum())
        rows.append(m)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    table = pd.DataFrame(rows)[[
        "scenario", "MAE", "RMSE", "Exact", "Within1",
        "Over", "Under", "MeanSignedError",
        "TotalSignedError", "TotalAbsoluteError", "PredTotal"
    ]]
    table.to_csv(out / "oracle_scenarios.csv", index=False)

    # Per-image diagnostic deltas.
    img["baseline_abs_error"] = (img["baseline"] - img["gt_count"]).abs()
    img["assignment_abs_error"] = (
        img["assignment_oracle"] - img["gt_count"]
    ).abs()
    img["coverage_abs_error"] = (
        img["coverage_oracle"] - img["gt_count"]
    ).abs()

    img["gain_remove_invalid_redundant"] = (
        img["baseline_abs_error"] - img["assignment_abs_error"]
    )
    img["gain_resolve_instance_cardinality"] = (
        img["assignment_abs_error"] - img["coverage_abs_error"]
    )
    img["proposal_coverage_floor"] = img["missed_gt"]

    img.sort_values(
        "baseline_abs_error", ascending=False
    ).to_csv(out / "per_image_failure_contribution.csv", index=False)

    # Aggregate status distribution.
    status_counts = (
        det["status"].value_counts()
        .rename_axis("status")
        .reset_index(name="count")
    )
    status_counts["rate"] = status_counts["count"] / len(det)
    status_counts.to_csv(out / "status_counts.csv", index=False)

    print("=" * 100)
    print("COUNTGD++ FAILURE-CONTRIBUTION ORACLE DIAGNOSTIC")
    print("=" * 100)
    print(f"Images: {len(img)}")
    print(f"GT total: {int(img['gt_count'].sum())}")
    print(f"Pred total: {int(img['pred_count'].sum())}")

    print("\nStatus distribution:")
    print(status_counts.to_string(index=False))

    print("\n" + "=" * 100)
    print("IMAGE-LEVEL COUNTING COUNTERFACTUALS")
    print("=" * 100)
    print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("GLOBAL FAILURE MASS")
    print("=" * 100)
    print("UNMATCHED predictions :", int(img["unmatched_predictions"].sum()))
    print("DUPLICATE predictions :", int(img["duplicate_boxes"].sum()))
    print("MERGED predictions    :", int(img["merged_boxes"].sum()))
    print("Missed physical GT    :", int(img["missed_gt"].sum()))
    print(
        "Naive merged extra GT :",
        float(img["naive_merged_extra"].sum())
    )

    print("\n" + "=" * 100)
    print("TOP IMAGES: potential gain from removing invalid/redundant proposals")
    print("=" * 100)
    cols = [
        "file_name", "query", "gt_count", "pred_count",
        "unmatched_predictions", "duplicate_boxes", "merged_boxes",
        "baseline_abs_error", "assignment_abs_error",
        "gain_remove_invalid_redundant",
    ]
    print(
        img.sort_values(
            "gain_remove_invalid_redundant", ascending=False
        )[cols].head(15).to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("TOP IMAGES: potential gain from instance/cardinality resolution")
    print("=" * 100)
    cols = [
        "file_name", "query", "gt_count",
        "one_to_one_matches", "covered_gt", "merged_boxes",
        "assignment_abs_error", "coverage_abs_error",
        "gain_resolve_instance_cardinality",
    ]
    print(
        img.sort_values(
            "gain_resolve_instance_cardinality", ascending=False
        )[cols].head(15).to_string(index=False)
    )

    print("\nOutputs:")
    print(" ", out / "oracle_scenarios.csv")
    print(" ", out / "per_image_failure_contribution.csv")
    print(" ", out / "status_counts.csv")

    print("\nIMPORTANT: Every *_ORACLE row uses GT-derived audit information.")
    print("Use these only to prioritize method design, never as final results.")
    print("DONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
