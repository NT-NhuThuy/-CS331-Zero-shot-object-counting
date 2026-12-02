#!/usr/bin/env python3

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def calc_metrics(gt, pred):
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
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--per_image", required=True)
    parser.add_argument("--oof_predictions", required=True)

    parser.add_argument(
        "--out",
        default="outputs/pecv_countgd_baseline/duplicate_pruning_oof"
    )

    parser.add_argument(
        "--thresholds",
        default="0.10,0.20,0.30,0.40,0.50,0.60,0.70,0.80,0.90"
    )

    args = parser.parse_args()

    img = pd.read_csv(args.per_image)
    oof = pd.read_csv(args.oof_predictions)

    dup = oof[
        oof["task"] == "duplicate_vs_match"
    ].copy()

    if len(dup) == 0:
        raise RuntimeError("Không tìm thấy task duplicate_vs_match")

    thresholds = [
        float(x)
        for x in args.thresholds.split(",")
        if x.strip()
    ]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    # =========================================================
    # BASELINE
    # =========================================================

    m = calc_metrics(
        img["gt_count"],
        img["pred_count"]
    )

    rows.append({
        "scenario": "BASELINE",
        "threshold": np.nan,
        "predicted_duplicates_total": 0,
        **m
    })

    # =========================================================
    # DUPLICATE ORACLE
    # =========================================================

    oracle_pred = (
        img["pred_count"]
        - img["duplicate_boxes"]
    )

    m = calc_metrics(
        img["gt_count"],
        oracle_pred
    )

    rows.append({
        "scenario": "DUPLICATE_ORACLE",
        "threshold": np.nan,
        "predicted_duplicates_total":
            int(img["duplicate_boxes"].sum()),
        **m
    })

    per_image_all = []

    # =========================================================
    # OOF DUPLICATE PRUNING
    # =========================================================

    for threshold in thresholds:

        d = dup.copy()

        d["pred_dup"] = (
            d["oof_probability"] >= threshold
        ).astype(int)

        pred_dup_by_image = (
            d.groupby("file_name")["pred_dup"]
            .sum()
        )

        work = img.copy()

        work["predicted_duplicates"] = (
            work["file_name"]
            .map(pred_dup_by_image)
            .fillna(0)
            .astype(int)
        )

        work["corrected_count"] = (
            work["pred_count"]
            - work["predicted_duplicates"]
        ).clip(lower=0)

        m = calc_metrics(
            work["gt_count"],
            work["corrected_count"]
        )

        rows.append({
            "scenario": "OOF_DUPLICATE_PRUNING",
            "threshold": threshold,
            "predicted_duplicates_total":
                int(work["predicted_duplicates"].sum()),
            **m
        })

        work["threshold"] = threshold

        work["baseline_abs_error"] = (
            work["pred_count"]
            - work["gt_count"]
        ).abs()

        work["corrected_abs_error"] = (
            work["corrected_count"]
            - work["gt_count"]
        ).abs()

        work["error_gain"] = (
            work["baseline_abs_error"]
            - work["corrected_abs_error"]
        )

        per_image_all.append(work)

    # =========================================================
    # SAVE
    # =========================================================

    table = pd.DataFrame(rows)

    table.to_csv(
        out / "threshold_sweep.csv",
        index=False
    )

    per_image = pd.concat(
        per_image_all,
        ignore_index=True
    )

    per_image.to_csv(
        out / "per_image_thresholds.csv",
        index=False
    )

    # =========================================================
    # BEST DEV POINT
    # =========================================================

    dev = table[
        table["scenario"]
        == "OOF_DUPLICATE_PRUNING"
    ].copy()

    best_mae = (
        dev
        .sort_values(["MAE", "RMSE"])
        .iloc[0]
    )

    best_rmse = (
        dev
        .sort_values(["RMSE", "MAE"])
        .iloc[0]
    )

    print("=" * 100)
    print("COUNTGD++ OOF DUPLICATE-PRUNING COUNT DIAGNOSTIC")
    print("=" * 100)

    print("Images:", len(img))
    print("OOF duplicate-task proposals:", len(dup))

    print(
        "Actual duplicate labels:",
        int(img["duplicate_boxes"].sum())
    )

    print("\n" + "=" * 100)
    print("THRESHOLD SWEEP")
    print("=" * 100)

    print(
        table[
            [
                "scenario",
                "threshold",
                "predicted_duplicates_total",
                "MAE",
                "RMSE",
                "Exact",
                "Within1",
                "Over",
                "Under",
                "MeanSignedError"
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("BEST DEVELOPMENT POINTS")
    print("=" * 100)

    print(
        f"Best MAE threshold: "
        f"{best_mae['threshold']:.2f}"
        f" | MAE={best_mae['MAE']:.6f}"
        f" | RMSE={best_mae['RMSE']:.6f}"
        f" | duplicates={int(best_mae['predicted_duplicates_total'])}"
    )

    print(
        f"Best RMSE threshold: "
        f"{best_rmse['threshold']:.2f}"
        f" | MAE={best_rmse['MAE']:.6f}"
        f" | RMSE={best_rmse['RMSE']:.6f}"
        f" | duplicates={int(best_rmse['predicted_duplicates_total'])}"
    )

    best_t = float(best_mae["threshold"])

    best_img = per_image[
        np.isclose(
            per_image["threshold"],
            best_t
        )
    ].copy()

    print("\n" + "=" * 100)
    print(
        f"TOP IMPROVEMENTS @ threshold {best_t:.2f}"
    )
    print("=" * 100)

    cols = [
        "file_name",
        "query",
        "gt_count",
        "pred_count",
        "predicted_duplicates",
        "corrected_count",
        "baseline_abs_error",
        "corrected_abs_error",
        "error_gain"
    ]

    cols = [
        c for c in cols
        if c in best_img.columns
    ]

    print(
        best_img
        .sort_values(
            "error_gain",
            ascending=False
        )[cols]
        .head(15)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print(
        f"TOP REGRESSIONS @ threshold {best_t:.2f}"
    )
    print("=" * 100)

    print(
        best_img
        .sort_values(
            "error_gain",
            ascending=True
        )[cols]
        .head(15)
        .to_string(index=False)
    )

    print("\nIMPORTANT:")
    print(
        "Threshold tốt nhất ở đây chỉ là diagnostic."
    )
    print(
        "Không được dùng nó làm final TEST threshold."
    )

    print("\nDONE")
    print("=" * 100)


if __name__ == "__main__":
    main()
