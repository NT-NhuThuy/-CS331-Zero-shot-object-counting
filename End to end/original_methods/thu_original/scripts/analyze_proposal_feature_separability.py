#!/usr/bin/env python3
"""
Feature-separability audit for CountGD++ proposals.

INPUT:
  per_detection_localization.csv produced by the fixed localization audit.

PURPOSE:
  Diagnostic only. Uses GT-derived status labels (MATCH, DUPLICATE_BOX,
  MERGED_BOX, UNMATCHED) to understand which proposal features separate
  failure modes. Do NOT use these GT labels at test time.

Outputs:
  proposal_features.csv
  status_feature_summary.csv
  feature_separability_auc.csv
  pairwise_status_differences.csv
  top_cases/
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

STATUSES = ["MATCH", "DUPLICATE_BOX", "MERGED_BOX", "UNMATCHED"]

def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    ba = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = aa + ba - inter
    return inter / union if union > 0 else 0.0

def intersection_over_a(a, b):
    """Fraction of a covered by b."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    aa = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    return inter / aa if aa > 0 else 0.0

def center(box):
    x0, y0, x1, y1 = box
    return ((x0+x1)/2.0, (y0+y1)/2.0)

def rank_auc(values, labels):
    """
    Mann-Whitney AUC.
    Returns orientation-free separability max(AUC, 1-AUC),
    plus signed AUC where higher feature values predict positive class.
    """
    x = np.asarray(values, dtype=float)
    y = np.asarray(labels, dtype=int)
    good = np.isfinite(x)
    x, y = x[good], y[good]
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan

    ranks = pd.Series(x).rank(method="average").to_numpy()
    rank_sum_pos = ranks[y == 1].sum()
    auc = (rank_sum_pos - n1*(n1+1)/2.0) / (n1*n0)
    sep = max(auc, 1.0-auc)
    return float(auc), float(sep)

def standardized_mean_diff(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va = a.var(ddof=1)
    vb = b.var(ddof=1)
    pooled = math.sqrt(((len(a)-1)*va + (len(b)-1)*vb) / (len(a)+len(b)-2))
    if pooled == 0:
        return 0.0
    return float((a.mean() - b.mean()) / pooled)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--out", default="outputs/pecv_countgd_baseline/proposal_feature_audit")
    ap.add_argument("--iou_neighbor", type=float, default=0.30)
    ap.add_argument("--containment", type=float, default=0.80,
                    help="A box is considered largely contained if >= this fraction of its area is covered.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    required = {
        "file_name","status","score","x0","y0","x1","y1",
        "width","height","area","exemplar_area_ratio"
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns: {sorted(missing)}")

    df = df[df["status"].isin(STATUSES)].copy()
    df["aspect_ratio"] = df["width"] / df["height"].replace(0, np.nan)
    df["log_area"] = np.log1p(df["area"].clip(lower=0))
    df["log_exemplar_area_ratio"] = np.log(
        df["exemplar_area_ratio"].where(df["exemplar_area_ratio"] > 0)
    )

    # Relation features computed within each image.
    records = []
    image_root = Path(args.image_root)

    for file_name, g in df.groupby("file_name", sort=False):
        g = g.copy().reset_index(drop=False)
        img_path = image_root / str(file_name)
        if not img_path.exists():
            raise SystemExit(f"Missing image: {img_path}")
        W, H = Image.open(img_path).size
        image_area = float(W * H)
        diag = math.hypot(W, H)

        boxes = g[["x0","y0","x1","y1"]].to_numpy(float)
        centers = np.array([center(b) for b in boxes], dtype=float)
        areas = g["area"].to_numpy(float)

        n = len(g)
        max_iou = np.zeros(n, dtype=float)
        overlap_count = np.zeros(n, dtype=int)
        near_center_count = np.zeros(n, dtype=int)
        contained_smaller_count = np.zeros(n, dtype=int)
        inside_larger_count = np.zeros(n, dtype=int)
        nearest_center_dist_norm = np.full(n, np.nan, dtype=float)
        best_neighbor_area_ratio = np.full(n, np.nan, dtype=float)

        for i in range(n):
            best_iou = 0.0
            nearest = np.inf
            best_j = None
            scale_i = math.sqrt(max(areas[i], 1.0))

            for j in range(n):
                if i == j:
                    continue

                ij = iou(boxes[i], boxes[j])
                if ij > best_iou:
                    best_iou = ij
                    best_j = j

                if ij >= args.iou_neighbor:
                    overlap_count[i] += 1

                d = math.hypot(
                    centers[i,0] - centers[j,0],
                    centers[i,1] - centers[j,1]
                )
                if d < nearest:
                    nearest = d

                # center proximity relative to current proposal size
                if d <= scale_i:
                    near_center_count[i] += 1

                # Is j mostly inside i?
                frac_j_inside_i = intersection_over_a(boxes[j], boxes[i])
                if areas[j] < areas[i] and frac_j_inside_i >= args.containment:
                    contained_smaller_count[i] += 1

                # Is i mostly inside j?
                frac_i_inside_j = intersection_over_a(boxes[i], boxes[j])
                if areas[j] > areas[i] and frac_i_inside_j >= args.containment:
                    inside_larger_count[i] += 1

            max_iou[i] = best_iou
            if np.isfinite(nearest):
                nearest_center_dist_norm[i] = nearest / diag if diag > 0 else np.nan
            if best_j is not None and areas[i] > 0:
                best_neighbor_area_ratio[i] = areas[best_j] / areas[i]

        for pos, (_, r) in enumerate(g.iterrows()):
            rec = r.to_dict()
            rec.update({
                "image_width": W,
                "image_height": H,
                "normalized_area": float(r["area"]) / image_area if image_area > 0 else np.nan,
                "max_iou_neighbor": max_iou[pos],
                "overlap_count_iou30": overlap_count[pos],
                "near_center_count": near_center_count[pos],
                "contained_smaller_count": contained_smaller_count[pos],
                "inside_larger_count": inside_larger_count[pos],
                "nearest_center_dist_norm": nearest_center_dist_norm[pos],
                "best_neighbor_area_ratio": best_neighbor_area_ratio[pos],
            })
            records.append(rec)

    feat = pd.DataFrame(records)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat_path = out / "proposal_features.csv"
    feat.to_csv(feat_path, index=False)

    features = [
        "score",
        "width","height","area","normalized_area",
        "aspect_ratio",
        "exemplar_area_ratio","log_exemplar_area_ratio",
        "max_iou_neighbor",
        "overlap_count_iou30",
        "near_center_count",
        "contained_smaller_count",
        "inside_larger_count",
        "nearest_center_dist_norm",
        "best_neighbor_area_ratio",
    ]

    # Status summary.
    summary_rows = []
    for status in STATUSES:
        s = feat[feat["status"].eq(status)]
        for f in features:
            vals = pd.to_numeric(s[f], errors="coerce")
            vals = vals[np.isfinite(vals)]
            summary_rows.append({
                "status": status,
                "feature": f,
                "n": len(vals),
                "mean": vals.mean() if len(vals) else np.nan,
                "median": vals.median() if len(vals) else np.nan,
                "q25": vals.quantile(.25) if len(vals) else np.nan,
                "q75": vals.quantile(.75) if len(vals) else np.nan,
                "std": vals.std() if len(vals) else np.nan,
            })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "status_feature_summary.csv", index=False)

    # One-vs-rest feature separability.
    auc_rows = []
    for status in STATUSES:
        y = feat["status"].eq(status).astype(int).to_numpy()
        for f in features:
            x = pd.to_numeric(feat[f], errors="coerce").to_numpy(float)
            signed_auc, sep_auc = rank_auc(x, y)
            pos = x[y == 1]
            neg = x[y == 0]
            smd = standardized_mean_diff(pos, neg)
            auc_rows.append({
                "target_status": status,
                "feature": f,
                "signed_auc_higher_means_status": signed_auc,
                "separability_auc": sep_auc,
                "standardized_mean_difference": smd,
            })
    auc_df = pd.DataFrame(auc_rows).sort_values(
        ["target_status","separability_auc"],
        ascending=[True, False]
    )
    auc_df.to_csv(out / "feature_separability_auc.csv", index=False)

    # Pairwise status differences.
    pair_rows = []
    for i, a in enumerate(STATUSES):
        for b in STATUSES[i+1:]:
            A = feat[feat["status"].eq(a)]
            B = feat[feat["status"].eq(b)]
            for f in features:
                av = pd.to_numeric(A[f], errors="coerce").to_numpy(float)
                bv = pd.to_numeric(B[f], errors="coerce").to_numpy(float)
                labels = np.r_[np.ones(len(av), dtype=int), np.zeros(len(bv), dtype=int)]
                vals = np.r_[av, bv]
                signed_auc, sep_auc = rank_auc(vals, labels)
                pair_rows.append({
                    "status_A": a,
                    "status_B": b,
                    "feature": f,
                    "A_median": np.nanmedian(av) if np.isfinite(av).any() else np.nan,
                    "B_median": np.nanmedian(bv) if np.isfinite(bv).any() else np.nan,
                    "signed_auc_A_higher": signed_auc,
                    "separability_auc": sep_auc,
                    "standardized_mean_difference_A_minus_B": standardized_mean_diff(av, bv),
                })
    pair_df = pd.DataFrame(pair_rows).sort_values(
        ["status_A","status_B","separability_auc"],
        ascending=[True, True, False]
    )
    pair_df.to_csv(out / "pairwise_status_differences.csv", index=False)

    # Console report.
    print("=" * 100)
    print("COUNTGD++ PROPOSAL FEATURE-SEPARABILITY AUDIT")
    print("=" * 100)
    print("Rows:", len(feat))
    print("\nStatus counts:")
    print(feat["status"].value_counts().to_string())

    print("\n" + "=" * 100)
    print("TOP FEATURES: ONE-vs-REST (orientation-free AUC)")
    print("=" * 100)
    for status in STATUSES:
        print(f"\n[{status}]")
        top = auc_df[auc_df["target_status"].eq(status)].head(8)
        print(top[
            ["feature","separability_auc","signed_auc_higher_means_status",
             "standardized_mean_difference"]
        ].to_string(index=False))

    print("\n" + "=" * 100)
    print("KEY MEDIANS BY STATUS")
    print("=" * 100)
    pivot = summary.pivot(index="feature", columns="status", values="median")
    show = [
        "score","exemplar_area_ratio","normalized_area",
        "max_iou_neighbor","overlap_count_iou30",
        "contained_smaller_count","inside_larger_count",
        "nearest_center_dist_norm"
    ]
    print(pivot.loc[[x for x in show if x in pivot.index]].to_string())

    print("\nOutputs:")
    print(" ", feat_path)
    print(" ", out / "status_feature_summary.csv")
    print(" ", out / "feature_separability_auc.csv")
    print(" ", out / "pairwise_status_differences.csv")
    print("\nNOTE: GT-derived statuses are diagnostic labels only.")
    print("DONE")
    print("=" * 100)

if __name__ == "__main__":
    main()
