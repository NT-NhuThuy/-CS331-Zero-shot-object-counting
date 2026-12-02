#!/usr/bin/env python3
"""
Richer graph/relation feature audit for CountGD++ proposals.

This is DIAGNOSTIC ONLY. Status labels come from GT-point audit and must not
be used as test-time inputs.

Goal:
  Find test-time-computable proposal graph features that distinguish
  MATCH / DUPLICATE_BOX / MERGED_BOX / UNMATCHED, especially MERGED_BOX.

Input:
  per_detection_localization.csv from analyze_countgd_localization_fixed.py
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

STATUSES = ["MATCH", "DUPLICATE_BOX", "MERGED_BOX", "UNMATCHED"]


def center(b):
    x0, y0, x1, y1 = b
    return np.array([(x0+x1)/2.0, (y0+y1)/2.0], dtype=float)


def area(b):
    x0, y0, x1, y1 = b
    return max(0.0, x1-x0) * max(0.0, y1-y0)


def iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0,bx0), max(ay0,by0)
    ix1, iy1 = min(ax1,bx1), min(ay1,by1)
    iw, ih = max(0.0,ix1-ix0), max(0.0,iy1-iy0)
    inter = iw*ih
    if inter <= 0:
        return 0.0
    ua = area(a)+area(b)-inter
    return inter/ua if ua > 0 else 0.0


def point_in_box(p, b):
    x, y = p
    x0, y0, x1, y1 = b
    return x0 <= x <= x1 and y0 <= y <= y1


def rank_auc(values, labels):
    x = np.asarray(values, dtype=float)
    y = np.asarray(labels, dtype=int)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    n1 = int((y==1).sum())
    n0 = int((y==0).sum())
    if n1 == 0 or n0 == 0:
        return np.nan, np.nan
    ranks = pd.Series(x).rank(method="average").to_numpy()
    r1 = ranks[y==1].sum()
    auc = (r1 - n1*(n1+1)/2.0)/(n1*n0)
    return float(auc), float(max(auc, 1.0-auc))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--image_root", required=True)
    ap.add_argument("--out", default="outputs/pecv_countgd_baseline/proposal_graph_audit")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    need = {"file_name","status","score","x0","y0","x1","y1","area","exemplar_area_ratio"}
    miss = need - set(df.columns)
    if miss:
        raise SystemExit(f"Missing columns: {sorted(miss)}")
    df = df[df["status"].isin(STATUSES)].copy()

    rows = []
    image_root = Path(args.image_root)

    for fn, g0 in df.groupby("file_name", sort=False):
        g = g0.reset_index(drop=False).copy()
        img_path = image_root / str(fn)
        if not img_path.exists():
            raise SystemExit(f"Missing image: {img_path}")
        W, H = Image.open(img_path).size
        diag = math.hypot(W,H)
        img_area = float(W*H)

        boxes = g[["x0","y0","x1","y1"]].to_numpy(float)
        centers = np.stack([center(b) for b in boxes], axis=0)
        areas = np.array([area(b) for b in boxes], dtype=float)
        scores = g["score"].to_numpy(float)
        n = len(g)

        for i in range(n):
            b = boxes[i]
            c = centers[i]
            a = max(areas[i], 1e-9)
            bw = max(1e-9, b[2]-b[0])
            bh = max(1e-9, b[3]-b[1])
            box_diag = math.hypot(bw,bh)

            other = [j for j in range(n) if j != i]
            ious = np.array([iou(b, boxes[j]) for j in other], dtype=float) if other else np.array([])
            dists = np.array([np.linalg.norm(c-centers[j]) for j in other], dtype=float) if other else np.array([])

            center_inside = [j for j in other if point_in_box(centers[j], b)]
            smaller_center_inside = [j for j in center_inside if areas[j] < areas[i]]
            much_smaller_center_inside = [j for j in center_inside if areas[j] < 0.67*areas[i]]
            higher_score_center_inside = [j for j in center_inside if scores[j] > scores[i]]

            current_center_in_larger = [
                j for j in other
                if areas[j] > areas[i] and point_in_box(c, boxes[j])
            ]
            current_center_in_much_larger = [
                j for j in other
                if areas[j] > 1.5*areas[i] and point_in_box(c, boxes[j])
            ]

            local = [
                j for j in other
                if np.linalg.norm(c-centers[j]) <= max(box_diag, 1.0)
            ]
            local_areas = np.array([areas[j] for j in local], dtype=float)
            local_scores = np.array([scores[j] for j in local], dtype=float)

            if len(local_areas):
                local_median_area = float(np.median(local_areas))
                area_to_local_median = a / max(local_median_area, 1e-9)
                local_higher_score_count = int((local_scores > scores[i]).sum())
            else:
                local_median_area = np.nan
                area_to_local_median = np.nan
                local_higher_score_count = 0

            rec = g.iloc[i].to_dict()
            rec.update({
                "normalized_area": a/img_area if img_area > 0 else np.nan,
                "box_diag_norm": box_diag/diag if diag > 0 else np.nan,
                "max_iou": float(ious.max()) if len(ious) else 0.0,
                "sum_iou": float(ious.sum()) if len(ious) else 0.0,
                "mean_iou_positive": float(ious[ious>0].mean()) if np.any(ious>0) else 0.0,
                "overlap_iou05": int((ious >= .05).sum()) if len(ious) else 0,
                "overlap_iou10": int((ious >= .10).sum()) if len(ious) else 0,
                "overlap_iou20": int((ious >= .20).sum()) if len(ious) else 0,
                "overlap_iou30": int((ious >= .30).sum()) if len(ious) else 0,
                "overlap_iou50": int((ious >= .50).sum()) if len(ious) else 0,
                "nearest_center_dist_norm_img": float(dists.min()/diag) if len(dists) and diag > 0 else np.nan,
                "nearest_center_dist_norm_box": float(dists.min()/box_diag) if len(dists) and box_diag > 0 else np.nan,
                "other_centers_inside": len(center_inside),
                "smaller_centers_inside": len(smaller_center_inside),
                "much_smaller_centers_inside": len(much_smaller_center_inside),
                "higher_score_centers_inside": len(higher_score_center_inside),
                "center_inside_larger": len(current_center_in_larger),
                "center_inside_much_larger": len(current_center_in_much_larger),
                "local_neighbor_count": len(local),
                "local_higher_score_count": local_higher_score_count,
                "local_median_area": local_median_area,
                "area_to_local_median": area_to_local_median,
            })
            rows.append(rec)

    feat = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    feat.to_csv(out/"proposal_graph_features.csv", index=False)

    features = [
        "score","exemplar_area_ratio","normalized_area","box_diag_norm",
        "max_iou","sum_iou","mean_iou_positive",
        "overlap_iou05","overlap_iou10","overlap_iou20","overlap_iou30","overlap_iou50",
        "nearest_center_dist_norm_img","nearest_center_dist_norm_box",
        "other_centers_inside","smaller_centers_inside","much_smaller_centers_inside",
        "higher_score_centers_inside",
        "center_inside_larger","center_inside_much_larger",
        "local_neighbor_count","local_higher_score_count","area_to_local_median",
    ]

    auc_rows = []
    summary_rows = []
    for st in STATUSES:
        y = feat["status"].eq(st).astype(int).to_numpy()
        sub = feat[feat["status"].eq(st)]
        for f in features:
            x = pd.to_numeric(feat[f], errors="coerce").to_numpy(float)
            signed, sep = rank_auc(x,y)
            sv = pd.to_numeric(sub[f], errors="coerce")
            sv = sv[np.isfinite(sv)]
            summary_rows.append({
                "status":st, "feature":f, "n":len(sv),
                "mean":sv.mean() if len(sv) else np.nan,
                "median":sv.median() if len(sv) else np.nan,
                "q25":sv.quantile(.25) if len(sv) else np.nan,
                "q75":sv.quantile(.75) if len(sv) else np.nan,
            })
            auc_rows.append({
                "target_status":st,
                "feature":f,
                "signed_auc_higher_means_status":signed,
                "separability_auc":sep,
            })

    auc = pd.DataFrame(auc_rows).sort_values(
        ["target_status","separability_auc"], ascending=[True,False]
    )
    summ = pd.DataFrame(summary_rows)
    auc.to_csv(out/"graph_feature_separability_auc.csv", index=False)
    summ.to_csv(out/"graph_feature_summary.csv", index=False)

    print("="*100)
    print("COUNTGD++ RICH PROPOSAL-GRAPH FEATURE AUDIT")
    print("="*100)
    print("Rows:", len(feat))
    print("\nStatus counts:")
    print(feat["status"].value_counts().to_string())

    for st in STATUSES:
        print("\n"+"="*100)
        print(f"TOP FEATURES FOR {st}")
        print("="*100)
        top = auc[auc["target_status"].eq(st)].head(12)
        print(top.to_string(index=False))

    piv = summ.pivot(index="feature", columns="status", values="median")
    key = [
        "score","exemplar_area_ratio","normalized_area",
        "max_iou","sum_iou","overlap_iou10","overlap_iou20",
        "other_centers_inside","smaller_centers_inside",
        "much_smaller_centers_inside","higher_score_centers_inside",
        "center_inside_larger","local_neighbor_count","area_to_local_median"
    ]
    print("\n"+"="*100)
    print("KEY MEDIANS")
    print("="*100)
    print(piv.loc[[k for k in key if k in piv.index]].to_string())

    print("\nOutputs:")
    print(" ", out/"proposal_graph_features.csv")
    print(" ", out/"graph_feature_separability_auc.csv")
    print(" ", out/"graph_feature_summary.csv")
    print("\nGT-derived statuses are DIAGNOSTIC LABELS ONLY.")
    print("DONE")
    print("="*100)

if __name__ == "__main__":
    main()
