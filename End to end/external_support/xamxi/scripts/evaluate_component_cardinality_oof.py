#!/usr/bin/env python3

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold


# ============================================================
# Geometry
# ============================================================

def box_area(b):
    x0, y0, x1, y1 = b
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def intersection(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b

    x0 = max(ax0, bx0)
    y0 = max(ay0, by0)
    x1 = min(ax1, bx1)
    y1 = min(ay1, by1)

    return (
        max(0.0, x1 - x0)
        *
        max(0.0, y1 - y0)
    )


def iou(a, b):
    inter = intersection(a, b)

    if inter <= 0:
        return 0.0

    aa = box_area(a)
    ba = box_area(b)

    union = aa + ba - inter

    return inter / union if union > 0 else 0.0


def iom(a, b):
    """
    Intersection over minimum area.

    Hữu ích cho merged box chứa box nhỏ:
    IoU có thể thấp nhưng containment lại cao.
    """

    inter = intersection(a, b)

    aa = box_area(a)
    ba = box_area(b)

    denom = min(aa, ba)

    return inter / denom if denom > 0 else 0.0


def contains_point(b, p):
    x0, y0, x1, y1 = b
    x, y = p

    return (
        x0 <= x <= x1
        and
        y0 <= y <= y1
    )


# ============================================================
# Union-find
# ============================================================

class DSU:

    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):

        while self.parent[x] != x:

            self.parent[x] = (
                self.parent[
                    self.parent[x]
                ]
            )

            x = self.parent[x]

        return x

    def union(self, a, b):

        ra = self.find(a)
        rb = self.find(b)

        if ra == rb:
            return

        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra

        self.parent[rb] = ra

        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


# ============================================================
# Metrics
# ============================================================

def metrics(gt, pred):

    gt = np.asarray(gt, dtype=float)
    pred = np.asarray(pred, dtype=float)

    err = pred - gt
    ae = np.abs(err)

    return {
        "MAE":
            float(ae.mean()),

        "RMSE":
            float(
                np.sqrt(
                    np.mean(err ** 2)
                )
            ),

        "Exact":
            int((err == 0).sum()),

        "Within1":
            int((ae <= 1).sum()),

        "Over":
            int((err > 0).sum()),

        "Under":
            int((err < 0).sum()),

        "MeanSignedError":
            float(err.mean()),
    }


# ============================================================
# Component construction
# ============================================================

def build_components(
    g,
    iou_threshold,
    iom_threshold
):

    boxes = (
        g[
            ["x0", "y0", "x1", "y1"]
        ]
        .to_numpy(float)
    )

    n = len(g)

    dsu = DSU(n)

    for i in range(n):

        for j in range(i + 1, n):

            overlap_iou = iou(
                boxes[i],
                boxes[j]
            )

            overlap_iom = iom(
                boxes[i],
                boxes[j]
            )

            if (
                overlap_iou >= iou_threshold
                or
                overlap_iom >= iom_threshold
            ):
                dsu.union(i, j)

    comps = {}

    for i in range(n):

        root = dsu.find(i)

        comps.setdefault(
            root,
            []
        ).append(i)

    return list(
        comps.values()
    )


# ============================================================
# Component feature extraction
# ============================================================

def component_features(
    g,
    indices,
    W,
    H
):

    sub = g.iloc[indices]

    boxes = (
        sub[
            ["x0", "y0", "x1", "y1"]
        ]
        .to_numpy(float)
    )

    areas = np.array(
        [
            box_area(b)
            for b in boxes
        ],
        dtype=float
    )

    centers = np.stack(
        [
            [
                (b[0] + b[2]) / 2,
                (b[1] + b[3]) / 2
            ]
            for b in boxes
        ]
    )

    scores = (
        pd.to_numeric(
            sub["score"],
            errors="coerce"
        )
        .fillna(0)
        .to_numpy(float)
    )

    p_dup = (
        pd.to_numeric(
            sub["p_duplicate"],
            errors="coerce"
        )
        .fillna(0)
        .to_numpy(float)
    )

    p_merge = (
        pd.to_numeric(
            sub["p_merged"],
            errors="coerce"
        )
        .fillna(0)
        .to_numpy(float)
    )

    exemplar_ratio = (
        pd.to_numeric(
            sub["exemplar_area_ratio"],
            errors="coerce"
        )
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
        .fillna(0)
        .to_numpy(float)
    )

    pair_ious = []

    for i in range(len(boxes)):

        for j in range(i + 1, len(boxes)):

            pair_ious.append(
                iou(
                    boxes[i],
                    boxes[j]
                )
            )

    pair_ious = np.asarray(
        pair_ious,
        dtype=float
    )

    x0 = boxes[:, 0].min()
    y0 = boxes[:, 1].min()
    x1 = boxes[:, 2].max()
    y1 = boxes[:, 3].max()

    union_bbox_area = (
        max(0, x1 - x0)
        *
        max(0, y1 - y0)
    )

    if len(centers) > 1:

        spread_x = (
            centers[:, 0].max()
            -
            centers[:, 0].min()
        )

        spread_y = (
            centers[:, 1].max()
            -
            centers[:, 1].min()
        )

    else:

        spread_x = 0.0
        spread_y = 0.0

    return {

        "component_size":
            len(indices),

        # --------------------------
        # Confidence
        # --------------------------

        "score_mean":
            float(scores.mean()),

        "score_max":
            float(scores.max()),

        "score_min":
            float(scores.min()),

        "score_std":
            float(scores.std()),

        # --------------------------
        # Structural probabilities
        # --------------------------

        "p_duplicate_mean":
            float(p_dup.mean()),

        "p_duplicate_max":
            float(p_dup.max()),

        "p_merged_mean":
            float(p_merge.mean()),

        "p_merged_max":
            float(p_merge.max()),

        "high_duplicate_count":
            int((p_dup >= 0.5).sum()),

        "high_merged_count":
            int((p_merge >= 0.5).sum()),

        # --------------------------
        # Size
        # --------------------------

        "area_mean":
            float(areas.mean()),

        "area_median":
            float(np.median(areas)),

        "area_max":
            float(areas.max()),

        "area_min":
            float(areas.min()),

        "area_std":
            float(areas.std()),

        "area_max_over_median":
            float(
                areas.max()
                /
                max(
                    np.median(areas),
                    1e-9
                )
            ),

        "exemplar_ratio_mean":
            float(
                exemplar_ratio.mean()
            ),

        "exemplar_ratio_median":
            float(
                np.median(
                    exemplar_ratio
                )
            ),

        # --------------------------
        # Internal overlap
        # --------------------------

        "pair_iou_mean":
            float(
                pair_ious.mean()
            )
            if len(pair_ious)
            else 0.0,

        "pair_iou_max":
            float(
                pair_ious.max()
            )
            if len(pair_ious)
            else 0.0,

        "pair_iou_sum":
            float(
                pair_ious.sum()
            )
            if len(pair_ious)
            else 0.0,

        # --------------------------
        # Spatial spread
        # --------------------------

        "center_spread_x_norm":
            float(
                spread_x
                /
                max(W, 1)
            ),

        "center_spread_y_norm":
            float(
                spread_y
                /
                max(H, 1)
            ),

        "union_bbox_area_norm":
            float(
                union_bbox_area
                /
                max(W * H, 1)
            ),
    }


FEATURES = [

    "component_size",

    "score_mean",
    "score_max",
    "score_min",
    "score_std",

    "p_duplicate_mean",
    "p_duplicate_max",

    "p_merged_mean",
    "p_merged_max",

    "high_duplicate_count",
    "high_merged_count",

    "area_mean",
    "area_median",
    "area_max",
    "area_min",
    "area_std",

    "area_max_over_median",

    "exemplar_ratio_mean",
    "exemplar_ratio_median",

    "pair_iou_mean",
    "pair_iou_max",
    "pair_iou_sum",

    "center_spread_x_norm",
    "center_spread_y_norm",

    "union_bbox_area_norm",
]


# ============================================================
# Build labelled component dataset
# ============================================================

def make_component_dataset(
    proposals,
    annotations,
    iou_threshold,
    iom_threshold
):

    rows = []

    for file_name, g0 in proposals.groupby(
        "file_name",
        sort=False
    ):

        g = (
            g0
            .reset_index(drop=True)
            .copy()
        )

        ann = annotations[
            str(file_name)
        ]

        gt_points = [
            tuple(p)
            for p in ann["points"]
        ]

        H = ann.get("H")
        W = ann.get("W")

        if H is None or W is None:

            raise RuntimeError(
                f"H/W missing for {file_name}"
            )

        comps = build_components(
            g,
            iou_threshold,
            iom_threshold
        )

        # -------------------------------------------
        # First create feature records
        # -------------------------------------------

        comp_records = []

        for cid, indices in enumerate(comps):

            features = component_features(
                g,
                indices,
                W,
                H
            )

            rec = {
                "file_name":
                    file_name,

                "component_id":
                    cid,

                **features,

                "_indices":
                    indices,
            }

            comp_records.append(
                rec
            )

        # -------------------------------------------
        # Assign every covered GT point to exactly
        # ONE component.
        #
        # If multiple components cover it, select
        # component containing highest-score box.
        #
        # This prevents GT double counting.
        # -------------------------------------------

        labels = {
            cid: 0
            for cid in range(
                len(comp_records)
            )
        }

        for point in gt_points:

            candidates = []

            for cid, rec in enumerate(
                comp_records
            ):

                indices = rec["_indices"]

                best_score = None

                for idx in indices:

                    r = g.iloc[idx]

                    b = (
                        r["x0"],
                        r["y0"],
                        r["x1"],
                        r["y1"]
                    )

                    if contains_point(
                        b,
                        point
                    ):

                        s = float(
                            r["score"]
                        )

                        if (
                            best_score is None
                            or
                            s > best_score
                        ):
                            best_score = s

                if best_score is not None:

                    candidates.append(
                        (
                            best_score,
                            cid
                        )
                    )

            if candidates:

                candidates.sort(
                    reverse=True
                )

                chosen = (
                    candidates[0][1]
                )

                labels[chosen] += 1

        # -------------------------------------------
        # Save
        # -------------------------------------------

        for cid, rec in enumerate(
            comp_records
        ):

            rec.pop("_indices")

            rec["cardinality_gt"] = (
                labels[cid]
            )

            rec["image_gt_count"] = (
                len(gt_points)
            )

            rows.append(rec)

    return pd.DataFrame(rows)


# ============================================================
# OOF component regression
# ============================================================

def evaluate_components(
    comp_df,
    image_gt
):

    groups = (
        comp_df["file_name"]
        .astype(str)
        .to_numpy()
    )

    unique_images = (
        np.unique(groups)
    )

    n_splits = min(
        5,
        len(unique_images)
    )

    gkf = GroupKFold(
        n_splits=n_splits
    )

    Xdf = (
        comp_df[FEATURES]
        .apply(
            pd.to_numeric,
            errors="coerce"
        )
        .replace(
            [np.inf, -np.inf],
            np.nan
        )
    )

    y = (
        comp_df["cardinality_gt"]
        .to_numpy(float)
    )

    pred = np.zeros(
        len(comp_df),
        dtype=float
    )

    for fold, (tr, va) in enumerate(
        gkf.split(
            Xdf,
            y,
            groups
        )
    ):

        medians = (
            Xdf.iloc[tr]
            .median()
            .fillna(0)
        )

        Xtr = (
            Xdf.iloc[tr]
            .fillna(medians)
            .to_numpy(float)
        )

        Xva = (
            Xdf.iloc[va]
            .fillna(medians)
            .to_numpy(float)
        )

        model = RandomForestRegressor(

            n_estimators=500,

            max_depth=10,

            min_samples_leaf=2,

            max_features="sqrt",

            random_state=1000 + fold,

            n_jobs=-1,
        )

        model.fit(
            Xtr,
            y[tr]
        )

        pred[va] = model.predict(
            Xva
        )

    comp_df = comp_df.copy()

    comp_df["oof_cardinality_raw"] = (
        np.clip(
            pred,
            0,
            None
        )
    )

    comp_df["oof_cardinality_round"] = (
        np.rint(
            comp_df[
                "oof_cardinality_raw"
            ]
        )
        .clip(lower=0)
        .astype(int)
    )

    raw_by_image = (
        comp_df
        .groupby("file_name")[
            "oof_cardinality_raw"
        ]
        .sum()
    )

    round_by_image = (
        comp_df
        .groupby("file_name")[
            "oof_cardinality_round"
        ]
        .sum()
    )

    oracle_by_image = (
        comp_df
        .groupby("file_name")[
            "cardinality_gt"
        ]
        .sum()
    )

    result = image_gt.copy()

    result["component_raw_count"] = (
        result["file_name"]
        .map(raw_by_image)
        .fillna(0)
    )

    result["component_round_count"] = (
        result["file_name"]
        .map(round_by_image)
        .fillna(0)
    )

    result["component_coverage_oracle"] = (
        result["file_name"]
        .map(oracle_by_image)
        .fillna(0)
    )

    return comp_df, result


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--scores_csv",
        required=True
    )

    parser.add_argument(
        "--annotation",
        required=True
    )

    parser.add_argument(
        "--per_image",
        required=True
    )

    parser.add_argument(
        "--out",
        default=(
            "outputs/pecv_countgd_baseline/"
            "component_cardinality_oof"
        )
    )

    args = parser.parse_args()

    proposals = pd.read_csv(
        args.scores_csv
    )

    image_gt = pd.read_csv(
        args.per_image
    )

    with open(
        args.annotation,
        "r"
    ) as f:

        annotations = json.load(f)

    out = Path(args.out)

    out.mkdir(
        parents=True,
        exist_ok=True
    )

    configs = [

        # iou_threshold, iom_threshold

        (0.02, 0.50),

        (0.05, 0.50),

        (0.10, 0.50),

        (0.20, 0.50),
    ]

    summary = []

    baseline = metrics(

        image_gt["gt_count"],

        image_gt["pred_count"]
    )

    summary.append({

        "config":
            "BASELINE",

        **baseline
    })

    for iou_thr, iom_thr in configs:

        print()
        print("=" * 100)

        print(
            f"BUILD COMPONENTS "
            f"IoU>={iou_thr} "
            f"or IoM>={iom_thr}"
        )

        print("=" * 100)

        comp = make_component_dataset(

            proposals,

            annotations,

            iou_thr,

            iom_thr
        )

        comp, image_result = (
            evaluate_components(
                comp,
                image_gt
            )
        )

        raw_m = metrics(

            image_result["gt_count"],

            image_result[
                "component_raw_count"
            ]
        )

        round_m = metrics(

            image_result["gt_count"],

            image_result[
                "component_round_count"
            ]
        )

        oracle_m = metrics(

            image_result["gt_count"],

            image_result[
                "component_coverage_oracle"
            ]
        )

        print(
            "Components:",
            len(comp)
        )

        print(
            "Mean component size:",
            comp[
                "component_size"
            ].mean()
        )

        print(
            "Max component size:",
            comp[
                "component_size"
            ].max()
        )

        print()

        print(
            "OOF RAW:",
            raw_m
        )

        print(
            "OOF ROUND:",
            round_m
        )

        print(
            "COMPONENT COVERAGE ORACLE:",
            oracle_m
        )

        tag = (
            f"iou_{iou_thr:.2f}"
            f"_iom_{iom_thr:.2f}"
        )

        comp.to_csv(

            out
            /
            f"components_{tag}.csv",

            index=False
        )

        image_result.to_csv(

            out
            /
            f"per_image_{tag}.csv",

            index=False
        )

        summary.append({

            "config":
                tag + "_raw",

            **raw_m
        })

        summary.append({

            "config":
                tag + "_round",

            **round_m
        })

        summary.append({

            "config":
                tag + "_oracle",

            **oracle_m
        })

    summary_df = pd.DataFrame(
        summary
    )

    summary_df.to_csv(

        out
        /
        "summary.csv",

        index=False
    )

    print()
    print("=" * 100)
    print("FINAL SUMMARY")
    print("=" * 100)

    print(
        summary_df
        .sort_values(
            ["MAE", "RMSE"]
        )
        .to_string(
            index=False
        )
    )

    print()
    print(
        "IMPORTANT: đây vẫn là "
        "image-grouped OOF development diagnostic."
    )

    print(
        "Không freeze graph thresholds "
        "trên TEST."
    )

    print()
    print("DONE")


if __name__ == "__main__":
    main()
