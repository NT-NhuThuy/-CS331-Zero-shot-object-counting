#!/usr/bin/env python3
"""P16-05: 2x2 geometry-only signed residual baseline."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth

BASE = ROOT / "outputs/joint_semantic_counting_v1"
P08 = BASE / "p15_08c_multiscale_replication_v1/pilot"
D9 = BASE / "p15_12d9_fresh_natural_safety_v1"
OUT = BASE / "p16_05_geometry_ridge_gcv_v1"

GRID = 2
ALPHA = 100.0

FEATURES = [
    "log_tile_boxes",
    "log_full_boxes",
    "relative_box_density",
    "mean_box_area",
    "max_box_area",
    "p90_box_area",
    "large_box_fraction",
    "spill20_fraction",
    "is_empty",
    "tile_row",
    "tile_col",
]


def owner(xy, W, H, k=2):
    xe = np.array(
        [round(i * W / k) for i in range(k + 1)]
    )
    ye = np.array(
        [round(i * H / k) for i in range(k + 1)]
    )

    c = np.searchsorted(
        xe[1:-1], xy[:, 0], side="right"
    )
    r = np.searchsorted(
        ye[1:-1], xy[:, 1], side="right"
    )

    return r*k+c, xe, ye


def load_cases():
    graph = pd.read_csv(synth.GRAPH)
    graph = graph.set_index("graph_id")

    contract08 = json.loads(
        (P08 / "contract.json").read_text()
    )
    contract09 = json.loads(
        (D9 / "contract.json").read_text()
    )

    ids08 = [
        int(i) for i in contract08["selected_ids"]
    ]
    ids09 = [
        int(c["id"]) for c in contract09["cases"]
    ]

    assert len(ids08) == 20
    assert len(ids09) == 12
    assert len(set(ids08 + ids09)) == 32

    cases = []

    for source, ids in (
        ("P08", ids08),
        ("D9", ids09),
    ):
        for gid in ids:
            r = graph.loc[gid]

            full = int(r["baseline_count"])

            # Saturation handled separately.
            if full >= 900:
                assert full == 900
                continue

            if source == "P08":
                path = (
                    P08 / f"graph_{gid:05d}_boxes.npz"
                )
                key = "full_boxes"
            else:
                path = D9 / f"full_{gid:05d}.npz"
                key = "boxes"

            cases.append({
                "source": source,
                "id": gid,
                "query": str(r["query"]).strip().lower(),
                "file": str(r["file_name"]),
                "gt": int(r["gt_count"]),
                "full": full,
                "path": path,
                "key": key,
            })

    assert len(cases) == 27
    return cases


def build_dataset(cases):
    ann = json.loads(synth.ANNOT.read_text())

    rows = []

    for case in cases:
        filename = case["file"]

        with Image.open(
            synth.IMAGES / filename
        ) as im:
            W, H = im.size

        points = np.asarray(
            ann[filename]["points"],
            dtype=np.float64
        )[:, :2]

        with np.load(
            case["path"], allow_pickle=False
        ) as z:
            boxes = np.asarray(
                z[case["key"]], dtype=np.float64
            )

        GT = case["gt"]
        F = case["full"]

        assert len(points) == GT
        assert boxes.shape == (F, 4)
        assert np.isfinite(boxes).all()
        assert np.isfinite(points).all()

        centers = (
            boxes[:, :2] + boxes[:, 2:]
        ) / 2

        point_owner, xe, ye = owner(points, W, H)
        box_owner, _, _ = owner(centers, W, H)

        gt_count = np.bincount(
            point_owner, minlength=4
        )
        box_count = np.bincount(
            box_owner, minlength=4
        )

        assert gt_count.sum() == GT
        assert box_count.sum() == F

        for tid in range(4):
            rr, cc = divmod(tid, 2)

            x0, x1 = xe[cc], xe[cc+1]
            y0, y1 = ye[rr], ye[rr+1]

            b = boxes[box_owner == tid]
            n = len(b)
            tile_area = (x1-x0)*(y1-y0)

            if n:
                bw = np.maximum(
                    b[:, 2] - b[:, 0], 0
                )
                bh = np.maximum(
                    b[:, 3] - b[:, 1], 0
                )

                area = bw*bh
                normalized = area / tile_area

                iw = np.maximum(
                    np.minimum(b[:, 2], x1)
                    - np.maximum(b[:, 0], x0),
                    0
                )
                ih = np.maximum(
                    np.minimum(b[:, 3], y1)
                    - np.maximum(b[:, 1], y0),
                    0
                )

                spill = np.zeros(n)
                valid = area > 1e-9

                spill[valid] = 1 - np.clip(
                    iw[valid]*ih[valid]
                    / area[valid],
                    0, 1
                )

                mean_area = float(
                    normalized.mean()
                )
                max_area = float(
                    normalized.max()
                )
                p90_area = float(
                    np.quantile(normalized, 0.9)
                )
                large_fraction = float(
                    (normalized >= 0.25).mean()
                )
                spill_fraction = float(
                    (spill > 0.20).mean()
                )
            else:
                mean_area = 0.0
                max_area = 0.0
                p90_area = 0.0
                large_fraction = 0.0
                spill_fraction = 0.0

            # Inference-only features.
            features = [
                np.log1p(n),
                np.log1p(F),
                n / max(F, 1),
                mean_area,
                max_area,
                p90_area,
                large_fraction,
                spill_fraction,
                float(n == 0),
                float(rr),
                float(cc),
            ]

            # GT appears only in the training target.
            residual = (
                int(gt_count[tid])
                - int(box_count[tid])
            )

            row = {
                "source": case["source"],
                "id": case["id"],
                "query": case["query"],
                "tile": tid,
                "gt": GT,
                "full": F,
                "target_residual": residual,
            }

            row.update(dict(zip(FEATURES, features)))
            rows.append(row)

    df = pd.DataFrame(rows)

    assert len(df) == len(cases)*4
    assert np.isfinite(
        df[FEATURES].to_numpy()
    ).all()

    for case in cases:
        x = df[df["id"] == case["id"]]
        assert len(x) == 4
        assert int(x["target_residual"].sum()) == (
            case["gt"] - case["full"]
        )

    return df


def evaluate(records, label):
    if not records:
        print(f"{label:15s} n=0")
        return

    base = np.array([
        abs(x["full"]-x["gt"])
        for x in records
    ])
    pred = np.array([
        abs(x["pred"]-x["gt"])
        for x in records
    ])

    print(
        f"{label:15s} n={len(records):2d} "
        f"FullMAE={base.mean():8.3f} "
        f"RidgeMAE={pred.mean():8.3f} "
        f"FullRMSE={np.sqrt(np.mean(base**2)):8.3f} "
        f"RidgeRMSE={np.sqrt(np.mean(pred**2)):8.3f} "
        f"HELP={int((pred<base).sum())} "
        f"HARM={int((pred>base).sum())} "
        f"SAME={int((pred==base).sum())}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    cases = load_cases()
    df = build_dataset(cases)

    groups = df["query"].to_numpy()
    unique_categories = len(set(groups))

    print("="*77)
    print("P16-05 — GEOMETRY-ONLY SIGNED RESIDUAL RIDGE")
    print("2x2 / NATURAL TRAIN / CATEGORY-HELD-OUT GROUPKFOLD")
    print("="*77)

    print("Images:", len(cases))
    print("Tile samples:", len(df))
    print("Unique categories:", unique_categories)
    print("Saturated images excluded:", 5)
    print("Features:", len(FEATURES))
    print("Ridge alpha:", ALPHA)

    assert unique_categories >= 5

    if args.preflight:
        print("P16-05 PREFLIGHT PASS")
        print("NO MODEL FIT / NO OUTPUT WRITES")
        return

    X = df[FEATURES].to_numpy(dtype=float)
    y = df["target_residual"].to_numpy(
        dtype=float
    )

    pred_r = np.full(len(df), np.nan)

    cv = GroupKFold(n_splits=5)

    for fold, (tr, te) in enumerate(
        cv.split(X, y, groups), start=1
    ):
        train_groups = set(groups[tr])
        test_groups = set(groups[te])

        assert not (
            train_groups & test_groups
        )

        model = make_pipeline(
            StandardScaler(),
            Ridge(alpha=ALPHA)
        )

        model.fit(X[tr], y[tr])
        pred_r[te] = model.predict(X[te])

        print(
            f"[FOLD] {fold} "
            f"train_tiles={len(tr)} "
            f"test_tiles={len(te)} "
            f"test_categories={len(test_groups)}"
        )

    assert np.isfinite(pred_r).all()

    df["pred_residual"] = pred_r

    results = []

    for case in cases:
        d = df[df["id"] == case["id"]]

        correction = float(
            d["pred_residual"].sum()
        )

        pred = max(
            0,
            int(np.rint(case["full"] + correction))
        )

        results.append({
            "source": case["source"],
            "id": case["id"],
            "query": case["query"],
            "gt": case["gt"],
            "full": case["full"],
            "correction": correction,
            "pred": pred,
        })

    print("\n[1] CATEGORY-HELD-OUT RESULTS")

    evaluate(results, "ALL NON-SAT")
    evaluate([
        x for x in results
        if abs(x["full"]-x["gt"]) <= 5
    ], "FULL AE<=5")
    evaluate([
        x for x in results
        if x["full"] < x["gt"]
    ], "UNDERCOUNT")
    evaluate([
        x for x in results
        if x["full"] > x["gt"]
    ], "OVERCOUNT")

    print("\n[2] PER-IMAGE RESULTS")

    for x in results:
        before = abs(x["full"]-x["gt"])
        after = abs(x["pred"]-x["gt"])

        print(
            f"id={x['id']:4d} "
            f"{x['query'][:17]:17s} "
            f"GT={x['gt']:4d} "
            f"Full={x['full']:4d} "
            f"Ridge={x['pred']:4d} "
            f"corr={x['correction']:+8.2f} "
            f"AE={before:3d}->{after:3d}"
        )

    OUT.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(results).to_csv(
        OUT / "category_heldout_predictions.csv",
        index=False
    )

    df.to_csv(
        OUT / "tile_predictions.csv",
        index=False
    )

    spec = {
        "version": "P16-05-GEOMETRY-RIDGE-V1",
        "grid": GRID,
        "alpha": ALPHA,
        "cv": "GroupKFold-5-by-query",
        "features": FEATURES,
        "image_ids": [x["id"] for x in cases],
        "exclude_saturated": True,
        "no_reserved_val_test": True,
    }

    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == spec
    else:
        synth.atomic_json(cp, spec)

    print("\nP16-05 COMPLETE")
    print("EXPLORATORY CATEGORY-HELD-OUT TRAIN CV")
    print("NO RESERVED / NO VAL / NO TEST")
    print("NO NEURAL NETWORK TRAINING")


if __name__ == "__main__":
    main()
