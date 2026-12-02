#!/usr/bin/env python3
"""
P15-10B: TRAIN-only category-disjoint synthetic stress.

Frozen CountGD++.
2x2 and 3x3 mosaics.
Original source image used as exemplar reference.
GT points transformed exactly.

FIT categories only.
No VAL / TEST / model training.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data/fscd147/FSC147_384_V2"
IMAGES = DATA / "images_384_VarV2"
ANNOT = DATA / "annotations/annotation_FSC147_384.json"

GRAPH = (
    ROOT / "generated/fsc147_instance_set_supervision/"
    "train/relation_graph_images.csv"
)

COUNTGD = ROOT / "third_party/CountGDPlusPlus"

CKPT = COUNTGD / "checkpoints/countgd_plusplus.pth"

BASE = (
    ROOT / "outputs/joint_semantic_counting_v1/"
    "p15_10b_synthetic_stress_pilot_v1"
)

REF_SCRIPT = (
    ROOT / "scripts/p15_08a_multiscale_train_pilot_v1.py"
)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True,
                  allow_nan=False)
    os.replace(tmp, path)


def select_sources(g, ann, n_cats, seed):
    eligible = g[g["gt_count"].between(25, 95)].copy()

    valid = []
    for _, r in eligible.iterrows():
        name = str(r["file_name"])
        if name not in ann or not (IMAGES / name).is_file():
            continue
        a = ann[name]
        if (len(a.get("points", [])) != int(r["gt_count"])
            or len(a.get("box_examples_coordinates", [])) < 3):
            continue
        valid.append(int(r["graph_id"]))

    pool = g.iloc[valid].copy()

    cats = np.asarray(sorted(pool["query"].unique()))
    rng = np.random.default_rng(1510)
    rng.shuffle(cats)

    n_hold = max(2, round(len(cats) * 0.25))
    hold_cats = set(cats[:n_hold])
    fit_cats = set(cats[n_hold:])

    assert len(cats) == 81
    assert len(fit_cats) == 61
    assert len(hold_cats) == 20
    assert not (fit_cats & hold_cats)

    selected_cats = np.random.default_rng(seed).permutation(
        sorted(fit_cats)
    )[:n_cats]

    rows = []
    for cat in selected_cats:
        subset = pool[pool["query"] == cat].copy()
        subset["distance"] = (
            subset["gt_count"] - 60
        ).abs()

        r = subset.sort_values(
            ["distance", "graph_id"]
        ).iloc[0]

        rows.append({
            "graph_id": int(r["graph_id"]),
            "query": str(r["query"]),
            "file_name": str(r["file_name"]),
            "source_gt": int(r["gt_count"]),
            "source_native": int(r["baseline_count"]),
        })

    assert len(rows) == n_cats
    assert len({x["query"] for x in rows}) == n_cats

    return rows, hold_cats


def make_mosaic(image, points, k):
    width, height = image.size

    pts = np.asarray(points, dtype=np.float64)

    assert pts.ndim == 2
    assert pts.shape[1] >= 2
    pts = pts[:, :2]

    assert len(pts) > 0
    assert np.isfinite(pts).all()
    assert np.all((pts[:, 0] >= 0) & (pts[:, 0] <= width))
    assert np.all((pts[:, 1] >= 0) & (pts[:, 1] <= height))

    mosaic = Image.new("RGB", (width, height))
    transformed = []

    for row in range(k):
        for col in range(k):
            x0 = round(col * width / k)
            x1 = round((col + 1) * width / k)
            y0 = round(row * height / k)
            y1 = round((row + 1) * height / k)

            tw, th = x1 - x0, y1 - y0
            assert tw > 0 and th > 0

            tile = image.resize(
                (tw, th),
                Image.Resampling.BICUBIC
            )

            mosaic.paste(tile, (x0, y0))

            xy = pts.copy()
            xy[:, 0] = x0 + xy[:, 0] * tw / width
            xy[:, 1] = y0 + xy[:, 1] * th / height

            assert np.all(
                (xy[:, 0] >= x0 - 1e-6) &
                (xy[:, 0] <= x1 + 1e-6)
            )
            assert np.all(
                (xy[:, 1] >= y0 - 1e-6) &
                (xy[:, 1] <= y1 + 1e-6)
            )

            transformed.append(xy)

    target = np.concatenate(transformed, axis=0)

    assert len(target) == len(pts) * k * k
    assert np.isfinite(target).all()

    return mosaic, target


def proposal_diagnostics(boxes, points):
    pts = np.asarray(points, dtype=np.float64)
    boxes = np.asarray(boxes, dtype=np.float64)

    covered = np.zeros(len(pts), dtype=bool)
    multi = 0
    maximum = 0

    for start in range(0, len(boxes), 128):
        b = boxes[start:start + 128]

        inside = (
            (pts[None, :, 0] >= b[:, None, 0])
            & (pts[None, :, 0] <= b[:, None, 2])
            & (pts[None, :, 1] >= b[:, None, 1])
            & (pts[None, :, 1] <= b[:, None, 3])
        )

        covered |= inside.any(axis=0)
        per_box = inside.sum(axis=1)

        multi += int((per_box > 1).sum())

        if len(per_box):
            maximum = max(maximum, int(per_box.max()))

    return {
        "covered_gt": int(covered.sum()),
        "multi_gt_nodes": multi,
        "max_gt_per_box": maximum,
    }


def load_reference():
    spec = importlib.util.spec_from_file_location(
        "p15_08a_ref", REF_SCRIPT
    )
    assert spec and spec.loader

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--n-cats", type=int, default=6)
    ap.add_argument("--seed", type=int, default=1511)
    args = ap.parse_args()

    assert 1 <= args.n_cats <= 61

    for p in (GRAPH, ANNOT, CKPT, REF_SCRIPT):
        assert p.is_file(), f"Missing: {p}"

    g = pd.read_csv(GRAPH).sort_values(
        "graph_id"
    ).reset_index(drop=True)

    assert len(g) == 3659
    assert np.array_equal(
        g["graph_id"].to_numpy(int),
        np.arange(len(g))
    )

    g["query"] = (
        g["query"].astype(str).str.lower().str.strip()
    )

    ann = json.loads(ANNOT.read_text())

    selected, hold_cats = select_sources(
        g, ann, args.n_cats, args.seed
    )

    print("=" * 76)
    print("P15-10B — TRAIN-ONLY SYNTHETIC CARDINALITY STRESS")
    print("=" * 76)
    print("FIT categories selected:", len(selected))
    print("HELDOUT categories untouched:", len(hold_cats))

    for r in selected:
        print(
            f"id={r['graph_id']:4d} "
            f"query={r['query']:18s} "
            f"GT={r['source_gt']:3d} "
            f"2x2={4*r['source_gt']:4d} "
            f"3x3={9*r['source_gt']:4d}"
        )

    # CPU validation of every transformed GT point.
    for r in selected:
        with Image.open(IMAGES / r["file_name"]) as im:
            original = im.convert("RGB")

        points = ann[r["file_name"]]["points"]
        assert len(points) == r["source_gt"]

        for k in (2, 3):
            _, target = make_mosaic(original, points, k)
            assert len(target) == k*k*r["source_gt"]

    print("[GT TRANSFORM] PASS")

    if args.preflight:
        print("P15-10B PREFLIGHT PASS")
        print("NO GPU / NO FILE WRITES")
        return

    import torch

    assert torch.cuda.is_available(), "CUDA required"

    output = BASE / f"fit{args.n_cats}_seed{args.seed}"

    contract = {
        "version": 1,
        "selected": selected,
        "seed": args.seed,
        "n_cats": args.n_cats,
        "variants": [2, 3],
        "resize": "bicubic",
        "threshold": 0.23,
        "graph_sha256": sha(GRAPH),
        "annotation_sha256": sha(ANNOT),
        "checkpoint_size": CKPT.stat().st_size,
        "checkpoint_mtime_ns": CKPT.stat().st_mtime_ns,
    }

    contract_path = output / "contract.json"

    if output.exists():
        assert args.resume, "Output exists: use --resume"
        assert contract_path.is_file()
        assert json.loads(contract_path.read_text()) == contract, (
            "Resume contract mismatch"
        )
    else:
        output.mkdir(parents=True)
        atomic_json(contract_path, contract)

    ref = load_reference()

    sys.path.insert(0, str(ROOT / "scripts"))
    import audit_decoder_query_embeddings as audit

    app = audit.countgd_app

    device = app.get_device()
    cfg = app.get_args_parser().parse_args([])

    cwd = os.getcwd()
    try:
        os.chdir(COUNTGD)
        cfg.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )
        model, transform = app.build_model_and_transforms(cfg)
    finally:
        os.chdir(cwd)

    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)

    hook = model.class_embed[-1].register_forward_pre_hook(
        audit.decoder_hook
    )

    previous = app.get_boxes_from_prediction
    app.get_boxes_from_prediction = audit.capture_raw_prediction

    try:
        for r in selected:
            name = r["file_name"]
            with Image.open(IMAGES / name) as im:
                original = im.convert("RGB")

            prompts = audit.make_positive_prompts(
                original, ann[name]
            )

            for k in (2, 3):
                dest = output / (
                    f"graph_{r['graph_id']:05d}_k{k}.json"
                )

                if dest.exists():
                    old = json.loads(dest.read_text())
                    assert old["status"] == "PASS"
                    assert old["source_id"] == r["graph_id"]
                    assert old["k"] == k
                    print(
                        f"[SKIP] id={r['graph_id']} k={k}",
                        flush=True
                    )
                    continue

                mosaic, points = make_mosaic(
                    original, ann[name]["points"], k
                )

                stdout = io.StringIO()
                start = time.perf_counter()

                try:
                    with contextlib.redirect_stdout(stdout):
                        boxes, raw, retained = ref.raw_inference(
                            audit, app, model, transform,
                            device, mosaic, r["query"],
                            prompts, 0.23
                        )
                except Exception:
                    print(stdout.getvalue()[-2500:])
                    raise

                if torch.cuda.is_available():
                    torch.cuda.synchronize()

                elapsed = time.perf_counter() - start

                assert raw == 900
                assert len(boxes) == retained
                assert 0 <= retained <= raw

                diagnostics = proposal_diagnostics(
                    boxes, points
                )

                result = {
                    "status": "PASS",
                    "source_id": r["graph_id"],
                    "source_file": name,
                    "query": r["query"],
                    "k": k,
                    "source_gt": r["source_gt"],
                    "synthetic_gt": len(points),
                    "raw_queries": raw,
                    "retained_count": retained,
                    "gt_native_ratio": (
                        len(points) / max(retained, 1)
                    ),
                    "saturated": retained == 900,
                    "elapsed_seconds": elapsed,
                    **diagnostics,
                }

                atomic_json(dest, result)

                print(
                    f"[DONE] id={r['graph_id']} k={k} "
                    f"GT={len(points)} native={retained} "
                    f"ratio={result['gt_native_ratio']:.3f} "
                    f"covered={result['covered_gt']} "
                    f"multi={result['multi_gt_nodes']} "
                    f"maxGTbox={result['max_gt_per_box']}",
                    flush=True,
                )
    finally:
        hook.remove()
        app.get_boxes_from_prediction = previous
        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()

    rows = []
    for r in selected:
        for k in (2, 3):
            path = output / (
                f"graph_{r['graph_id']:05d}_k{k}.json"
            )
            assert path.is_file(), path
            rows.append(json.loads(path.read_text()))

    df = pd.DataFrame(rows)
    assert len(df) == args.n_cats * 2

    print("\n[1] SYNTHETIC STRESS RESULTS")

    cols = [
        "source_id", "query", "k",
        "synthetic_gt", "retained_count",
        "gt_native_ratio", "covered_gt",
        "multi_gt_nodes", "max_gt_per_box",
    ]

    print(df[cols].to_string(
        index=False, float_format=lambda x: f"{x:.3f}"
    ))

    stress = (
        (df["retained_count"] < 900)
        & (df["gt_native_ratio"] >= 1.5)
    )

    print("\n[2] MECHANISM CHECK")
    print("Synthetic cases:", len(df))
    print("Non-saturated GT/native >=1.5:", int(stress.sum()))
    print("Non-saturated GT/native >=2:", int((
        (df["retained_count"] < 900)
        & (df["gt_native_ratio"] >= 2)
    ).sum()))
    print("Cases with multi-GT proposals:",
          int((df["multi_gt_nodes"] > 0).sum()))
    print("Max GT points in one box:",
          int(df["max_gt_per_box"].max()))

    print("\n[3] COUNTING ERROR")
    for k, x in df.groupby("k"):
        error = (
            x["retained_count"] - x["synthetic_gt"]
        ).to_numpy(float)

        print(
            f"{k}x{k}: n={len(x)} "
            f"MAE={np.abs(error).mean():.3f} "
            f"RMSE={np.sqrt(np.mean(error**2)):.3f}"
        )

    print("\nP15-10B COMPLETE")
    print("FIT CATEGORIES ONLY / NO TRAINING / NO VAL / NO TEST")


if __name__ == "__main__":
    main()
