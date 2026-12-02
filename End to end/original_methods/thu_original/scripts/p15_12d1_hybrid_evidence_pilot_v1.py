#!/usr/bin/env python3
"""P15-12D1: frozen CountGD hybrid evidence pilot, DEV only."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth
import p15_11c1_fresh_fit_router_v1 as cache
import audit_decoder_query_embeddings as audit

BASE = R / "outputs/joint_semantic_counting_v1"
D0 = BASE / "p15_12d0_hybrid_protocol_v1/manifest.json"
OUT = BASE / "p15_12d1_hybrid_evidence_pilot_v1"

D0_SHA = (
    "74971fbbcc17ea4d92c4bdfba5d8c346"
    "d0d04ff0d2aea475694009268c2f8923"
)

OLD_IDS = {
    41, 97, 129, 130, 137, 145, 443, 751,
    1303, 1377, 1486, 2155, 2650, 2682,
    3306, 3367, 3411, 3495, 3548, 3628
}


def select_cases():
    assert D0.is_file(), "P15-12D0 manifest missing"
    assert synth.sha(D0) == D0_SHA, "D0 manifest changed"

    m = json.loads(D0.read_text())
    assert m["version"] == "P15-12D0-LOCKED-V1"
    assert m["graph_sha256"] == synth.sha(synth.GRAPH)
    assert m["annotation_sha256"] == synth.sha(synth.ANNOT)

    dev, reserved = m["dev"], m["reserved"]
    assert (len(dev), len(reserved)) == (30, 15)

    devcats = {x["query"] for x in dev}
    assert len(devcats) == 30
    assert not (devcats & {x["query"] for x in reserved})
    assert not (
        devcats & set(m["old_heldout_categories"])
    )

    ann = json.loads(synth.ANNOT.read_text())

    def valid(name, gt):
        a = ann.get(name)
        return (
            a is not None
            and (synth.IMAGES / name).is_file()
            and len(a.get("points", [])) == gt
            and len(a.get("box_examples_coordinates", [])) >= 3
        )

    # Four deterministic synthetic development sources.
    syn = sorted(
        dev, key=lambda x: (-int(x["gt"]), int(x["id"]))
    )[:4]

    assert all(
        valid(x["file"], int(x["gt"])) for x in syn
    )

    cases = [
        dict(x, kind="synthetic", k=3, native=None)
        for x in syn
    ]
    used = {x["query"] for x in cases}

    # Natural TRAIN controls: fresh images, DEV categories.
    g = pd.read_csv(synth.GRAPH)
    g["query"] = (
        g["query"].astype(str).str.lower().str.strip()
    )
    g["gap"] = g["gt_count"] - g["baseline_count"]

    g = g[
        g["query"].isin(devcats)
        & ~g["graph_id"].isin(OLD_IDS)
        & g["baseline_count"].between(100, 899)
    ].copy()

    g = g[
        g.apply(
            lambda r: valid(
                str(r["file_name"]),
                int(r["gt_count"])
            ),
            axis=1
        )
    ]

    for label in ("over", "stable"):
        if label == "over":
            pool = g[g["gap"] <= -25].sort_values(
                ["gap", "graph_id"]
            )
        else:
            pool = g[g["gap"].abs() <= 5].sort_values(
                ["gt_count", "graph_id"],
                ascending=[False, True]
            )

        picked = 0

        for _, r in pool.iterrows():
            cat = str(r["query"])
            if cat in used:
                continue

            cases.append({
                "id": int(r["graph_id"]),
                "query": cat,
                "file": str(r["file_name"]),
                "gt": int(r["gt_count"]),
                "native": int(r["baseline_count"]),
                "kind": label,
                "k": 2
            })

            used.add(cat)
            picked += 1

            if picked == 2:
                break

        assert picked == 2, (
            f"Not enough DEV controls for {label}"
        )

    assert len(cases) == 8
    assert len({x["query"] for x in cases}) == 8
    assert {x["query"] for x in cases} <= devcats

    return cases, ann


def split_evidence(full, regional):
    """
    Count full boxes containing >=2 regional centers
    from proposals at most 25% of the full-box area.
    Inference-only geometry; not a correctness label.
    """
    if not len(full) or not len(regional):
        return 0

    c = (regional[:, :2] + regional[:, 2:]) / 2

    fa = np.prod(
        np.maximum(full[:, 2:] - full[:, :2], 0),
        axis=1
    )
    ra = np.prod(
        np.maximum(
            regional[:, 2:] - regional[:, :2], 0
        ),
        axis=1
    )

    inside = (
        (c[None, :, 0] >= full[:, None, 0])
        & (c[None, :, 0] <= full[:, None, 2])
        & (c[None, :, 1] >= full[:, None, 1])
        & (c[None, :, 1] <= full[:, None, 3])
    )

    small = ra[None, :] <= 0.25 * fa[:, None]

    return int(
        ((inside & small).sum(axis=1) >= 2).sum()
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preflight", action="store_true")
    args = p.parse_args()

    cases, ann = select_cases()

    print("=" * 72)
    print("P15-12D1 — HYBRID EVIDENCE PILOT / DEV ONLY")
    print("4 SYNTHETIC / 2 NATURAL OVER / 2 NATURAL STABLE")
    print("=" * 72)

    for x in cases:
        print(
            f"{x['kind']:9s} id={x['id']:4d} "
            f"{x['query']:20s} "
            f"GT={x['gt']:3d} k={x['k']}"
        )

    print(
        "Expected inference calls:",
        sum(1 + x["k"]**2 for x in cases)
    )

    if args.preflight:
        print("P15-12D1 PREFLIGHT PASS")
        print("NO GPU / NO FILE WRITES")
        return

    import torch
    assert torch.cuda.is_available()

    contract = {
        "version": "P15-12D1-FROZEN-V1",
        "cases": cases,
        "d0_sha256": synth.sha(D0),
        "checkpoint_size": synth.CKPT.stat().st_size,
        "checkpoint_mtime_ns": synth.CKPT.stat().st_mtime_ns,
        "threshold": 0.23,
        "prompt": "original_source",
        "synthetic_grid": 3,
        "natural_grid": 2,
        "split_evidence_area_ratio": 0.25,
        "purpose": "development_diagnostic_no_router_fitting"
    }

    OUT.mkdir(parents=True, exist_ok=True)
    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == contract, (
            "Resume contract mismatch"
        )
    else:
        assert not list(OUT.glob("*.npz"))
        assert not list(OUT.glob("*.json"))
        synth.atomic_json(cp, contract)

    # Reuse tested C1 inference and caching.
    cache.OUT = OUT

    ref = synth.load_reference()
    app = audit.countgd_app
    device = app.get_device()
    cfg = app.get_args_parser().parse_args([])

    oldcwd = os.getcwd()
    try:
        os.chdir(synth.COUNTGD)
        cfg.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )
        model, transform = app.build_model_and_transforms(cfg)
    finally:
        os.chdir(oldcwd)

    model = model.to(device).eval()

    for param in model.parameters():
        param.requires_grad_(False)

    hook = model.class_embed[-1].register_forward_pre_hook(
        audit.decoder_hook
    )

    previous = app.get_boxes_from_prediction
    app.get_boxes_from_prediction = audit.capture_raw_prediction

    results = []

    try:
        with torch.no_grad():
            for x in cases:
                gid, k = x["id"], x["k"]

                with Image.open(
                    synth.IMAGES / x["file"]
                ) as im:
                    original = im.convert("RGB")

                prompts = audit.make_positive_prompts(
                    original, ann[x["file"]]
                )

                if x["kind"] == "synthetic":
                    image, points = synth.make_mosaic(
                        original,
                        ann[x["file"]]["points"],
                        k
                    )
                    gt = x["gt"] * k*k
                else:
                    image = original
                    points = ann[x["file"]]["points"]
                    gt = x["gt"]

                assert len(points) == gt

                def predict(tag, target, tid):
                    return cache.predict_cached(
                        tag, target, x["query"], prompts,
                        gid, tid, ref, app, model,
                        transform, device
                    )

                tag = f"{x['kind']}_{gid:05d}"
                full = predict(tag + "_full", image, -1)

                if x["native"] is not None:
                    assert len(full) == x["native"], (
                        "Full native replay mismatch",
                        gid, len(full), x["native"]
                    )

                W, H = image.size
                xe = [
                    round(i*W/k) for i in range(k+1)
                ]
                ye = [
                    round(i*H/k) for i in range(k+1)
                ]

                centers = (
                    full[:, :2] + full[:, 2:]
                ) / 2

                col = np.searchsorted(
                    xe[1:-1], centers[:, 0],
                    side="right"
                )
                row = np.searchsorted(
                    ye[1:-1], centers[:, 1],
                    side="right"
                )

                owner = row*k + col
                assert np.all(
                    (owner >= 0) & (owner < k*k)
                )

                tiles = []

                for tid in range(k*k):
                    rr, cc = divmod(tid, k)

                    x0, x1 = xe[cc], xe[cc+1]
                    y0, y1 = ye[rr], ye[rr+1]

                    crop = image.crop(
                        (x0, y0, x1, y1)
                    )

                    zoom = predict(
                        tag + f"_tile{tid}",
                        crop, tid
                    )

                    mapped = zoom.copy()
                    mapped[:, [0, 2]] += x0
                    mapped[:, [1, 3]] += y0

                    owned = full[owner == tid]

                    tiles.append({
                        "tile": tid,
                        "full": int(len(owned)),
                        "zoom": int(len(zoom)),
                        "split_evidence": split_evidence(
                            owned, mapped
                        )
                    })

                zoom_n = sum(
                    t["zoom"] for t in tiles
                )

                ae_full = abs(len(full) - gt)
                ae_zoom = abs(zoom_n - gt)

                result = {
                    **x,
                    "target_gt": gt,
                    "full": int(len(full)),
                    "zoom": int(zoom_n),
                    "ae_full": int(ae_full),
                    "ae_zoom": int(ae_zoom),
                    "gain": int(ae_full - ae_zoom),
                    "split_evidence": sum(
                        t["split_evidence"]
                        for t in tiles
                    ),
                    "tiles": tiles
                }

                synth.atomic_json(
                    OUT / f"result_{tag}.json",
                    result
                )

                results.append(result)

                print(
                    f"[RESULT] {x['kind']} id={gid} "
                    f"GT={gt} full={len(full)} "
                    f"zoom={zoom_n} "
                    f"AE={ae_full}->{ae_zoom} "
                    f"gain={ae_full-ae_zoom:+d} "
                    f"split_evidence="
                    f"{result['split_evidence']}",
                    flush=True
                )

    finally:
        hook.remove()
        app.get_boxes_from_prediction = previous
        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()

    for group in ("synthetic", "over", "stable"):
        subset = [
            x for x in results
            if x["kind"] == group
        ]

        a = np.array(
            [x["ae_full"] for x in subset], float
        )
        b = np.array(
            [x["ae_zoom"] for x in subset], float
        )

        print(
            f"[SUMMARY] {group:9s} "
            f"n={len(subset)} "
            f"full_MAE={a.mean():.3f} "
            f"zoom_MAE={b.mean():.3f} "
            f"HELP={int((b<a).sum())} "
            f"HARM={int((b>a).sum())} "
            f"SAME={int((b==a).sum())}"
        )

    print("P15-12D1 COMPLETE")
    print(
        "DEV ONLY / NO VAL / NO TEST / "
        "NO ROUTER FITTING"
    )


if __name__ == "__main__":
    main()
