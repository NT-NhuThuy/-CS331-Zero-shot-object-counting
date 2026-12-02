#!/usr/bin/env python3
"""P15-11C1: Fresh FIT category router replication."""

import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth
import audit_decoder_query_embeddings as audit

OLD = synth.BASE / "fit6_seed1511"

OUT = (
    ROOT / "outputs/joint_semantic_counting_v1/"
    "p15_11d1_heldout_router_v1"
)

RATIO_THRESHOLD = 1.20


def get_sources():
    g = pd.read_csv(synth.GRAPH)
    g = g.sort_values("graph_id").reset_index(drop=True)

    assert len(g) == 3659
    assert np.array_equal(
        g["graph_id"].to_numpy(int), np.arange(3659)
    )

    g["query"] = (
        g["query"].astype(str).str.lower().str.strip()
    )

    annotations = json.loads(synth.ANNOT.read_text())

    fit, heldout = synth.select_sources(
        g, annotations, n_cats=61, seed=1511
    )

    old = json.loads((OLD / "contract.json").read_text())
    assert [
        x["graph_id"] for x in fit[:6]
    ] == [
        x["graph_id"] for x in old["selected"]
    ]

    assert len(heldout) == 20
    assert not ({x["query"] for x in fit} & heldout)

    eligible = g[g["gt_count"].between(25, 95)]
    valid = []

    for _, r in eligible.iterrows():
        name = str(r["file_name"])
        if name not in annotations:
            continue
        if not (synth.IMAGES / name).is_file():
            continue

        a = annotations[name]
        if len(a.get("points", [])) != int(r["gt_count"]):
            continue
        if len(a.get("box_examples_coordinates", [])) < 3:
            continue

        valid.append(int(r["graph_id"]))

    pool = g.loc[valid].copy()

    selected = []

    for cat in sorted(heldout):
        candidates = pool[pool["query"] == cat].copy()
        assert len(candidates) > 0, cat

        candidates["distance"] = (
            candidates["gt_count"] - 60
        ).abs()

        r = candidates.sort_values(
            ["distance", "graph_id"]
        ).iloc[0]

        selected.append({
            "graph_id": int(r["graph_id"]),
            "query": str(r["query"]),
            "file_name": str(r["file_name"]),
            "source_gt": int(r["gt_count"]),
            "source_native": int(r["baseline_count"]),
        })

    assert len(selected) == 20
    assert {x["query"] for x in selected} == heldout
    assert len({x["graph_id"] for x in selected}) == 20

    return selected, heldout, annotations


def save_npz(path, boxes):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, boxes=boxes)
    os.replace(tmp, path)


def init_output(sources):
    contract = {
        "version": "P15-11D1-LOCKED-V1",
        "source_ids": [x["graph_id"] for x in sources],
        "source_queries": [x["query"] for x in sources],
        "source_contract_sha256": synth.sha(
            OLD / "contract.json"
        ),
        "graph_sha256": synth.sha(synth.GRAPH),
        "annotation_sha256": synth.sha(synth.ANNOT),
        "checkpoint_size": synth.CKPT.stat().st_size,
        "checkpoint_mtime_ns": synth.CKPT.stat().st_mtime_ns,
        "k": 3,
        "probe_tile": 0,
        "ratio_threshold": RATIO_THRESHOLD,
        "threshold": 0.23,
        "exemplar": "original_source",
        "router": "ratio_gt_1.20",
    }

    OUT.mkdir(parents=True, exist_ok=True)
    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == contract, (
            "Resume contract mismatch"
        )
    else:
        assert not list(OUT.glob("*.json"))
        assert not list(OUT.glob("*.npz"))
        synth.atomic_json(cp, contract)


def predict_cached(
    tag, image, query, prompts,
    gid, tile_id, ref, app, model, transform, device
):
    jp = OUT / f"{tag}.json"
    zp = OUT / f"{tag}.npz"

    if jp.is_file() and zp.is_file():
        meta = json.loads(jp.read_text())

        assert meta["status"] == "PASS"
        assert meta["graph_id"] == gid
        assert meta["tile_id"] == tile_id

        with np.load(zp, allow_pickle=False) as z:
            boxes = z["boxes"].copy()

        assert len(boxes) == meta["count"]
        assert meta["raw_queries"] == 900

        return boxes

    if jp.exists() or zp.exists():
        print(
            f"[RECOVER PARTIAL CACHE] {tag}",
            flush=True
        )

    log = io.StringIO()

    try:
        with contextlib.redirect_stdout(log):
            boxes, raw, count = ref.raw_inference(
                audit, app, model, transform,
                device, image, query, prompts, 0.23
            )
    except Exception:
        print(log.getvalue()[-2000:])
        raise

    boxes = np.asarray(boxes, dtype=np.float64)
    boxes = boxes.reshape(-1, 4)

    assert raw == 900
    assert count == len(boxes)
    assert 0 <= count <= 900
    assert np.isfinite(boxes).all()
    assert np.all(boxes[:, 2:] >= boxes[:, :2])

    save_npz(zp, boxes)

    synth.atomic_json(jp, {
        "status": "PASS",
        "graph_id": gid,
        "tile_id": tile_id,
        "count": int(count),
        "raw_queries": int(raw),
        "threshold": 0.23,
    })

    audit.RAW_CAPTURE.clear()
    audit.HS_CAPTURE.clear()

    return boxes


def full_tile_counts(boxes, width, height):
    xe = [round(i * width / 3) for i in range(4)]
    ye = [round(i * height / 3) for i in range(4)]

    centers = (boxes[:, :2] + boxes[:, 2:]) / 2

    col = np.searchsorted(
        xe[1:-1], centers[:, 0], side="right"
    )
    row = np.searchsorted(
        ye[1:-1], centers[:, 1], side="right"
    )

    ids = row * 3 + col
    assert np.all((ids >= 0) & (ids < 9))

    counts = np.bincount(ids, minlength=9)

    assert counts.sum() == len(boxes)
    return counts, xe, ye


def metric(name, predictions, ground_truth):
    p = np.asarray(predictions, dtype=float)
    gt = np.asarray(ground_truth, dtype=float)

    error = p - gt

    return (
        f"{name:19s} "
        f"MAE={np.abs(error).mean():9.3f} "
        f"RMSE={np.sqrt(np.mean(error**2)):9.3f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    sources, heldout, annotations = get_sources()

    print("=" * 79)
    print("P15-11D1 — HELDOUT CROSS-SCALE ROUTER")
    print("20 HELDOUT CATEGORIES / RATIO > 1.20 / NO RETUNING")
    print("=" * 79)

    print("HELDOUT source images:", len(sources))
    print("HELDOUT categories evaluated:", len(heldout))

    for x in sources:
        assert (synth.IMAGES / x["file_name"]).is_file()
        assert len(
            annotations[x["file_name"]]["points"]
        ) == x["source_gt"]

        print(
            f"id={x['graph_id']:4d} "
            f"query={x['query']:20s} "
            f"GT={9*x['source_gt']:4d}"
        )

    if args.preflight:
        print("\nP15-11C1 PREFLIGHT PASS")
        print("NO GPU / NO FILE WRITES")
        return

    import torch

    assert torch.cuda.is_available()
    init_output(sources)

    ref = synth.load_reference()
    app = audit.countgd_app

    device = app.get_device()
    cfg = app.get_args_parser().parse_args([])

    cwd = os.getcwd()
    try:
        os.chdir(synth.COUNTGD)
        cfg.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )
        model, transform = app.build_model_and_transforms(cfg)
    finally:
        os.chdir(cwd)

    model = model.to(device).eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    hook = model.class_embed[-1].register_forward_pre_hook(
        audit.decoder_hook
    )

    previous = app.get_boxes_from_prediction
    app.get_boxes_from_prediction = audit.capture_raw_prediction

    records = []

    try:
        with torch.no_grad():
            for s in sources:
                gid = int(s["graph_id"])
                name = s["file_name"]
                query = s["query"]
                n = int(s["source_gt"])

                with Image.open(synth.IMAGES / name) as im:
                    original = im.convert("RGB")

                mosaic, points = synth.make_mosaic(
                    original, annotations[name]["points"], 3
                )

                assert len(points) == 9 * n

                prompts = audit.make_positive_prompts(
                    original, annotations[name]
                )

                W, H = mosaic.size

                full = predict_cached(
                    f"full_{gid:05d}",
                    mosaic, query, prompts,
                    gid, -1,
                    ref, app, model, transform, device
                )

                full_counts, xe, ye = full_tile_counts(
                    full, W, H
                )

                zoom_counts = []

                # Tile 0 runs before routing decision.
                x0, x1 = xe[0], xe[1]
                y0, y1 = ye[0], ye[1]

                first = mosaic.crop((x0, y0, x1, y1))

                first_boxes = predict_cached(
                    f"tile_{gid:05d}_0",
                    first, query, prompts,
                    gid, 0,
                    ref, app, model, transform, device
                )

                first_count = len(first_boxes)
                ratio = (
                    first_count / max(int(full_counts[0]), 1)
                )
                refine = bool(ratio > RATIO_THRESHOLD)

                decision = {
                    "graph_id": gid,
                    "query": query,
                    "probe_tile": 0,
                    "full_tile0": int(full_counts[0]),
                    "probe_count": first_count,
                    "ratio": float(ratio),
                    "threshold": RATIO_THRESHOLD,
                    "refine": refine,
                }

                dp = OUT / f"decision_{gid:05d}.json"

                if dp.exists():
                    assert json.loads(dp.read_text()) == decision, (
                        "Stored routing decision mismatch"
                    )
                else:
                    # Saved BEFORE tiles 1..8 are evaluated.
                    synth.atomic_json(dp, decision)

                print(
                    f"[DECISION] id={gid} "
                    f"full0={full_counts[0]} "
                    f"probe={first_count} "
                    f"ratio={ratio:.3f} "
                    f"refine={int(refine)}",
                    flush=True
                )

                zoom_counts.append(first_count)

                # All remaining tiles are evaluated irrespective
                # of the routing decision: false-negative audit.
                for tid in range(1, 9):
                    row, col = divmod(tid, 3)

                    tile = mosaic.crop((
                        xe[col], ye[row],
                        xe[col+1], ye[row+1]
                    ))

                    tile_boxes = predict_cached(
                        f"tile_{gid:05d}_{tid}",
                        tile, query, prompts,
                        gid, tid,
                        ref, app, model, transform, device
                    )

                    zoom_counts.append(len(tile_boxes))

                full_count = len(full)
                zoom_count = int(sum(zoom_counts))
                router_count = (
                    zoom_count if refine else full_count
                )

                gt = 9 * n
                full_ae = abs(full_count - gt)
                zoom_ae = abs(zoom_count - gt)
                router_ae = abs(router_count - gt)

                records.append({
                    "id": gid,
                    "query": query,
                    "gt": gt,
                    "full": full_count,
                    "zoom9": zoom_count,
                    "router": router_count,
                    "ratio": ratio,
                    "refine": refine,
                    "full_ae": full_ae,
                    "zoom_ae": zoom_ae,
                    "router_ae": router_ae,
                })

                print(
                    f"[SUMMARY] id={gid} "
                    f"GT={gt} full={full_count} "
                    f"zoom9={zoom_count} router={router_count} "
                    f"AE={full_ae}->{router_ae} "
                    f"zoom_gain={full_ae-zoom_ae:+d}",
                    flush=True
                )

    finally:
        hook.remove()
        app.get_boxes_from_prediction = previous
        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()

    d = pd.DataFrame(records)
    assert len(d) == 20
    assert d["id"].nunique() == 20

    print("\n[1] PAIRED CATEGORY RESULTS")
    print(d[[
        "id", "query", "gt", "full", "zoom9",
        "router", "ratio", "refine",
        "full_ae", "zoom_ae", "router_ae"
    ]].to_string(
        index=False,
        float_format=lambda v: f"{v:.3f}"
    ))

    print("\n[2] FIXED ROUTER COMPARISON")

    gt = d["gt"].to_numpy(float)
    baseline_error = d["full_ae"].to_numpy(float)

    for name, col in [
        ("Full CountGD", "full"),
        ("Always Zoom9", "zoom9"),
        ("Probe Router", "router"),
    ]:
        print(metric(name, d[col], gt))

        if col != "full":
            ae = np.abs(d[col].to_numpy(float) - gt)
            print(
                "  HELP/HARM/SAME:",
                int((ae < baseline_error).sum()),
                int((ae > baseline_error).sum()),
                int((ae == baseline_error).sum())
            )

    print("\n[3] ROUTING CONFUSION")

    zoom_help = d["zoom_ae"] < d["full_ae"]
    zoom_harm = d["zoom_ae"] > d["full_ae"]
    selected = d["refine"]

    print("Refinement selected:", int(selected.sum()))
    print("True positive:", int((selected & zoom_help).sum()))
    print("False positive (harm):",
          int((selected & zoom_harm).sum()))
    print("False negative (missed HELP):",
          int((~selected & zoom_help).sum()))
    print("Correct rejection of HARM:",
          int((~selected & zoom_harm).sum()))
    print("Neutral zoom cases:",
          int((~zoom_help & ~zoom_harm).sum()))

    print("\n[4] MODEL-CALL COST")

    n_images = len(d)
    n_refine = int(selected.sum())

    baseline_calls = n_images
    always_calls = n_images * 10
    router_calls = 2*n_images + 8*n_refine

    print("Full-only:", baseline_calls)
    print("Always Zoom9:", always_calls)
    print("Router deployment:", router_calls)
    print("Actual diagnostic run:", always_calls)
    print(
        "Router model-call ratio:",
        f"{router_calls/baseline_calls:.3f}x"
    )

    print("\nP15-11C1 COMPLETE")
    print("HELDOUT TRAIN CATEGORIES / NO TRAIN / NO VAL / NO TEST")
    print("HELDOUT EVALUATED / NO THRESHOLD SEARCH")


if __name__ == "__main__":
    main()
