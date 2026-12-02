#!/usr/bin/env python3
"""P15-12D8: test a gated single-crop collapse confirmation."""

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

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth
import p15_12d4_fused_box_audit_v1 as d4

B = R / "outputs/joint_semantic_counting_v1"
D1 = B / "p15_12d1_hybrid_evidence_pilot_v1"
P08 = B / "p15_08c_multiscale_replication_v1/pilot"
OUT = B / "p15_12d8_single_probe_confirmation_v1"

CASES = [
    ("synthetic", 1433),
    ("synthetic", 1066),
    ("natural", 1377),
    ("natural", 2155),
]

K = 3


def get_sources():
    old = json.loads((D1 / "contract.json").read_text())
    assert old["version"] == "P15-12D1-FROZEN-V1"

    synthetic = {
        int(x["id"]): x
        for x in old["cases"]
        if x["kind"] == "synthetic"
    }

    g = pd.read_csv(synth.GRAPH).set_index("graph_id")
    ann = json.loads(synth.ANNOT.read_text())

    cases = []

    for kind, gid in CASES:
        if kind == "synthetic":
            src = synthetic[gid]
            filename = src["file"]
            query = src["query"]
            gt = int(src["gt"]) * 9
        else:
            row = g.loc[gid]
            filename = str(row["file_name"])
            query = str(row["query"])
            gt = int(row["gt_count"])

        assert (synth.IMAGES / filename).is_file()
        assert filename in ann
        assert len(ann[filename]["points"]) == (
            gt // 9 if kind == "synthetic" else gt
        )

        cases.append({
            "kind": kind,
            "id": gid,
            "file": filename,
            "query": query,
            "gt": gt,
        })

    return cases, ann


def load_npz(path, key):
    assert path.is_file(), path
    with np.load(path, allow_pickle=False) as z:
        boxes = z[key].astype(np.float64)

    assert boxes.ndim == 2 and boxes.shape[1] == 4
    assert np.isfinite(boxes).all()
    return boxes


def pick_probe(boxes, W, H):
    xe = [round(i * W / K) for i in range(K + 1)]
    ye = [round(i * H / K) for i in range(K + 1)]

    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    col = np.searchsorted(
        xe[1:-1], centers[:, 0], side="right"
    )
    row = np.searchsorted(
        ye[1:-1], centers[:, 1], side="right"
    )
    owner = row*K + col

    assert ((owner >= 0) & (owner < K*K)).all()

    candidates = []

    for tid in range(K*K):
        rr, cc = divmod(tid, K)
        x0, x1 = xe[cc], xe[cc+1]
        y0, y1 = ye[rr], ye[rr+1]

        owned = boxes[owner == tid]

        if len(owned) > 4 or not len(owned):
            continue

        width = np.maximum(
            np.minimum(owned[:, 2], x1)
            - np.maximum(owned[:, 0], x0), 0
        )
        height = np.maximum(
            np.minimum(owned[:, 3], y1)
            - np.maximum(owned[:, 1], y0), 0
        )

        fractions = (
            width * height
            / max((x1-x0)*(y1-y0), 1)
        )
        largest = float(fractions.max())

        if largest >= 0.25:
            candidates.append((tid, largest))

    assert candidates, "Expected D6/D7 gate to trigger"

    # Largest area fraction; lowest tile ID for ties.
    tid, fraction = sorted(
        candidates, key=lambda x: (-x[1], x[0])
    )[0]

    rr, cc = divmod(tid, K)

    bounds = (
        xe[cc], ye[rr],
        xe[cc+1], ye[rr+1]
    )

    return tid, fraction, boxes[owner == tid], bounds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    cases, ann = get_sources()

    prepared = []

    print("=" * 77)
    print("P15-12D8 — SINGLE-CROP COLLAPSE CONFIRMATION")
    print("2 SYNTHETIC CACHED / 2 NATURAL PROBES / NO RESERVED")
    print("=" * 77)

    for x in cases:
        kind, gid = x["kind"], x["id"]

        with Image.open(synth.IMAGES / x["file"]) as im:
            W, H = im.size

        if kind == "synthetic":
            full_path = (
                D1 /
                f"synthetic_{gid:05d}_full.npz"
            )
            full = load_npz(full_path, "boxes")
        else:
            full_path = (
                P08 /
                f"graph_{gid:05d}_boxes.npz"
            )
            full = load_npz(full_path, "full_boxes")

            g = pd.read_csv(synth.GRAPH).set_index(
                "graph_id"
            )
            assert len(full) == int(
                g.loc[gid, "baseline_count"]
            )

        tid, fraction, owned, bounds = pick_probe(
            full, W, H
        )

        prepared.append((x, full, tid, fraction,
                         owned, bounds))

        print(
            f"[GATE] {kind:9s} id={gid:4d} "
            f"full={len(full):4d} "
            f"probe_tile={tid} "
            f"full_region={len(owned)} "
            f"large_area={fraction:.3f}"
        )

    if args.preflight:
        print("\nP15-12D8 PREFLIGHT PASS")
        print("NO GPU / NO FILE WRITES")
        return

    import torch
    import audit_decoder_query_embeddings as audit
    import p15_11c1_fresh_fit_router_v1 as cache

    assert torch.cuda.is_available()

    spec = {
        "version": "P15-12D8-v1",
        "cases": [list(x) for x in CASES],
        "grid": 3,
        "stage1": "sparse<=4 and area>=0.25",
        "probe_choice": "maximum_area_fraction_then_lowest_id",
        "stage2": "split>=1 and zoom>=2*max(full,1)",
        "threshold": 0.23,
        "reference": "original_source",
        "checkpoint_size": synth.CKPT.stat().st_size,
        "checkpoint_mtime_ns": synth.CKPT.stat().st_mtime_ns,
        "annotation_sha256": synth.sha(synth.ANNOT),
        "d1_contract_sha256": synth.sha(
            D1 / "contract.json"
        ),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == spec
    else:
        assert not list(OUT.glob("*.npz"))
        synth.atomic_json(cp, spec)

    cache.OUT = OUT

    # Only two natural crops require fresh inference.
    needs_gpu = any(
        x["kind"] == "natural"
        for x, *_ in prepared
    )

    if needs_gpu:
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
            model, transform = (
                app.build_model_and_transforms(cfg)
            )
        finally:
            os.chdir(cwd)

        model = model.to(device).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        hook = (
            model.class_embed[-1]
            .register_forward_pre_hook(audit.decoder_hook)
        )

        previous = app.get_boxes_from_prediction
        app.get_boxes_from_prediction = (
            audit.capture_raw_prediction
        )

    try:
        with torch.no_grad():
            for x, full, tid, frac, owned, bounds in prepared:
                kind, gid = x["kind"], x["id"]

                if kind == "synthetic":
                    zp = (
                        D1 /
                        f"synthetic_{gid:05d}_tile{tid}.npz"
                    )
                    zoom = load_npz(zp, "boxes")
                else:
                    with Image.open(
                        synth.IMAGES / x["file"]
                    ) as im:
                        original = im.convert("RGB")

                    crop = original.crop(bounds)
                    prompts = audit.make_positive_prompts(
                        original, ann[x["file"]]
                    )

                    zoom = cache.predict_cached(
                        f"natural_{gid:05d}_tile{tid}",
                        crop, x["query"], prompts,
                        gid, tid,
                        ref, app, model, transform, device
                    )

                x0, y0, x1, y1 = bounds
                mapped = zoom.copy()
                mapped[:, [0, 2]] += x0
                mapped[:, [1, 3]] += y0

                split = d4.split_signal(owned, mapped)
                ratio = len(zoom) / max(len(owned), 1)

                confirm = (
                    split >= 1
                    and len(zoom) >= 2*max(len(owned), 1)
                )

                print(
                    f"[PROBE] {kind:9s} id={gid:4d} "
                    f"tile={tid} "
                    f"full_region={len(owned)} "
                    f"zoom_region={len(zoom)} "
                    f"ratio={ratio:.3f} "
                    f"split={split} "
                    f"confirm={int(confirm)}",
                    flush=True
                )

    finally:
        if needs_gpu:
            hook.remove()
            app.get_boxes_from_prediction = previous
            audit.RAW_CAPTURE.clear()
            audit.HS_CAPTURE.clear()

    print("\nP15-12D8 COMPLETE")
    print("DIAGNOSTIC ONLY / NO RESERVED / NO VAL / NO TEST")
    print("NO GATE RETUNING")


if __name__ == "__main__":
    main()
