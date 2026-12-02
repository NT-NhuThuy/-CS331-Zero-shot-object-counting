#!/usr/bin/env python3
"""P15-12D9: prospective natural TRAIN gate safety audit."""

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
import p15_12d8_single_probe_confirmation_v1 as d8
import p15_12d4_fused_box_audit_v1 as d4

B = R / "outputs/joint_semantic_counting_v1"
D0 = B / "p15_12d0_hybrid_protocol_v1/manifest.json"
D1 = B / "p15_12d1_hybrid_evidence_pilot_v1/contract.json"
D5 = B / "p15_12d5_fresh_dev_replication_v1/inference/contract.json"
P08 = B / "p15_08c_multiscale_replication_v1/pilot/contract.json"
OUT = B / "p15_12d9_fresh_natural_safety_v1"

BINS = [
    ("low", 0, 20, 6),
    ("medium", 21, 99, 3),
    ("high", 100, 899, 3),
]


def get_cases():
    manifest = json.loads(D0.read_text())
    assert manifest["version"] == "P15-12D0-LOCKED-V1"

    dev = {x["query"] for x in manifest["dev"]}
    reserved = {x["query"] for x in manifest["reserved"]}
    old_heldout = set(manifest["old_heldout_categories"])

    assert len(dev) == 30
    assert not (dev & reserved)
    assert not (dev & old_heldout)

    used = set()

    for path in (D1, D5):
        c = json.loads(path.read_text())
        used.update(int(x["id"]) for x in c["cases"])

    p08 = json.loads(P08.read_text())
    used.update(int(x) for x in p08["selected_ids"])
    used.update([1377, 2155])

    g = pd.read_csv(synth.GRAPH)
    g = g.sort_values("graph_id").reset_index(drop=True)
    g["query"] = (
        g["query"].astype(str).str.lower().str.strip()
    )

    g = g[
        g["query"].isin(dev)
        & ~g["graph_id"].isin(used)
        & g["baseline_count"].between(0, 899)
    ].copy()

    ann = json.loads(synth.ANNOT.read_text())

    def valid(r):
        name = str(r["file_name"])
        a = ann.get(name)
        return (
            a is not None
            and (synth.IMAGES / name).is_file()
            and len(a.get("points", [])) == int(r["gt_count"])
            and len(a.get("box_examples_coordinates", [])) >= 3
        )

    g = g[g.apply(valid, axis=1)].copy()

    rng = np.random.default_rng(151209)
    cases = []
    chosen_categories = set()

    for label, lo, hi, required in BINS:
        pool = g[g["baseline_count"].between(lo, hi)]
        indices = rng.permutation(len(pool))
        picked = 0

        for idx in indices:
            r = pool.iloc[int(idx)]
            query = str(r["query"])

            if query in chosen_categories:
                continue

            cases.append({
                "group": label,
                "id": int(r["graph_id"]),
                "query": query,
                "file": str(r["file_name"]),
                "native": int(r["baseline_count"]),
                "gt": int(r["gt_count"]),
            })

            chosen_categories.add(query)
            picked += 1

            if picked == required:
                break

        assert picked == required, (
            f"Insufficient categories for {label}: "
            f"{picked}/{required}"
        )

    assert len(cases) == 12
    assert len(chosen_categories) == 12
    assert all(x["query"] in dev for x in cases)

    return cases, ann


def save_decision(path, record):
    if path.exists():
        assert json.loads(path.read_text()) == record, (
            "Decision replay mismatch", path
        )
    else:
        synth.atomic_json(path, record)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    cases, ann = get_cases()

    print("=" * 78)
    print("P15-12D9 — FRESH NATURAL TWO-STAGE SAFETY")
    print("12 TRAIN DEV IMAGES / NO RESERVED / NO VAL / NO TEST")
    print("=" * 78)

    for c in cases:
        print(
            f"[SOURCE] {c['group']:6s} "
            f"id={c['id']:4d} "
            f"query={c['query']:20s} "
            f"native={c['native']:4d}"
        )

    if args.preflight:
        print("\nP15-12D9 PREFLIGHT PASS")
        print("NO GPU / NO FILE WRITES")
        return

    import torch
    import audit_decoder_query_embeddings as audit
    import p15_11c1_fresh_fit_router_v1 as cache

    assert torch.cuda.is_available()

    spec = {
        "version": "P15-12D9-LOCKED-V1",
        "cases": cases,
        "d0_sha256": synth.sha(D0),
        "seed": 151209,
        "stage1": "D8_sparse4_large25_3x3",
        "probe": "max_area_fraction_then_lowest_tile",
        "stage2": "split>=1_and_zoom>=2*max(full,1)",
        "model": "frozen_CountGD++",
        "threshold": 0.23,
        "checkpoint_size": synth.CKPT.stat().st_size,
        "checkpoint_mtime_ns": synth.CKPT.stat().st_mtime_ns,
        "evaluation": "natural_TRAIN_DEV_only",
    }

    OUT.mkdir(parents=True, exist_ok=True)
    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == spec
    else:
        assert not list(OUT.glob("*.npz"))
        assert not list(OUT.glob("*.json"))
        synth.atomic_json(cp, spec)

    cache.OUT = OUT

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

    for p in model.parameters():
        p.requires_grad_(False)

    hook = model.class_embed[-1].register_forward_pre_hook(
        audit.decoder_hook
    )
    previous = app.get_boxes_from_prediction
    app.get_boxes_from_prediction = audit.capture_raw_prediction

    results = []

    try:
        with torch.no_grad():
            for c in cases:
                gid = c["id"]

                with Image.open(synth.IMAGES / c["file"]) as im:
                    image = im.convert("RGB")

                prompts = audit.make_positive_prompts(
                    image, ann[c["file"]]
                )

                full = cache.predict_cached(
                    f"full_{gid:05d}",
                    image, c["query"], prompts,
                    gid, -1,
                    ref, app, model, transform, device
                )

                assert len(full) == c["native"], (
                    "Native replay mismatch",
                    gid, len(full), c["native"]
                )

                # No GT used in gating.
                try:
                    probe = d8.pick_probe(
                        full, *image.size
                    )
                except AssertionError as e:
                    if str(e) != (
                        "Expected D6/D7 gate to trigger"
                    ):
                        raise
                    probe = None

                stage1 = probe is not None

                save_decision(
                    OUT / f"stage1_{gid:05d}.json",
                    {
                        "id": gid,
                        "full": len(full),
                        "trigger": stage1,
                        "probe_tile": (
                            int(probe[0]) if stage1 else None
                        ),
                    }
                )

                confirm = False
                split = None
                zoom_n = None

                if stage1:
                    tid, fraction, owned, bounds = probe

                    crop = image.crop(bounds)

                    zoom = cache.predict_cached(
                        f"tile_{gid:05d}_{tid}",
                        crop, c["query"], prompts,
                        gid, tid,
                        ref, app, model, transform, device
                    )

                    x0, y0, x1, y1 = bounds
                    mapped = zoom.copy()
                    mapped[:, [0, 2]] += x0
                    mapped[:, [1, 3]] += y0

                    split = int(
                        d4.split_signal(owned, mapped)
                    )
                    zoom_n = len(zoom)

                    confirm = (
                        split >= 1
                        and zoom_n >= 2*max(len(owned), 1)
                    )

                    save_decision(
                        OUT / f"stage2_{gid:05d}.json",
                        {
                            "id": gid,
                            "tile": int(tid),
                            "full_region": len(owned),
                            "zoom_region": zoom_n,
                            "split": split,
                            "confirm": bool(confirm),
                        }
                    )

                # GT is accessed only after inference decisions.
                gt = c["gt"]
                ae = abs(len(full) - gt)

                result = {
                    "group": c["group"],
                    "id": gid,
                    "query": c["query"],
                    "gt": gt,
                    "full": len(full),
                    "full_ae": ae,
                    "stage1": stage1,
                    "confirmed": bool(confirm),
                    "split": split,
                    "probe_count": zoom_n,
                }
                results.append(result)

                print(
                    f"[RESULT] {c['group']:6s} "
                    f"id={gid:4d} "
                    f"GT={gt:4d} F={len(full):4d} "
                    f"AE={ae:3d} "
                    f"G={int(stage1)} "
                    f"C={int(confirm)} "
                    f"split={split}",
                    flush=True
                )

    finally:
        hook.remove()
        app.get_boxes_from_prediction = previous
        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()

    print("\n[1] SAFETY SUMMARY")

    for label, *_ in BINS:
        r = [x for x in results if x["group"] == label]
        print(
            f"{label:6s} n={len(r)} "
            f"stage1={sum(x['stage1'] for x in r)} "
            f"confirmed={sum(x['confirmed'] for x in r)}"
        )

    accurate = [
        x for x in results if x["full_ae"] <= 5
    ]
    print(
        f"ACCURATE AE<=5: n={len(accurate)} "
        f"stage1={sum(x['stage1'] for x in accurate)} "
        f"confirmed={sum(x['confirmed'] for x in accurate)}"
    )

    print("\n[2] INFERENCE COST")
    print("Full calls:", len(results))
    print("Probe calls:", sum(x["stage1"] for x in results))
    print(
        "Total calls:",
        len(results) + sum(x["stage1"] for x in results)
    )
    print("No full regional refinement in this audit")

    print("\nP15-12D9 COMPLETE")
    print("DEVELOPMENT SAFETY TEST / NO RULE RETUNING")
    print("NO RESERVED / NO VAL / NO TEST")


if __name__ == "__main__":
    main()
