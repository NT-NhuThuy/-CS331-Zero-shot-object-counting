#!/usr/bin/env python3
"""P15-12E1. Locked RESERVED evaluation; route decisions precede diagnostics."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth
import p15_11c1_fresh_fit_router_v1 as cache
import p15_12d4_fused_box_audit_v1 as d4
import p15_12d8_single_probe_confirmation_v1 as d8

BASE = ROOT / "outputs/joint_semantic_counting_v1"
D0 = BASE / "p15_12d0_hybrid_protocol_v1/manifest.json"
OUT = BASE / "p15_12e1_reserved_twostage_eval_v1"
EXPECTED_D0_SHA = (
    "74971fbbcc17ea4d92c4bdfba5d8c346"
    "d0d04ff0d2aea475694009268c2f8923"
)
K = 3  # Both synthetic and natural; matches D8/D9 natural probe.


def load_cases():
    assert synth.sha(D0) == EXPECTED_D0_SHA, "Manifest changed"
    m = json.loads(D0.read_text())
    assert m["version"] == "P15-12D0-LOCKED-V1"
    assert len(m["dev"]) == 30 and len(m["reserved"]) == 15
    dev = {x["query"] for x in m["dev"]}
    reserved = {x["query"] for x in m["reserved"]}
    exposed = set(m["old_heldout_categories"])
    assert len(dev) == 30 and len(reserved) == 15
    assert not (dev & reserved or exposed & reserved)
    assert synth.sha(synth.ANNOT) == m["annotation_sha256"]
    assert synth.sha(synth.GRAPH) == m["graph_sha256"]
    ann = json.loads(synth.ANNOT.read_text())
    cases = []
    for x in m["reserved"]:
        a = ann[x["file"]]
        assert (synth.IMAGES / x["file"]).is_file()
        assert len(a["points"]) == int(x["gt"])
        assert len(a["box_examples_coordinates"]) >= 3
        for kind in ("synthetic", "natural"):
            cases.append({
                "kind": kind, "id": int(x["id"]),
                "file": str(x["file"]), "query": str(x["query"]),
                "source_gt": int(x["gt"]), "k": K,
            })
    assert len(cases) == 30
    assert len({(x["kind"], x["id"]) for x in cases}) == 30
    return cases, ann


def immutable_json(path, value):
    if path.exists():
        assert json.loads(path.read_text()) == value, (
            "Locked artifact conflict", str(path)
        )
    else:
        synth.atomic_json(path, value)


def cache_boxes(path):
    assert path.is_file(), str(path)
    with np.load(path, allow_pickle=False) as f:
        boxes = np.asarray(f["boxes"], dtype=np.float64).copy()
    assert boxes.ndim == 2 and boxes.shape[1] == 4
    assert np.isfinite(boxes).all()
    assert (boxes[:, 2:] >= boxes[:, :2]).all()
    return boxes


def geometry(full, width, height, k):
    ex = [round(i * width / k) for i in range(k + 1)]
    ey = [round(i * height / k) for i in range(k + 1)]
    centers = (full[:, :2] + full[:, 2:]) / 2
    col = np.searchsorted(ex[1:-1], centers[:, 0], side="right")
    row = np.searchsorted(ey[1:-1], centers[:, 1], side="right")
    owner = row * k + col
    assert ((owner >= 0) & (owner < k*k)).all()
    bounds = []
    for tid in range(k*k):
        r, c = divmod(tid, k)
        bounds.append((ex[c], ey[r], ex[c+1], ey[r+1]))
    return owner, bounds


def global_zoom(local, bounds, clip=False):
    x0, y0, x1, y1 = bounds
    z = np.asarray(local, dtype=np.float64).copy().reshape(-1, 4)
    z[:, [0, 2]] += x0
    z[:, [1, 3]] += y0
    if clip:
        # Clip only for materialized fused boxes; split evidence uses raw
        # mapped boxes, exactly as the original D8 probe.
        z[:, [0, 2]] = np.clip(z[:, [0, 2]], x0, x1)
        z[:, [1, 3]] = np.clip(z[:, [1, 3]], y0, y1)
        assert (z[:, 2] > z[:, 0]).all() and (z[:, 3] > z[:, 1]).all(), (
            "Degenerate zoom box after clipping"
        )
    return z


def switch_signal(full_owned, zoom_local, bounds):
    mapped_raw = global_zoom(zoom_local, bounds, clip=False)
    split = d4.split_signal(full_owned, mapped_raw)
    selected = bool(
        split >= 1 and len(zoom_local) >= 2 * max(len(full_owned), 1)
    )
    mapped_for_fusion = (
        global_zoom(zoom_local, bounds, clip=True) if selected else None
    )
    return selected, int(split), mapped_for_fusion


def fuse(full, zooms, width, height, k, enabled):
    owner, bounds = geometry(full, width, height, k)
    box_parts, origin_parts, tile_parts = [], [], []
    details, switched = [], []
    for tid in range(k*k):
        f = full[owner == tid]
        z = zooms.get(tid)
        do_switch = False
        split = None
        mapped = None
        if enabled:
            assert z is not None, ("Confirmed route missing crop", tid)
            do_switch, split, mapped = switch_signal(f, z, bounds[tid])
        if do_switch:
            chosen = mapped
            switched.append(tid)
        else:
            chosen = f
        box_parts.append(chosen)
        origin_parts.append(np.full(len(chosen), int(do_switch), np.int8))
        tile_parts.append(np.full(len(chosen), tid, np.int8))
        details.append({
            "tile": tid, "full_region": int(len(f)),
            "zoom_region": int(len(z)) if z is not None else None,
            "split": split, "switch": do_switch,
        })
    if not switched:
        # D4 contract: no-switch case preserves native box array/order exactly.
        boxes = full.copy()
        origins = np.zeros(len(full), dtype=np.int8)
        tile_ids = owner.astype(np.int8, copy=True)
    else:
        boxes = np.concatenate(box_parts, axis=0)
        origins = np.concatenate(origin_parts)
        tile_ids = np.concatenate(tile_parts)
    assert len(boxes) == len(origins) == len(tile_ids)
    assert len(boxes) == sum(
        x["zoom_region"] if x["switch"] else x["full_region"]
        for x in details
    )
    if not enabled:
        assert len(boxes) == len(full)
    return boxes, origins, tile_ids, details, switched


def coverage(points, boxes):
    pts = np.asarray(points, dtype=np.float64)[:, :2]
    if len(boxes) == 0:
        return 0
    found = np.zeros(len(pts), dtype=bool)
    for chunk in np.array_split(boxes, max(1, (len(boxes)+199)//200)):
        mask = (
            (pts[:, None, 0] >= chunk[None, :, 0])
            & (pts[:, None, 0] <= chunk[None, :, 2])
            & (pts[:, None, 1] >= chunk[None, :, 1])
            & (pts[:, None, 1] <= chunk[None, :, 3])
        )
        found |= mask.any(axis=1)
    return int(found.sum())


def dev_replay():
    # CPU-only check of the materializer against all known D4 outputs.
    pairs = [
        (BASE / "p15_12d1_hybrid_evidence_pilot_v1",
         BASE / "p15_12d4_fused_box_audit_v1"),
        (BASE / "p15_12d5_fresh_dev_replication_v1/inference",
         BASE / "p15_12d5_fresh_dev_replication_v1/fused"),
    ]
    checked = 0
    for source, target in pairs:
        contract = json.loads((source / "contract.json").read_text())
        assert len(contract["cases"]) == 8
        for c in contract["cases"]:
            tag = f"{c['kind']}_{int(c['id']):05d}"
            with Image.open(synth.IMAGES / c["file"]) as img:
                w, h = img.size
            f = cache_boxes(source / f"{tag}_full.npz")
            z = {
                t: cache_boxes(source / f"{tag}_tile{t}.npz")
                for t in range(int(c["k"])**2)
            }
            box, _, _, _, switched = fuse(f, z, w, h, int(c["k"]), True)
            result = json.loads((target / f"result_{tag}.json").read_text())
            assert switched == result["switched_tiles"], (
                "D4 switch parity failure", tag, switched
            )
            fp = target / f"fused_{tag}.npz"
            if fp.exists():
                with np.load(fp, allow_pickle=False) as a:
                    assert np.array_equal(a["boxes"], box), (
                        "D4 box geometry/order parity failure", tag
                    )
            checked += 1
    assert checked == 16
    print("[DEV D4 REPLAY] PASS 16/16 (switch decisions, geometry, order)")


def prepare_image(c, ann):
    with Image.open(synth.IMAGES / c["file"]) as f:
        original = f.convert("RGB")
    if c["kind"] == "synthetic":
        image, points = synth.make_mosaic(
            original, ann[c["file"]]["points"], K
        )
        assert len(points) == c["source_gt"]*K*K
    else:
        image, points = original, ann[c["file"]]["points"]
        assert len(points) == c["source_gt"]
    return original, image, points


def eval_stats(rows, key):
    ae = np.array([abs(int(x[key])-int(x["gt"])) for x in rows])
    return float(ae.mean()), float(np.sqrt(np.square(ae).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    cases, ann = load_cases()
    print("="*74)
    print("P15-12E1 — LOCKED RESERVED TWO-STAGE EVALUATION")
    print("15 synthetic 3x3 + 15 natural 3x3 / model threshold 0.23")
    print("No VAL / No TEST / No retuning")
    print("="*74)
    print("Reserved categories:", len({c['query'] for c in cases}))
    print("Total images:", len(cases))
    dev_replay()
    if args.preflight:
        print("P15-12E1 PREFLIGHT PASS / NO GPU / NO OUTPUT WRITES")
        return

    import torch
    import audit_decoder_query_embeddings as audit

    assert torch.cuda.is_available(), "CUDA unavailable"
    spec = {
        "version": "P15-12E1-LOCKED-V1",
        "d0_sha256": EXPECTED_D0_SHA,
        "cases": cases,
        "grid_synthetic": 3,
        "grid_natural": 3,
        "threshold": 0.23,
        "prompt": "original_source_exemplars",
        "stage1": "any_3x3_region_count<=4_and_large_fraction>=0.25",
        "probe": "maximum_large_fraction_then_lowest_tile_id",
        "stage2": "split_signal>=1_and_zoom>=2*max(full_region,1)",
        "fusion": "D3_tile_switch_preserve_full_else_zoom_no_NMS",
        "diagnostic": "always_zoom9_synthetic_after_all_routes_locked",
        "checkpoint_size": synth.CKPT.stat().st_size,
        "checkpoint_mtime_ns": synth.CKPT.stat().st_mtime_ns,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    immutable_json(OUT / "contract.json", spec)
    cache.OUT = OUT

    ref = synth.load_reference()
    app = audit.countgd_app
    device = app.get_device()
    cfg = app.get_args_parser().parse_args([])
    oldcwd = os.getcwd()
    try:
        os.chdir(synth.COUNTGD)
        cfg.pretrain_model_path = "checkpoints/countgd_plusplus.pth"
        model, transform = app.build_model_and_transforms(cfg)
    finally:
        os.chdir(oldcwd)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    hook = model.class_embed[-1].register_forward_pre_hook(audit.decoder_hook)
    previous = app.get_boxes_from_prediction
    app.get_boxes_from_prediction = audit.capture_raw_prediction
    try:
        # PASS A: all routing decisions, BEFORE ANY diagnostic crops.
        with torch.no_grad():
            for c in cases:
                tag = f"{c['kind']}_{c['id']:05d}"
                orig, image, _ = prepare_image(c, ann)
                prompts = audit.make_positive_prompts(orig, ann[c["file"]])
                w, h = image.size
                def predict(tid):
                    t = f"{tag}_full" if tid == -1 else f"{tag}_tile{tid}"
                    target = image if tid == -1 else image.crop(bounds[tid])
                    return cache.predict_cached(
                        t, target, c["query"], prompts, c["id"], tid,
                        ref, app, model, transform, device
                    )
                full = predict(-1)
                owner, bounds = geometry(full, w, h, K)
                try:
                    probe = d8.pick_probe(full, w, h)
                except AssertionError as exc:
                    if str(exc) != "Expected D6/D7 gate to trigger":
                        raise
                    probe = None
                stage1 = probe is not None
                stage1_record = {
                    "kind": c["kind"], "id": c["id"],
                    "full": int(len(full)), "trigger": stage1,
                    "probe_tile": int(probe[0]) if stage1 else None,
                }
                immutable_json(OUT / f"stage1_{tag}.json", stage1_record)
                tiles = {}
                confirmed = False
                probe_record = None
                if stage1:
                    tid, fraction, owned, probe_bounds = probe
                    assert np.array_equal(owned, full[owner==tid])
                    zoom = predict(tid)
                    tiles[tid] = zoom
                    confirmed, split, _ = switch_signal(owned, zoom, probe_bounds)
                    probe_record = {
                        "tile": int(tid), "area_fraction": float(fraction),
                        "full_region": int(len(owned)),
                        "zoom_region": int(len(zoom)),
                        "split": int(split), "confirm": bool(confirmed),
                    }
                    immutable_json(OUT / f"probe_{tag}.json", probe_record)
                    if confirmed:
                        for other in range(K*K):
                            if other != tid:
                                tiles[other] = predict(other)
                if confirmed:
                    assert len(tiles) == K*K
                fused, origin, tile_id, details, switched = fuse(
                    full, tiles, w, h, K, confirmed
                )
                route = {
                    "kind": c["kind"], "id": c["id"],
                    "full_count": int(len(full)),
                    "stage1": stage1, "stage2": bool(confirmed),
                    "probe": probe_record,
                    "fused_count": int(len(fused)),
                    "switched_tiles": switched,
                    "tile_decisions": details,
                    "deployment_calls": 1 + int(stage1) + 8*int(confirmed),
                }
                immutable_json(OUT / f"route_{tag}.json", route)
                # Materialization written only AFTER immutable routing decisions.
                fpath = OUT / f"fused_{tag}.npz"
                if fpath.exists():
                    with np.load(fpath, allow_pickle=False) as a:
                        assert np.array_equal(a["boxes"], fused)
                        assert np.array_equal(a["origin"], origin)
                        assert np.array_equal(a["tile"], tile_id)
                else:
                    temp = fpath.with_name(fpath.stem + ".partial.npz")
                    np.savez_compressed(temp, boxes=fused, origin=origin, tile=tile_id)
                    os.replace(temp, fpath)
                print(
                    f"[ROUTE] {c['kind']:9s} id={c['id']:4d} "
                    f"F={len(full):4d} G={int(stage1)} C={int(confirmed)} "
                    f"R={len(fused):4d} switched={switched}",
                    flush=True,
                )
        assert len(list(OUT.glob("route_*.json"))) == len(cases)
        print("[ROUTING LOCKED] 30/30. Diagnostic zoom starts now.", flush=True)

        # PASS B: diagnostic zoom on ALL 15 synthetic, with immutable routes.
        results = []
        with torch.no_grad():
            for c in cases:
                tag = f"{c['kind']}_{c['id']:05d}"
                orig, image, points = prepare_image(c, ann)
                route = json.loads((OUT / f"route_{tag}.json").read_text())
                full = cache_boxes(OUT / f"{tag}_full.npz")
                fused = cache_boxes(OUT / f"fused_{tag}.npz")
                assert len(full) == route["full_count"]
                assert len(fused) == route["fused_count"]
                zoom_n = None
                if c["kind"] == "synthetic":
                    prompts = audit.make_positive_prompts(orig, ann[c["file"]])
                    _, bounds = geometry(full, *image.size, K)
                    counts = []
                    for tid in range(K*K):
                        crop = image.crop(bounds[tid])
                        boxes = cache.predict_cached(
                            f"{tag}_tile{tid}", crop, c["query"], prompts,
                            c["id"], tid, ref, app, model, transform, device
                        )
                        counts.append(len(boxes))
                    zoom_n = int(sum(counts))
                gt = len(points)
                outcome = {
                    "kind": c["kind"], "id": c["id"],
                    "query": c["query"], "gt": int(gt),
                    "full": int(len(full)), "twostage": int(len(fused)),
                    "alwayszoom9": zoom_n,
                    "ae_full": abs(len(full)-gt),
                    "ae_twostage": abs(len(fused)-gt),
                    "ae_zoom9": abs(zoom_n-gt) if zoom_n is not None else None,
                    "coverage_full": coverage(points, full),
                    "coverage_twostage": coverage(points, fused),
                    "stage1": route["stage1"],
                    "stage2": route["stage2"],
                    "switched_tiles": route["switched_tiles"],
                    "deployment_calls": route["deployment_calls"],
                }
                immutable_json(OUT / f"result_{tag}.json", outcome)
                results.append(outcome)
                print(
                    f"[EVAL] {c['kind']:9s} id={c['id']:4d} "
                    f"GT={gt:4d} F={len(full):4d} "
                    f"R={len(fused):4d} Z={str(zoom_n):>4s} "
                    f"AE={outcome['ae_full']:4d}->{outcome['ae_twostage']:4d}",
                    flush=True,
                )

        print("\n[GROUP SUMMARY]")
        for kind in ("synthetic", "natural"):
            rows = [r for r in results if r["kind"] == kind]
            assert len(rows) == 15
            mf, rf = eval_stats(rows, "full")
            mr, rr = eval_stats(rows, "twostage")
            print(
                f"{kind:9s}: n=15 Full MAE={mf:.3f} RMSE={rf:.3f} "
                f"TwoStage MAE={mr:.3f} RMSE={rr:.3f} "
                f"HELP={sum(r['ae_twostage']<r['ae_full'] for r in rows)} "
                f"HARM={sum(r['ae_twostage']>r['ae_full'] for r in rows)} "
                f"G={sum(r['stage1'] for r in rows)} "
                f"C={sum(r['stage2'] for r in rows)}"
            )
            if kind == "synthetic":
                mz, rz = eval_stats(rows, "alwayszoom9")
                missed = sum(
                    r["ae_zoom9"] < r["ae_full"] and not r["stage2"]
                    for r in rows
                )
                print(
                    f"  AlwaysZoom9 MAE={mz:.3f} RMSE={rz:.3f}; "
                    f"missed-zoom-benefit={missed}"
                )
        dep = sum(r["deployment_calls"] for r in results)
        # In this evaluation, all synthetic crops are run diagnostically.
        actual_unique = (
            len(results) + 15*9
            + sum((1+8*int(r["stage2"])) for r in results
                  if r["kind"] == "natural" and r["stage1"])
        )
        print("\n[COST: LOGICAL MODEL CALLS, NOT MEASURED RUNTIME]")
        print("Full-only:", len(results))
        print("Two-stage deployment:", dep)
        print("Evaluation including diagnostic zoom:", actual_unique)
        print("Mixed-selection:", sum(
            0 < len(r["switched_tiles"]) < 9 for r in results
        ))
        print("P15-12E1 COMPLETE / RESERVED ONE-SHOT / NO RETUNING")
    finally:
        hook.remove()
        app.get_boxes_from_prediction = previous
        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()


if __name__ == "__main__":
    main()
