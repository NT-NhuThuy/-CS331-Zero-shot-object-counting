import argparse, json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth
import p15_11c1_fresh_fit_router_v1 as cache
import audit_decoder_query_embeddings as audit

CASES = [
    ("val", 245), ("val", 1230),
    ("val", 24), ("val", 1264),
    ("train", 145), ("train", 2650),
]

OUT = (
    R / "outputs/joint_semantic_counting_v1/"
        "p15_12a_natural_zoom_feasibility_v1"
)

def metadata():
    result = []
    paths = {}

    ann = json.loads(synth.ANNOT.read_text())

    for split, gid in CASES:
        path = (
            R / "generated/fsc147_instance_set_supervision"
                / split / "relation_graph_images.csv"
        )
        paths[split] = path
        g = pd.read_csv(path).sort_values(
            "graph_id"
        ).reset_index(drop=True)

        assert int(g.iloc[gid]["graph_id"]) == gid

        row = g.iloc[gid]
        name = str(row["file_name"])
        image_path = synth.IMAGES / name

        assert image_path.is_file()
        assert name in ann

        pts = np.asarray(
            ann[name]["points"], dtype=float
        )

        gt = int(row["gt_count"])
        native = int(row["baseline_count"])

        assert len(pts) == gt
        assert pts.ndim == 2 and pts.shape[1] >= 2
        assert np.isfinite(pts).all()
        assert 0 <= native <= 900

        result.append({
            "split": split,
            "id": gid,
            "file": name,
            "query": str(row["query"]),
            "gt": gt,
            "native": native,
        })

    return result, paths, ann

def run():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()

    cases, paths, ann = metadata()

    print("=" * 75)
    print("P15-12A — NATURAL-IMAGE FIXED 2x2 ZOOM")
    print("DIAGNOSTIC ONLY / FROZEN MODEL / NO ROUTER")
    print("=" * 75)

    for x in cases:
        print(
            f"{x['split']:5s} id={x['id']:4d} "
            f"{x['query']:15s} "
            f"GT={x['gt']:4d} native={x['native']:4d}"
        )

    if args.preflight:
        print("P15-12A PREFLIGHT PASS / NO GPU")
        return

    import torch
    assert torch.cuda.is_available()

    contract = {
        "version": "P15-12A-v1",
        "cases": cases,
        "partition": "nonoverlap-2x2",
        "threshold": 0.23,
        "prompt": "original_source_exemplars",
        "checkpoint_size": synth.CKPT.stat().st_size,
        "checkpoint_mtime_ns": synth.CKPT.stat().st_mtime_ns,
        "annotation_sha": synth.sha(synth.ANNOT),
        "graph_sha": {
            k: synth.sha(v) for k, v in paths.items()
        },
    }

    OUT.mkdir(parents=True, exist_ok=True)
    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == contract
    else:
        assert not list(OUT.glob("*.npz"))
        synth.atomic_json(cp, contract)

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
            for x in cases:
                split, gid = x["split"], x["id"]
                name = x["file"]
                pts = np.asarray(
                    ann[name]["points"], dtype=float
                )[:, :2]

                with Image.open(synth.IMAGES / name) as im:
                    image = im.convert("RGB")

                prompts = audit.make_positive_prompts(
                    image, ann[name]
                )

                full = cache.predict_cached(
                    f"{split}_{gid:05d}_full",
                    image, x["query"], prompts,
                    gid, -1,
                    ref, app, model, transform, device
                )

                # Stop on native replay mismatch.
                assert len(full) == x["native"], (
                    split, gid, len(full), x["native"]
                )

                full_cov = synth.proposal_diagnostics(
                    full, pts
                )["covered_gt"]

                W, H = image.size
                xe = [0, round(W/2), W]
                ye = [0, round(H/2), H]

                tile_counts = []
                tile_coverage = 0
                point_total = 0

                for tid in range(4):
                    row, col = divmod(tid, 2)

                    x0, x1 = xe[col], xe[col+1]
                    y0, y1 = ye[row], ye[row+1]

                    tile = image.crop(
                        (x0, y0, x1, y1)
                    )

                    boxes = cache.predict_cached(
                        f"{split}_{gid:05d}_tile{tid}",
                        tile, x["query"], prompts,
                        gid, tid,
                        ref, app, model, transform, device
                    )

                    inside_x = (
                        (pts[:, 0] >= x0) &
                        (pts[:, 0] < x1 if col == 0
                         else pts[:, 0] <= x1)
                    )
                    inside_y = (
                        (pts[:, 1] >= y0) &
                        (pts[:, 1] < y1 if row == 0
                         else pts[:, 1] <= y1)
                    )

                    local_pts = pts[
                        inside_x & inside_y
                    ].copy()
                    local_pts -= [x0, y0]

                    point_total += len(local_pts)
                    tile_counts.append(len(boxes))

                    tile_coverage += (
                        synth.proposal_diagnostics(
                            boxes, local_pts
                        )["covered_gt"]
                    )

                assert point_total == x["gt"]

                zoom = sum(tile_counts)
                gain = (
                    abs(x["native"] - x["gt"])
                    - abs(zoom - x["gt"])
                )

                result = {
                    **x,
                    "full_replay": len(full),
                    "full_covered": full_cov,
                    "tile_counts": tile_counts,
                    "zoom_count": zoom,
                    "zoom_covered": tile_coverage,
                    "gain": gain,
                }

                results.append(result)

                print(
                    f"[RESULT] {split}/{gid} "
                    f"GT={x['gt']} full={len(full)} "
                    f"zoom2x2={zoom} "
                    f"AE_gain={gain:+d} "
                    f"cov={full_cov}->{tile_coverage} "
                    f"tiles={tile_counts}",
                    flush=True
                )

    finally:
        hook.remove()
        app.get_boxes_from_prediction = previous
        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()

    for split in ("val", "train"):
        subset = [
            x for x in results if x["split"] == split
        ]

        gt = np.array(
            [x["gt"] for x in subset], dtype=float
        )
        full = np.array(
            [x["native"] for x in subset], dtype=float
        )
        zoom = np.array(
            [x["zoom_count"] for x in subset],
            dtype=float
        )

        a = np.abs(full - gt)
        b = np.abs(zoom - gt)

        print(
            f"[SUMMARY] {split.upper()} "
            f"n={len(subset)} "
            f"Full_MAE={a.mean():.3f} "
            f"Zoom_MAE={b.mean():.3f} "
            f"HELP={(b<a).sum()} "
            f"HARM={(b>a).sum()}"
        )

    print("P15-12A COMPLETE")
    print("EXPLORATORY ONLY / NO TRAIN / NO TEST")

if __name__ == "__main__":
    run()
