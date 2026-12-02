#!/usr/bin/env python3
"""
P15-08A: Frozen CountGD++ Multi-scale TRAIN Pilot.

Compare:
  1. Full-image CountGD
  2. Raw sum of predictions across four overlapping crops
  3. Spatial-owner filtered crop predictions

Other than the 3 original FSC147 exemplar points,
GT is used only for sampling and diagnostics.

No model training. No VAL/TEST access.
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

COUNTGD = ROOT / "third_party/CountGDPlusPlus"
CKPT = COUNTGD / "checkpoints/countgd_plusplus.pth"

META = ROOT / "generated/fsc147_instance_reasoning/train.csv"

GRAPH = (
    ROOT / "generated/fsc147_instance_set_supervision/"
    "train/relation_graph_images.csv"
)

ANNOT = (
    ROOT / "data/fscd147/FSC147_384_V2/"
    "annotations/annotation_FSC147_384.json"
)

IMAGES = (
    ROOT / "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)

BASE_OUT = (
    ROOT / "outputs/joint_semantic_counting_v1/"
    "p15_08c_multiscale_replication_v1"
)


def digest(path):
    h = hashlib.sha256()

    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)

    return h.hexdigest()


def atomic_json(path, obj):
    tmp = path.with_name(path.name + ".tmp")

    with open(tmp, "w") as f:
        json.dump(
            obj, f, indent=2,
            sort_keys=True, allow_nan=False
        )

    os.replace(tmp, path)



def sample_indices(meta, n_per_bin, seed):
    """
    Replication sample selected ONLY using cached
    CountGD full-image predictions.

    Exclude every image used in previous smoke/pilot.
    Never select based on GT counts.
    """
    graph = pd.read_csv(GRAPH)

    assert len(graph) == len(meta)

    names = meta["file_name"].astype(str).to_numpy()

    assert np.array_equal(
        names,
        graph["file_name"].astype(str).to_numpy()
    )

    counts = graph["baseline_count"].to_numpy(float)

    assert np.isfinite(counts).all()
    assert (counts >= 0).all()
    assert (counts <= 900).all()

    previous = (
        ROOT / "outputs/joint_semantic_counting_v1/"
        "p15_08a_multiscale_train_pilot_v1"
    )

    excluded = set()

    for tag in ("smoke", "pilot"):
        contract = previous / tag / "contract.json"

        assert contract.is_file(), (
            f"Missing earlier selection contract: {contract}"
        )

        old = json.loads(contract.read_text())

        for idx in old["selected_ids"]:
            excluded.add(str(names[int(idx)]))

    print("[REPLICATION] Excluded previous image names:",
          len(excluded), flush=True)

    eligible = ~np.isin(names, list(excluded))

    groups = [
        ("count_0_150", (counts <= 150)),
        ("count_151_600", (counts > 150) & (counts <= 600)),
        ("count_601_899", (counts > 600) & (counts < 900)),
        ("count_900", counts == 900),
    ]

    rng = np.random.default_rng(seed)
    selected = []
    used_names = set()

    for label, mask in groups:
        pool = np.flatnonzero(mask & eligible)
        pool = rng.permutation(pool)

        chosen = []

        for idx in pool:
            idx = int(idx)
            name = str(names[idx])

            if name in used_names:
                continue

            chosen.append(idx)
            used_names.add(name)

            if len(chosen) >= n_per_bin:
                break

        selected.extend(chosen)

        print(
            f"[REPLICATION] {label:16s} "
            f"eligible={len(pool):4d} "
            f"selected={len(chosen):2d}",
            flush=True
        )

    assert len(selected) > 0
    assert len(selected) == len(set(selected))

    assert not (
        set(names[selected]) & excluded
    ), "STOP: Previous pilot overlap"

    print(
        "[REPLICATION] New images only: PASS",
        flush=True
    )

    return sorted(selected)


def load_manifest(n_per_bin, seed):
    required = [
        CKPT,
        META,
        GRAPH,
        ANNOT,
        SCRIPTS / "audit_decoder_query_embeddings.py",
    ]

    for p in required:
        if not p.is_file():
            raise FileNotFoundError(str(p))

    meta = pd.read_csv(META)
    graph = pd.read_csv(GRAPH)

    assert len(meta) == len(graph)

    assert {
        "file_name", "query", "gt_count"
    }.issubset(meta.columns)

    assert {
        "graph_id", "file_name",
        "query", "gt_count",
        "baseline_count"
    }.issubset(graph.columns)

    assert np.array_equal(
        graph["graph_id"].to_numpy(int),
        np.arange(len(graph)),
    )

    for column in ("file_name", "query"):
        assert np.array_equal(
            meta[column].astype(str).to_numpy(),
            graph[column].astype(str).to_numpy(),
        ), f"Manifest alignment mismatch: {column}"

    assert np.allclose(
        meta["gt_count"].to_numpy(float),
        graph["gt_count"].to_numpy(float),
        rtol=0,
        atol=0,
    )

    selected = sample_indices(meta, n_per_bin, seed)
    assert len(selected) > 0

    with open(ANNOT) as f:
        annotations = json.load(f)

    for idx in selected:
        row = meta.iloc[idx]
        name = str(row["file_name"])

        assert name in annotations, name
        assert (IMAGES / name).is_file(), name

        assert len(annotations[name]["points"]) == int(
            row["gt_count"]
        )

    return meta, graph, annotations, selected


def coverage(points, boxes):
    if len(points) == 0 or len(boxes) == 0:
        return 0

    pts = np.asarray(points, dtype=np.float32)
    boxes = np.asarray(boxes, dtype=np.float32)

    covered = np.zeros(len(pts), dtype=bool)

    for start in range(0, len(boxes), 256):
        b = boxes[start:start + 256]

        inside = (
            (pts[None, :, 0] >= b[:, None, 0])
            & (pts[None, :, 0] <= b[:, None, 2])
            & (pts[None, :, 1] >= b[:, None, 1])
            & (pts[None, :, 1] <= b[:, None, 3])
        )

        covered |= inside.any(axis=0)

    return int(covered.sum())


def raw_inference(
    audit, app, model, transform,
    device, image, query, prompts, threshold
):
    import torch

    audit.RAW_CAPTURE.clear()
    audit.HS_CAPTURE.clear()

    with torch.no_grad():
        app.predict(
            model,
            transform,
            image,
            query,
            prompts,
            [],
            [],
            device,
        )

    if not audit.RAW_CAPTURE:
        raise RuntimeError("RAW_CAPTURE failed")

    raw = audit.RAW_CAPTURE

    input_ids = raw["input_ids"].numpy()
    logits = raw["logits"].numpy()
    norm_boxes = raw["boxes"].numpy()

    assert logits.ndim == 2
    assert norm_boxes.ndim == 2
    assert len(norm_boxes) == len(logits)

    period_positions = np.flatnonzero(
        input_ids == 1012
    )

    if len(period_positions) == 0:
        raise RuntimeError("Missing period token")

    split_idx = int(period_positions[0])

    positive_score = logits[
        :, :split_idx + 1
    ].max(axis=1)

    rest = logits[:, split_idx + 1:]

    if rest.shape[1]:
        rest_score = rest.max(axis=1)
    else:
        rest_score = np.zeros_like(positive_score)

    keep = (
        (positive_score > threshold)
        & (positive_score > rest_score)
    )

    boxes = audit.cxcywh_to_xyxy(
        norm_boxes[keep],
        *image.size,
    )

    boxes = np.asarray(boxes, dtype=np.float32)

    assert boxes.ndim == 2
    assert boxes.shape[1] == 4

    return boxes, int(len(logits)), int(keep.sum())



def retained_scores_from_capture(audit, threshold):
    raw = audit.RAW_CAPTURE
    ids = raw["input_ids"].numpy()
    logits = raw["logits"].numpy()

    periods = np.flatnonzero(ids == 1012)
    assert len(periods) > 0
    split = int(periods[0])

    positive = logits[:, :split + 1].max(axis=1)
    other = logits[:, split + 1:]

    negative = (
        other.max(axis=1)
        if other.shape[1]
        else np.zeros_like(positive)
    )

    keep = (
        (positive > threshold)
        & (positive > negative)
    )

    return np.asarray(
        positive[keep], dtype=np.float32
    )


def tiles_for_image(width, height, fraction):
    crop_w = max(
        1, min(width, round(width * fraction))
    )

    crop_h = max(
        1, min(height, round(height * fraction))
    )

    for row in (0, 1):
        for col in (0, 1):
            x0 = 0 if col == 0 else width - crop_w
            y0 = 0 if row == 0 else height - crop_h

            yield col, row, (
                x0, y0,
                x0 + crop_w,
                y0 + crop_h,
            )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight", action="store_true"
    )

    parser.add_argument(
        "--resume", action="store_true"
    )

    parser.add_argument(
        "--n-per-bin", type=int, default=2
    )

    parser.add_argument(
        "--seed", type=int, default=1508
    )

    parser.add_argument(
        "--crop-fraction", type=float, default=0.60
    )

    parser.add_argument(
        "--threshold", type=float, default=0.23
    )

    parser.add_argument(
        "--tag",
        choices=("smoke", "pilot"),
        default="pilot",
    )

    args = parser.parse_args()

    assert 0.5 < args.crop_fraction <= 1.0
    assert 0 < args.threshold < 1
    assert args.n_per_bin >= 1

    meta, graph, annotations, selected = load_manifest(
        args.n_per_bin, args.seed
    )

    print("=" * 78)
    print("P15-08A — FROZEN MULTI-SCALE TRAIN PILOT")
    print("=" * 78)

    print("Selected graph_ids:", selected)

    for idx in selected:
        r = meta.iloc[idx]

        print(
            f"  graph={idx} "
            f"query={r['query']} "
            f"GT={int(r['gt_count'])} "
            f"file={r['file_name']}"
        )

    if args.preflight:
        print("P15-08A PREFLIGHT PASS")
        print("NO GPU / NO MODEL INFERENCE")
        return

    import torch

    assert torch.cuda.is_available(), (
        "CUDA unavailable; GPU pilot cannot run"
    )

    sys.path.insert(0, str(SCRIPTS))

    import audit_decoder_query_embeddings as audit

    app = audit.countgd_app

    out = BASE_OUT / args.tag

    contract = {
        "version": 1,
        "seed": args.seed,
        "n_per_bin": args.n_per_bin,
        "crop_fraction": args.crop_fraction,
        "threshold": args.threshold,
        "selected_ids": selected,
        "train_manifest_sha256": digest(META),
        "graph_sha256": digest(GRAPH),
        "annotation_sha256": digest(ANNOT),
        "checkpoint_size": CKPT.stat().st_size,
        "checkpoint_mtime_ns": CKPT.stat().st_mtime_ns,
    }

    contract_path = out / "contract.json"

    if out.exists():
        assert args.resume, (
            "Existing output: use --resume"
        )

        assert contract_path.is_file()

        assert json.loads(
            contract_path.read_text()
        ) == contract, "Resume contract mismatch"

    else:
        out.mkdir(
            parents=True, exist_ok=False
        )

        atomic_json(contract_path, contract)

    print("\n[MODEL] Loading frozen CountGD++")

    device = app.get_device()

    cfg = app.get_args_parser().parse_args([])

    original_cwd = os.getcwd()

    try:
        os.chdir(COUNTGD)

        cfg.pretrain_model_path = (
            "checkpoints/countgd_plusplus.pth"
        )

        model, transform = (
            app.build_model_and_transforms(cfg)
        )

    finally:
        os.chdir(original_cwd)

    model = model.to(device).eval()

    for param in model.parameters():
        param.requires_grad_(False)

    hook = model.class_embed[-1].register_forward_pre_hook(
        audit.decoder_hook
    )

    original_get_boxes = app.get_boxes_from_prediction

    app.get_boxes_from_prediction = (
        audit.capture_raw_prediction
    )

    try:
        for position, idx in enumerate(selected, 1):
            dest = out / f"graph_{idx:05d}.json"

            boxdest = out / f"graph_{idx:05d}_boxes.npz"

            if dest.is_file() and boxdest.is_file():
                previous = json.loads(dest.read_text())

                assert previous["graph_id"] == idx
                assert previous["status"] == "PASS"

                print(
                    f"[SKIP {position}/{len(selected)}] "
                    f"graph={idx}",
                    flush=True,
                )

                continue

            row = meta.iloc[idx]

            name = str(row["file_name"])
            query = str(row["query"])
            gt = int(row["gt_count"])

            annotation = annotations[name]
            points = annotation["points"]

            with Image.open(IMAGES / name) as im:
                image = im.convert("RGB")

            width, height = image.size

            # Same FSC147 visual-exemplar protocol
            # as the original full-image extractor.
            prompts = audit.make_positive_prompts(
                image, annotation
            )

            full_boxes, full_raw, full_count = raw_inference(
                audit, app, model, transform,
                device, image, query,
                prompts, args.threshold,
            )

            full_scores = retained_scores_from_capture(
                audit, args.threshold
            )
            assert len(full_scores) == len(full_boxes)

            tile_boxes = []
            owner_boxes = []
            tile_scores = []
            owner_scores = []
            tile_ids = []
            owner_tile_ids = []
            tile_details = []

            for col, tile_row, bounds in tiles_for_image(
                width, height, args.crop_fraction
            ):
                x0, y0, x1, y1 = bounds

                crop = image.crop(bounds)

                boxes, raw_count, retained = raw_inference(
                    audit, app, model, transform,
                    device, crop, query,
                    prompts, args.threshold,
                )

                scores = retained_scores_from_capture(
                    audit, args.threshold
                )
                assert len(scores) == len(boxes)

                # Transform crop boxes to original pixels.
                if len(boxes):
                    boxes[:, [0, 2]] += x0
                    boxes[:, [1, 3]] += y0

                cx = (
                    boxes[:, 0] + boxes[:, 2]
                ) / 2

                cy = (
                    boxes[:, 1] + boxes[:, 3]
                ) / 2

                # Exclusive spatial-owner assignment.
                # This removes repeated crop-center regions,
                # NOT every possible duplicated instance.
                belongs_x = (
                    cx < width / 2
                    if col == 0
                    else cx >= width / 2
                )

                belongs_y = (
                    cy < height / 2
                    if tile_row == 0
                    else cy >= height / 2
                )

                owner = belongs_x & belongs_y

                tile_boxes.append(boxes)
                owner_boxes.append(boxes[owner])
                tile_scores.append(scores)
                owner_scores.append(scores[owner])

                tile_id = tile_row * 2 + col
                tile_ids.append(
                    np.full(len(boxes), tile_id, np.int32)
                )
                owner_tile_ids.append(
                    np.full(int(owner.sum()), tile_id, np.int32)
                )

                tile_details.append({
                    "tile": [col, tile_row],
                    "bounds": list(bounds),
                    "raw_queries": raw_count,
                    "retained": retained,
                    "owner_count": int(owner.sum()),
                })

            raw_all = np.concatenate(
                tile_boxes, axis=0
            )

            owner_all = np.concatenate(
                owner_boxes, axis=0
            )

            raw_scores = np.concatenate(tile_scores)
            kept_scores = np.concatenate(owner_scores)

            assert len(raw_scores) == len(raw_all)
            assert len(kept_scores) == len(owner_all)

            result = {
                "status": "PASS",
                "graph_id": idx,
                "file_name": name,
                "query": query,
                "gt_count": gt,
                "num_exemplars": 3,
                "full_raw_queries": full_raw,
                "full_replay_count": full_count,
                "cached_native_count": int(round(
                    float(graph.iloc[idx]["baseline_count"])
                )),
                "tile_raw_count": len(raw_all),
                "tile_owner_count": len(owner_all),
                "full_covered_gt": coverage(
                    points, full_boxes
                ),
                "raw_tile_covered_gt": coverage(
                    points, raw_all
                ),
                "owner_tile_covered_gt": coverage(
                    points, owner_all
                ),
                "parts": tile_details,
            }

            # Keep original P15-08A JSON immutable.
            if dest.is_file():
                replay = out / f"graph_{idx:05d}_boxes_replay.json"
                atomic_json(replay, result)
                original = json.loads(dest.read_text())
                for key in (
                    "full_replay_count",
                    "tile_raw_count",
                    "tile_owner_count",
                ):
                    if original[key] != result[key]:
                        print(
                            f"[REPLAY DIFFERENCE] graph={idx} "
                            f"{key}: old={original[key]} "
                            f"new={result[key]}",
                            flush=True,
                        )
            else:
                atomic_json(dest, result)

            # Write box cache last: presence means complete.
            tmp = boxdest.with_name(boxdest.name + ".tmp")
            with open(tmp, "wb") as f:
                np.savez_compressed(
                    f,
                    full_boxes=full_boxes,
                    full_scores=full_scores,
                    tile_boxes=raw_all,
                    tile_scores=raw_scores,
                    owner_boxes=owner_all,
                    owner_scores=kept_scores,
                    tile_ids=np.concatenate(tile_ids),
                    owner_tile_ids=np.concatenate(owner_tile_ids),
                )
            os.replace(tmp, boxdest)

            print(
                f"[DONE {position}/{len(selected)}] "
                f"graph={idx} GT={gt} "
                f"full={full_count} "
                f"tile_raw={len(raw_all)} "
                f"tile_owner={len(owner_all)} "
                f"coverage_full={result['full_covered_gt']} "
                f"coverage_owner={result['owner_tile_covered_gt']}",
                flush=True,
            )

    finally:
        hook.remove()

        app.get_boxes_from_prediction = (
            original_get_boxes
        )

        audit.RAW_CAPTURE.clear()
        audit.HS_CAPTURE.clear()

    rows = []

    for idx in selected:
        dest = out / f"graph_{idx:05d}.json"

        assert dest.is_file(), (
            f"Incomplete pilot: {dest}"
        )

        rows.append(json.loads(dest.read_text()))

    df = pd.DataFrame(rows)

    gt = df["gt_count"].to_numpy(float)

    print("\n" + "=" * 78)
    print("P15-08A — FINAL TRAIN PILOT RESULTS")
    print("=" * 78)

    for name in (
        "cached_native_count",
        "full_replay_count",
        "tile_raw_count",
        "tile_owner_count",
    ):
        pred = df[name].to_numpy(float)

        mae = np.abs(pred - gt).mean()

        rmse = np.sqrt(
            np.mean((pred - gt) ** 2)
        )

        print(
            f"{name:23s} "
            f"MAE={mae:.4f} "
            f"RMSE={rmse:.4f}"
        )

    parity = int((
        df["full_replay_count"]
        == df["cached_native_count"]
    ).sum())

    print(
        "Full-image replay exact parity:",
        parity, "/", len(df)
    )

    coverage_gain = int((
        df["owner_tile_covered_gt"]
        - df["full_covered_gt"]
    ).sum())

    print(
        "Owner-tile GT coverage gain:",
        coverage_gain
    )

    print("\nP15-08A COMPLETE")
    print("TRAIN ONLY / NO VAL / NO TEST")


if __name__ == "__main__":
    main()
