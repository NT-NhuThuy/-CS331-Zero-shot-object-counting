#!/usr/bin/env python3
"""P15-12D2: CPU-only analysis of P15-12D1 cached detections."""

import sys
import json
from pathlib import Path
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth

BASE = R / "outputs/joint_semantic_counting_v1"
P = BASE / "p15_12d1_hybrid_evidence_pilot_v1"
D0 = BASE / "p15_12d0_hybrid_protocol_v1/manifest.json"

IOU_THRESHOLD = 0.50
AREA_RATIO = 0.25


def load_boxes(tag, gid, tid):
    jp = P / f"{tag}.json"
    zp = P / f"{tag}.npz"

    assert jp.is_file() and zp.is_file(), tag

    meta = json.loads(jp.read_text())

    assert meta["status"] == "PASS"
    assert int(meta["graph_id"]) == gid
    assert int(meta["tile_id"]) == tid

    with np.load(zp, allow_pickle=False) as z:
        boxes = z["boxes"].astype(np.float64)

    assert boxes.ndim == 2 and boxes.shape[1] == 4
    assert len(boxes) == int(meta["count"])
    assert np.isfinite(boxes).all()

    return boxes


def geometry_agreement(a, b):
    """Greedy one-to-one IoU matching. Diagnostic only."""
    if len(a) == 0 or len(b) == 0:
        return 0, len(b)

    lo = np.maximum(
        a[:, None, :2], b[None, :, :2]
    )
    hi = np.minimum(
        a[:, None, 2:], b[None, :, 2:]
    )

    wh = np.maximum(hi - lo, 0)
    inter = wh[..., 0] * wh[..., 1]

    aa = np.prod(
        np.maximum(a[:, 2:] - a[:, :2], 0),
        axis=1
    )
    bb = np.prod(
        np.maximum(b[:, 2:] - b[:, :2], 0),
        axis=1
    )

    union = aa[:, None] + bb[None, :] - inter
    iou = inter / np.maximum(union, 1e-12)

    rr, cc = np.where(iou >= IOU_THRESHOLD)
    order = np.argsort(-iou[rr, cc], kind="stable")

    used_a = set()
    used_b = set()

    for pos in order:
        i = int(rr[pos])
        j = int(cc[pos])

        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)

    matched = len(used_b)

    return matched, len(b) - matched


def split_evidence(full, zoom):
    if not len(full) or not len(zoom):
        return 0

    centers = (zoom[:, :2] + zoom[:, 2:]) / 2

    fa = np.prod(
        np.maximum(full[:, 2:] - full[:, :2], 0),
        axis=1
    )
    za = np.prod(
        np.maximum(zoom[:, 2:] - zoom[:, :2], 0),
        axis=1
    )

    inside = (
        (centers[None, :, 0] >= full[:, None, 0])
        & (centers[None, :, 0] <= full[:, None, 2])
        & (centers[None, :, 1] >= full[:, None, 1])
        & (centers[None, :, 1] <= full[:, None, 3])
    )

    small = za[None, :] <= AREA_RATIO * fa[:, None]

    return int(
        ((inside & small).sum(axis=1) >= 2).sum()
    )


def coverage(boxes, points):
    """GT points inside at least one predicted box."""
    if not len(boxes) or not len(points):
        return 0

    covered = np.zeros(len(points), dtype=bool)

    for start in range(0, len(boxes), 128):
        b = boxes[start:start + 128]

        inside = (
            (points[:, None, 0] >= b[None, :, 0])
            & (points[:, None, 0] <= b[None, :, 2])
            & (points[:, None, 1] >= b[None, :, 1])
            & (points[:, None, 1] <= b[None, :, 3])
        )

        covered |= inside.any(axis=1)

    return int(covered.sum())


def main():
    contract = json.loads(
        (P / "contract.json").read_text()
    )

    assert contract["version"] == "P15-12D1-FROZEN-V1"
    assert contract["d0_sha256"] == synth.sha(D0)
    assert float(contract["threshold"]) == 0.23

    cases = contract["cases"]
    assert len(cases) == 8

    kinds = [x["kind"] for x in cases]
    assert kinds.count("synthetic") == 4
    assert kinds.count("over") == 2
    assert kinds.count("stable") == 2

    annotations = json.loads(synth.ANNOT.read_text())

    all_tiles = []

    print("=" * 86)
    print("P15-12D2 — REGIONAL EVIDENCE RECONCILIATION AUDIT")
    print("8 DEV SOURCES / CACHE ONLY / CPU")
    print("=" * 86)

    for case in cases:
        gid = int(case["id"])
        kind = case["kind"]
        k = int(case["k"])
        tag = f"{kind}_{gid:05d}"

        previous = json.loads(
            (P / f"result_{tag}.json").read_text()
        )

        with Image.open(
            synth.IMAGES / case["file"]
        ) as im:
            original = im.convert("RGB")

        if kind == "synthetic":
            image, points = synth.make_mosaic(
                original,
                annotations[case["file"]]["points"],
                k
            )
        else:
            image = original
            points = annotations[case["file"]]["points"]

        points = np.asarray(points, dtype=float)[:, :2]

        target_gt = int(case["gt"]) * (
            k*k if kind == "synthetic" else 1
        )
        assert len(points) == target_gt

        full = load_boxes(tag + "_full", gid, -1)
        assert len(full) == int(previous["full"])

        W, H = image.size
        xe = [round(i*W/k) for i in range(k+1)]
        ye = [round(i*H/k) for i in range(k+1)]

        fc = (full[:, :2] + full[:, 2:]) / 2

        fcol = np.searchsorted(
            xe[1:-1], fc[:, 0], side="right"
        )
        frow = np.searchsorted(
            ye[1:-1], fc[:, 1], side="right"
        )
        owner = frow*k + fcol

        gcol = np.searchsorted(
            xe[1:-1], points[:, 0], side="right"
        )
        grow = np.searchsorted(
            ye[1:-1], points[:, 1], side="right"
        )
        gt_owner = grow*k + gcol

        assert ((owner >= 0) & (owner < k*k)).all()
        assert ((gt_owner >= 0) & (gt_owner < k*k)).all()

        total_zoom = 0
        total_split = 0
        tile_rows = []

        print(
            f"\n[{kind.upper()} {gid}] {case['query']}"
        )
        print(
            " tile   GT  full  zoom   gain "
            " split match unmatched coverage(F/Z)"
        )

        for tid in range(k*k):
            r, c = divmod(tid, k)

            x0, x1 = xe[c], xe[c+1]
            y0, y1 = ye[r], ye[r+1]

            zoom = load_boxes(
                tag + f"_tile{tid}", gid, tid
            )

            mapped = zoom.copy()
            mapped[:, [0, 2]] += x0
            mapped[:, [1, 3]] += y0

            owned = full[owner == tid]
            local_gt = points[gt_owner == tid]

            nf = len(owned)
            nz = len(zoom)
            ng = len(local_gt)

            split = split_evidence(owned, mapped)
            matched, unmatched = geometry_agreement(
                owned, mapped
            )

            # GT diagnostic only. Full coverage uses all
            # full-image boxes, including boundary crossings.
            cf = coverage(full, local_gt)
            cz = coverage(mapped, local_gt)

            local_gain = abs(nf-ng) - abs(nz-ng)

            tile_row = {
                "kind": kind,
                "id": gid,
                "tile": tid,
                "gt": ng,
                "full": nf,
                "zoom": nz,
                "gain": local_gain,
                "split": split,
                "matched": matched,
                "unmatched": unmatched,
                "coverage_full": cf,
                "coverage_zoom": cz,
            }

            tile_rows.append(tile_row)
            all_tiles.append(tile_row)

            total_zoom += nz
            total_split += split

            print(
                f" {tid:4d} {ng:4d} {nf:5d} {nz:5d}"
                f" {local_gain:+6d} {split:5d}"
                f" {matched:5d} {unmatched:9d}"
                f" {cf:4d}/{cz:<4d}"
            )

        assert total_zoom == int(previous["zoom"])
        assert total_split == int(
            previous["split_evidence"]
        )
        assert sum(x["gt"] for x in tile_rows) == target_gt
        assert sum(x["full"] for x in tile_rows) == len(full)

        full_ae = abs(len(full) - target_gt)
        zoom_ae = abs(total_zoom - target_gt)

        assert full_ae == int(previous["ae_full"])
        assert zoom_ae == int(previous["ae_zoom"])

        print(
            f"  [IMAGE] GT={target_gt} "
            f"F={len(full)} Z={total_zoom} "
            f"AE={full_ae}->{zoom_ae} "
            f"gain={full_ae-zoom_ae:+d} "
            f"split={total_split}"
        )

    print("\n[1] SPLIT SIGNAL VS LOCAL OUTCOME")

    for condition, selected in [
        ("SPLIT PRESENT", [
            x for x in all_tiles if x["split"] > 0
        ]),
        ("SPLIT ABSENT", [
            x for x in all_tiles if x["split"] == 0
        ]),
    ]:
        help_n = sum(x["gain"] > 0 for x in selected)
        harm_n = sum(x["gain"] < 0 for x in selected)
        same_n = sum(x["gain"] == 0 for x in selected)

        print(
            f"{condition:14s} n={len(selected):2d} "
            f"HELP={help_n} HARM={harm_n} SAME={same_n}"
        )

    print("\n[2] SOURCE-LEVEL GROUP SUMMARY")

    for kind in ("synthetic", "over", "stable"):
        subset = [
            x for x in cases if x["kind"] == kind
        ]

        gains = []
        splits = []

        for x in subset:
            tag = f"{kind}_{int(x['id']):05d}"
            result = json.loads(
                (P / f"result_{tag}.json").read_text()
            )

            gains.append(result["gain"])
            splits.append(result["split_evidence"])

        print(
            f"{kind:9s} sources={len(subset)} "
            f"HELP={sum(v>0 for v in gains)} "
            f"HARM={sum(v<0 for v in gains)} "
            f"split_values={splits}"
        )

    print("\nP15-12D2 COMPLETE")
    print("READ ONLY / NO GPU / NO MODEL INFERENCE")
    print("DEV ONLY / NO RESERVED / NO VAL / NO TEST")
    print("GT USED FOR DIAGNOSTICS ONLY")


if __name__ == "__main__":
    main()
