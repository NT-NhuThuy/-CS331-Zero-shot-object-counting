#!/usr/bin/env python3
"""P15-12D4: materialize D3 regional selections into actual boxes."""

import sys, json, hashlib, os
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth

BASE = R / "outputs/joint_semantic_counting_v1"
D0 = BASE / "p15_12d0_hybrid_protocol_v1/manifest.json"
D1 = BASE / "p15_12d1_hybrid_evidence_pilot_v1"
OUT = BASE / "p15_12d4_fused_box_audit_v1"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(tag, gid, tid):
    jp = D1 / (tag + ".json")
    zp = D1 / (tag + ".npz")

    meta = json.loads(jp.read_text())
    assert (
        meta["status"], meta["graph_id"], meta["tile_id"]
    ) == ("PASS", gid, tid)

    with np.load(zp, allow_pickle=False) as z:
        boxes = z["boxes"].astype(np.float64)

    assert boxes.ndim == 2 and boxes.shape[1] == 4
    assert len(boxes) == int(meta["count"])
    assert np.isfinite(boxes).all()
    assert np.all(boxes[:, 2:] >= boxes[:, :2])

    return boxes


def split_signal(full, zoom):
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

    small = za[None, :] <= 0.25 * fa[:, None]

    return int(
        ((inside & small).sum(axis=1) >= 2).sum()
    )


def coverage(boxes, points):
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
        (D1 / "contract.json").read_text()
    )

    assert contract["version"] == "P15-12D1-FROZEN-V1"
    assert contract["d0_sha256"] == sha(D0)

    cases = contract["cases"]
    assert len(cases) == 8

    ann = json.loads(synth.ANNOT.read_text())

    spec = {
        "version": "P15-12D4-REGION-SWITCH-V1",
        "d0_sha256": sha(D0),
        "d1_contract_sha256": sha(D1 / "contract.json"),
        "rule": "split>=1 AND zoom>=2*max(full,1)",
        "zoom_coordinates": "clip_to_tile_then_shift",
        "full_coordinates": "preserve_original",
        "gt_policy": "evaluation_only"
    }

    OUT.mkdir(parents=True, exist_ok=True)
    cp = OUT / "contract.json"

    if cp.exists():
        assert json.loads(cp.read_text()) == spec
    else:
        assert not list(OUT.glob("*.npz"))
        assert not list(OUT.glob("result_*.json"))
        synth.atomic_json(cp, spec)

    groups = defaultdict(list)

    print("=" * 79)
    print("P15-12D4 — MATERIALIZED REGION-LEVEL FUSED BOXES")
    print("CACHE ONLY / FROZEN RULE / CPU")
    print("=" * 79)

    for case in cases:
        gid = int(case["id"])
        kind = case["kind"]
        k = int(case["k"])
        tag = f"{kind}_{gid:05d}"

        prev = json.loads(
            (D1 / f"result_{tag}.json").read_text()
        )

        with Image.open(synth.IMAGES / case["file"]) as im:
            original = im.convert("RGB")

        if kind == "synthetic":
            image, points = synth.make_mosaic(
                original,
                ann[case["file"]]["points"],
                k
            )
        else:
            image = original
            points = ann[case["file"]]["points"]

        points = np.asarray(
            points, dtype=np.float64
        )[:, :2]

        gt = int(prev["target_gt"])
        assert len(points) == gt

        W, H = image.size
        xe = [round(i * W / k) for i in range(k + 1)]
        ye = [round(i * H / k) for i in range(k + 1)]

        full = load(tag + "_full", gid, -1)
        assert len(full) == int(prev["full"])

        centers = (full[:, :2] + full[:, 2:]) / 2

        cols = np.searchsorted(
            xe[1:-1], centers[:, 0], side="right"
        )
        rows = np.searchsorted(
            ye[1:-1], centers[:, 1], side="right"
        )

        owner = rows * k + cols

        assert (
            (owner >= 0) & (owner < k*k)
        ).all()

        combined = []
        sources = []
        tile_ids = []
        switched = []
        tile_decisions = []

        zoom_total = 0
        seam_touches = 0

        for tid in range(k*k):
            rr, cc = divmod(tid, k)

            x0, x1 = xe[cc], xe[cc+1]
            y0, y1 = ye[rr], ye[rr+1]

            owned = full[owner == tid]
            local = load(
                tag + f"_tile{tid}", gid, tid
            )

            zoom_total += len(local)

            mapped = local.copy()
            mapped[:, [0, 2]] += x0
            mapped[:, [1, 3]] += y0

            split = split_signal(owned, mapped)

            old_tile = prev["tiles"][tid]

            assert (
                int(old_tile["tile"]),
                int(old_tile["full"]),
                int(old_tile["zoom"]),
                int(old_tile["split_evidence"])
            ) == (
                tid, len(owned), len(local), split
            )

            use_zoom = (
                split >= 1
                and len(local) >= 2 * max(len(owned), 1)
            )

            if use_zoom:
                selected = mapped.copy()

                # Giữ regional boxes bên trong crop gốc.
                selected[:, [0, 2]] = np.clip(
                    selected[:, [0, 2]], x0, x1
                )
                selected[:, [1, 3]] = np.clip(
                    selected[:, [1, 3]], y0, y1
                )

                assert np.all(
                    selected[:, 2:] > selected[:, :2]
                ), f"Degenerate box: {tag}/{tid}"

                # Đếm boxes nằm gần ranh giới crop nội bộ.
                near = np.zeros(
                    len(selected), dtype=bool
                )

                if cc > 0:
                    near |= selected[:, 0] <= x0 + 2
                if cc < k-1:
                    near |= selected[:, 2] >= x1 - 2
                if rr > 0:
                    near |= selected[:, 1] <= y0 + 2
                if rr < k-1:
                    near |= selected[:, 3] >= y1 - 2

                seam_touches += int(near.sum())

                switched.append(tid)
                origin = 1

            else:
                selected = owned.copy()
                origin = 0

            combined.append(selected)
            sources.extend(
                [origin] * len(selected)
            )
            tile_ids.extend(
                [tid] * len(selected)
            )

            tile_decisions.append({
                "tile": tid,
                "full": len(owned),
                "zoom": len(local),
                "split": split,
                "selected_zoom": bool(use_zoom)
            })

        assert zoom_total == int(prev["zoom"])

        if not switched:
            # Bảo toàn chính xác full predictions.
            fused = full.copy()
            origin = np.zeros(
                len(full), dtype=np.uint8
            )
            tile = owner.astype(np.int16)

        else:
            fused = np.concatenate(
                combined, axis=0
            )
            origin = np.asarray(
                sources, dtype=np.uint8
            )
            tile = np.asarray(
                tile_ids, dtype=np.int16
            )

        expected_count = sum(
            t["zoom"] if t["selected_zoom"]
            else t["full"]
            for t in tile_decisions
        )

        assert len(fused) == expected_count
        assert len(origin) == len(tile) == len(fused)
        assert np.isfinite(fused).all()

        if not switched:
            assert np.array_equal(fused, full)

        if len(switched) == k*k:
            assert len(fused) == zoom_total

        full_cov = coverage(full, points)
        fused_cov = coverage(fused, points)

        ae_full = abs(len(full) - gt)
        ae_fused = abs(len(fused) - gt)

        assert ae_full == int(prev["ae_full"])

        record = {
            "id": gid,
            "kind": kind,
            "query": case["query"],
            "gt": gt,
            "full": len(full),
            "zoom": zoom_total,
            "fused": len(fused),
            "full_ae": ae_full,
            "fused_ae": ae_fused,
            "coverage_full": full_cov,
            "coverage_fused": fused_cov,
            "switched_tiles": switched,
            "seam_contact_zoom_boxes": seam_touches,
            "tiles": tile_decisions
        }

        # Lưu bounding boxes thật cùng nguồn gốc.
        npz = OUT / f"fused_{tag}.npz"

        if npz.exists():
            with np.load(
                npz, allow_pickle=False
            ) as z:
                assert np.array_equal(
                    z["boxes"], fused
                )
                assert np.array_equal(
                    z["origin"], origin
                )
                assert np.array_equal(
                    z["tile"], tile
                )
        else:
            tmp = Path(str(npz) + ".tmp")
            with open(tmp, "wb") as f:
                np.savez_compressed(
                    f,
                    boxes=fused,
                    origin=origin,
                    tile=tile
                )
            os.replace(tmp, npz)

        jp = OUT / f"result_{tag}.json"

        if jp.exists():
            assert json.loads(jp.read_text()) == record
        else:
            synth.atomic_json(jp, record)

        groups[kind].append(record)

        print(
            f"[FUSED] {kind:9s} id={gid:4d} "
            f"GT={gt:4d} "
            f"F={len(full):4d} "
            f"Z={zoom_total:4d} "
            f"R={len(fused):4d} "
            f"AE={ae_full}->{ae_fused} "
            f"cov={full_cov}->{fused_cov} "
            f"tiles={switched} "
            f"seam_touch={seam_touches}",
            flush=True
        )

    print("\n[GROUP SUMMARY]")

    for kind in ("synthetic", "over", "stable"):
        items = groups[kind]

        full_mae = np.mean([
            x["full_ae"] for x in items
        ])
        fused_mae = np.mean([
            x["fused_ae"] for x in items
        ])

        print(
            f"{kind:9s} n={len(items)} "
            f"FullMAE={full_mae:.3f} "
            f"FusedMAE={fused_mae:.3f}"
        )

    mixed = sum(
        0 < len(x["switched_tiles"]) <
        (9 if x["kind"] == "synthetic" else 4)
        for items in groups.values()
        for x in items
    )

    print("\nMixed-selection images:", mixed)
    print("P15-12D4 COMPLETE")
    print("CACHE ONLY / NO GPU / NO TRAIN")
    print("NO RESERVED / NO VAL / NO TEST")


if __name__ == "__main__":
    main()
