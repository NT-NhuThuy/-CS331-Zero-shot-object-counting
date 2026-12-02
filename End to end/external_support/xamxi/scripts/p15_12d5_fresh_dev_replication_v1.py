#!/usr/bin/env python3
"""P15-12D5: fresh DEV replication using frozen D1/D4 logic."""

import argparse
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import p15_10b_synthetic_stress_pilot_v1 as synth
import p15_12d1_hybrid_evidence_pilot_v1 as d1
import p15_12d4_fused_box_audit_v1 as d4

BASE = ROOT / "outputs/joint_semantic_counting_v1"
MANIFEST = BASE / "p15_12d0_hybrid_protocol_v1/manifest.json"
OLD_CONTRACT = BASE / "p15_12d1_hybrid_evidence_pilot_v1/contract.json"

NEW_CACHE = BASE / "p15_12d5_fresh_dev_replication_v1/inference"
NEW_FUSED = BASE / "p15_12d5_fresh_dev_replication_v1/fused"


def select_fresh():
    assert MANIFEST.is_file() and OLD_CONTRACT.is_file()

    m = json.loads(MANIFEST.read_text())
    old = json.loads(OLD_CONTRACT.read_text())

    assert m["version"] == "P15-12D0-LOCKED-V1"
    assert synth.sha(MANIFEST) == d1.D0_SHA
    assert old["version"] == "P15-12D1-FROZEN-V1"
    assert old["d0_sha256"] == synth.sha(MANIFEST)

    assert (
        len(m["dev"]),
        len(m["reserved"]),
        len(old["cases"])
    ) == (30, 15, 8)

    dev_categories = {x["query"] for x in m["dev"]}
    prior_categories = {x["query"] for x in old["cases"]}
    reserved_categories = {x["query"] for x in m["reserved"]}
    heldout_categories = set(m["old_heldout_categories"])

    assert len(dev_categories) == 30
    assert len(prior_categories) == 8
    assert prior_categories <= dev_categories
    assert not (dev_categories & reserved_categories)
    assert not (dev_categories & heldout_categories)

    ann = json.loads(synth.ANNOT.read_text())

    def valid(filename, gt):
        a = ann.get(filename)
        return (
            a is not None
            and (synth.IMAGES / filename).is_file()
            and len(a.get("points", [])) == gt
            and len(a.get("box_examples_coordinates", [])) >= 3
        )

    unused = [
        x for x in m["dev"]
        if x["query"] not in prior_categories
    ]
    assert len(unused) == 22

    # Deterministic selection from TRAIN metadata only.
    # No selection based on new model outcomes.
    synthetic = sorted(
        unused,
        key=lambda x: (-int(x["gt"]), int(x["id"]))
    )[:4]

    assert len(synthetic) == 4
    assert all(
        valid(x["file"], int(x["gt"]))
        for x in synthetic
    )

    cases = [
        dict(x, kind="synthetic", k=3, native=None)
        for x in synthetic
    ]

    used = prior_categories | {
        x["query"] for x in synthetic
    }

    # Four new natural controls from remaining DEV categories.
    g = pd.read_csv(synth.GRAPH)
    g["query"] = (
        g["query"].astype(str).str.lower().str.strip()
    )
    g["gap"] = g["gt_count"] - g["baseline_count"]

    g = g[
        g["query"].isin(dev_categories - used)
        & ~g["graph_id"].isin(d1.OLD_IDS)
        & g["baseline_count"].between(100, 899)
    ].copy()

    g = g[g.apply(
        lambda r: valid(
            str(r["file_name"]),
            int(r["gt_count"])
        ),
        axis=1
    )]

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
            category = str(r["query"])

            if category in used:
                continue

            cases.append({
                "id": int(r["graph_id"]),
                "query": category,
                "file": str(r["file_name"]),
                "gt": int(r["gt_count"]),
                "native": int(r["baseline_count"]),
                "kind": label,
                "k": 2
            })

            used.add(category)
            picked += 1

            if picked == 2:
                break

        assert picked == 2, (
            f"STOP: insufficient unused DEV "
            f"categories for {label}"
        )

    assert len(cases) == 8
    assert len({x["query"] for x in cases}) == 8
    assert not (
        {x["query"] for x in cases} & prior_categories
    )
    assert (
        {x["query"] for x in cases} <= dev_categories
    )

    return cases, ann


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preflight", action="store_true"
    )
    args = parser.parse_args()

    cases, ann = select_fresh()

    print("=" * 72)
    print("P15-12D5 — FRESH DEV RECONCILIATION REPLICATION")
    print("4 SYNTHETIC / 2 NATURAL OVER / 2 NATURAL STABLE")
    print("D3/D4 RULE FROZEN / NO RESERVED / NO VAL / NO TEST")
    print("=" * 72)

    for c in cases:
        print(
            f"[SOURCE] {c['kind']:9s} "
            f"id={c['id']:4d} "
            f"{c['query']:20s} "
            f"source_GT={c['gt']:3d} "
            f"grid={c['k']}x{c['k']}"
        )

    print(
        "Expected full+crop inference calls:",
        sum(1 + c["k"]**2 for c in cases)
    )

    # Reuse original tested implementation.
    # Only source selection and output paths change.
    d1.select_cases = lambda: (cases, ann)
    d1.OUT = NEW_CACHE

    d4.D1 = NEW_CACHE
    d4.OUT = NEW_FUSED

    if args.preflight:
        sys.argv = [sys.argv[0], "--preflight"]
        d1.main()
        print(
            "P15-12D5 PREFLIGHT PASS / "
            "NO GPU / NO FILE WRITES"
        )
        return

    # Run frozen inference on new DEV cases.
    sys.argv = [sys.argv[0]]
    d1.main()

    assert (NEW_CACHE / "contract.json").is_file()

    # Materialize frozen D3/D4 selection.
    d4.main()

    results = [
        json.loads((
            NEW_FUSED /
            f"result_{c['kind']}_{c['id']:05d}.json"
        ).read_text())
        for c in cases
    ]

    print("\n[P15-12D5 SUMMARY]")

    for kind in ("synthetic", "over", "stable"):
        items = [
            x for x in results
            if x["kind"] == kind
        ]
        assert len(items) in (2, 4)

        full_mae = sum(
            x["full_ae"] for x in items
        ) / len(items)

        fused_mae = sum(
            x["fused_ae"] for x in items
        ) / len(items)

        helps = sum(
            x["fused_ae"] < x["full_ae"]
            for x in items
        )
        harms = sum(
            x["fused_ae"] > x["full_ae"]
            for x in items
        )

        print(
            f"{kind:9s}: n={len(items)} "
            f"FullMAE={full_mae:.3f} "
            f"FusedMAE={fused_mae:.3f} "
            f"HELP={helps} HARM={harms}"
        )

    mixed = sum(
        0 < len(x["switched_tiles"]) <
        (9 if x["kind"] == "synthetic" else 4)
        for x in results
    )

    print("Mixed-selection images:", mixed)
    print(
        "P15-12D5 COMPLETE / "
        "DEV ONLY / NO RULE RETUNING"
    )


if __name__ == "__main__":
    main()
