import os
import sys
import json
import hashlib
import importlib
from pathlib import Path

from PIL import Image

work = Path(os.environ["WORK"])
root = Path(os.environ["ROOT"])
probe = work / "native_probe"

smoke = work / "native_integration_pilot_8q"

smoke.mkdir(exist_ok=True)

source = Path(
    "/mlcv1/WorkingSpace/Personal/core_baotg/"
    "thuy/ZOC/external/CycleGRPO"
)

source = Path(os.environ["CYCLE"]).resolve()
images = Path(os.environ["FSC_IMAGES"]).resolve()

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def load(path):
    return json.loads(path.read_text())

def save_locked(path, obj):

    raw = json.dumps(obj, indent=2) + "\n"

    if path.exists():
        assert path.read_text() == raw
    else:
        path.write_text(raw)

print("=== VERIFY ORIGINAL SOURCE ===")

lock_path = probe / "runtime_lock.json"

assert sha(lock_path.read_bytes()) == (
    "58bf9637ec4ae733d52c42bf7fe6c36567"
    "ea0b1651e82379c47acec02e5ceab7"
)

lock = load(lock_path)

for name, expected in lock[
    "adapter_files_sha256"
].items():

    assert sha(
        (probe / name).read_bytes()
    ) == expected

    print("HASH PASS:", name)

original_path = work / "identity_unary_original.py"

assert sha(original_path.read_bytes()) == (
    "6f82ec9792e45e4286d9d7df9928bfad3"
    "1ff30768fc100830f6a14df4f8e3972"
)

print("ORIGINAL V14B UNARY HASH PASS")

# Use the verified checkpoint preflight already performed.
previous = load(
    work / "recovered_runtime_report.json"
)

assert previous["verified_files"] == 21

model = Path(lock["model_dir"])

for name in lock["model_files_sha256"]:
    assert (model / name).is_file(), name

assert Path(lock["vq_sam2_path"]).is_file()
assert Path(lock["sam2_path"]).is_file()

assert (
    source / "projects/transformers/vq_sam2"
).is_dir()



from collections import defaultdict

stage = sys.argv[1]
assert stage in {"prepare", "encode", "unary"}

print("\n=== PREPARE NATIVE INTEGRATION PILOT ===")

routing_raw = (work / "ser8_baseline_tasks.jsonl").read_bytes()

assert sha(routing_raw) == (
    "f9ed049abe1d5acd94b7b1b43c17113ae"
    "8790d3da66d7c01d71eafd537e7222f"
)

tasks = [
    json.loads(s)
    for s in routing_raw.splitlines()
    if s.strip()
]

assert len(tasks) == 10161

e2a = root / "outputs/E2A_LOC_V7_FSC1301"
roster_raw = (e2a / "pilot_inputs.jsonl").read_bytes()

assert sha(roster_raw) == load(
    e2a / "inference_report.json"
)["input_sha256"]

roster = {
    r["query_id"]: r
    for r in map(json.loads, roster_raw.splitlines())
}

assert len(roster) == 1301

groups = defaultdict(list)

for t in tasks:
    assert t["role"] == "baseline"
    assert t["route_selected"] is True
    groups[t["neutral_query_id"]].append(t)

assert all(len(g) <= 8 for g in groups.values())

# Deterministic GT-free selection.
ordered = sorted(
    groups,
    key=lambda q: sha(("E3C_NATIVE_PILOT_V1|" + q).encode())
)

selected = []
seen_text = set()

for qid in ordered:
    text = roster[qid]["query_text"].casefold()

    if text in seen_text:
        continue

    selected.append(qid)
    seen_text.add(text)

    if len(selected) == 8:
        break

assert len(selected) == 8

items = []
seen_ids = set()

for qid in selected:
    r = roster[qid]

    image = (images / r["image_path"]).resolve()

    assert image.is_relative_to(images)
    assert sha(image.read_bytes()) == r["image_sha256"]

    with Image.open(image) as im:
        width, height = im.size

    candidates = {
        c["candidate_id"]: c
        for c in r["candidates"]
    }

    assert len(candidates) == len(r["candidates"])

    for t in sorted(groups[qid], key=lambda x: x["task_id"]):
        cid = t["task_id"]

        assert (qid, cid) not in seen_ids
        seen_ids.add((qid, cid))

        assert t["query_text"] == r["query_text"]
        assert t["image_path"] == r["image_path"]
        assert candidates[cid]["box_xyxy"] == t["box_xyxy"]

        box = [float(v) for v in t["box_xyxy"]]
        x0, y0, x1, y1 = box

        valid = (
            0 <= x0 < x1 <= width
            and 0 <= y0 < y1 <= height
        )

        items.append({
            "task_id": f"pilot_{len(items)+1:04d}",
            "candidate_id": cid,
            "query_id": t["query_id"],
            "neutral_query_id": qid,
            "query": r["query_text"],
            "image_path": str(image),
            "image_sha256": r["image_sha256"],
            "box_xyxy": box,
            "geometry_valid": valid
        })

assert 8 <= len(items) <= 64
assert any(x["geometry_valid"] for x in items)

manifest = {
    "schema": "fqie_native_integration_pilot_v1",
    "uses_gt": False,
    "seed": 0,
    "max_new_tokens": 8,
    "runtime_lock_sha256": sha(lock_path.read_bytes()),
    "routing_sha256": sha(routing_raw),
    "items": items
}

save_locked(
    smoke / "identity_manifest.json",
    manifest
)

save_locked(
    smoke / "pilot_queries.json",
    {
        "selection": "DETERMINISTIC_GT_FREE",
        "query_ids": selected,
        "query_count": len(selected),
        "candidate_count": len(items),
        "valid_candidates": sum(
            x["geometry_valid"] for x in items
        ),
        "source": str(source),
        "uses_gt": False
    }
)

for qid in selected:
    print(
        qid,
        roster[qid]["query_text"],
        "tasks:", len(groups[qid])
    )

print("PILOT QUERIES:", len(selected))
print("PILOT CANDIDATES:", len(items))
print("GT LOADED: FALSE")

if stage == "prepare":
    print("E3C PREPARE PASS")
    sys.exit(0)

print("\n=== LOAD VERIFIED IMPLEMENTATION ===")

# Bind the recovered adapter modules explicitly.
sys.path[:0] = [str(probe), str(work)]

native = importlib.import_module("run_native_smoke")
bridge = importlib.import_module("native_bridge")
parser = importlib.import_module("capability_parser")

assert Path(native.__file__).resolve() == (
    probe / "run_native_smoke.py"
).resolve()

assert Path(bridge.__file__).resolve() == (
    probe / "native_bridge.py"
).resolve()

assert Path(parser.__file__).resolve() == (
    probe / "capability_parser.py"
).resolve()

# Original loader expects its source at the old
# workspace-relative location. Bind the actual path.
native.SOURCE = source

common = importlib.import_module("common")

assert Path(common.__file__).resolve() == (
    work / "common.py"
).resolve()

saved_path = list(sys.path)

original = importlib.import_module(
    "identity_unary_original"
)

sys.path[:] = saved_path

assert Path(original.__file__).resolve() == (
    original_path.resolve()
)

assert original.SEED == 0
assert original.MAX_NEW_TOKENS == 8

# New transfer workspace, not historical V14B output.
original.HERE = smoke
original.CAP = probe

# Do not invoke the historical Git-based runtime gate.
# Use the separately verified asset lock for this smoke.
original.runtime = lambda: lock

print("ORIGINAL LOADERS AND VERIFIER BOUND")
print("HISTORICAL GIT GATE: NOT EXECUTED")



import torch

free, total = torch.cuda.mem_get_info()
free_gib = free / 1024**3

print(f"LOWVRAM GATE: {free_gib:.2f} GiB")

if free_gib < 12:
    raise RuntimeError("Free VRAM below 12 GiB")

# Verify actual implementation import path.
if stage == "encode":
    import inspect
    from projects.transformers.vq_sam2 import VQ_SAM2

    actual = Path(inspect.getfile(VQ_SAM2)).resolve()

    assert actual.is_relative_to(source), actual
    print("SAMTOK SOURCE:", actual)

    original.encode()

    for x in items:
        if x["geometry_valid"]:
            ep = smoke / "identity_encodings" / (
                x["task_id"] + ".json"
            )
            assert ep.is_file()

    print("E3C ENCODE PASS")

elif stage == "unary":
    original.unary()

    decisions = smoke / "identity_unary_decisions.jsonl"
    frozen = smoke / "identity_unary_freeze.json"

    if not decisions.exists() and not frozen.exists():
        original.freeze_unary()

    assert decisions.is_file()
    assert frozen.is_file()

    freeze = load(frozen)

    assert freeze["uses_gt"] is False
    assert freeze["decisions_sha256"] == sha(decisions.read_bytes())

    assert freeze["manifest_sha256"] == sha(
        (smoke / "identity_manifest.json").read_bytes()
    )

    rows = [
        json.loads(s)
        for s in decisions.read_text().splitlines()
        if s.strip()
    ]

    expected = {
        (x["query_id"], x["candidate_id"])
        for x in items
    }

    actual = {
        (x["query_id"], x["candidate_id"])
        for x in rows
    }

    assert len(rows) == len(items)
    assert expected == actual

    lookup = {
        (x["query_id"], x["candidate_id"]): x
        for x in items
    }

    joined = []

    for r in rows:
        assert r["semantic"] in {"YES", "NO", "UNKNOWN"}
        assert r["whole"] in {"YES", "NO", "UNKNOWN"}

        x = lookup[(r["query_id"], r["candidate_id"])]

        joined.append({
            **r,
            "neutral_query_id": x["neutral_query_id"],
            "box_xyxy": x["box_xyxy"],
            "image_sha256": x["image_sha256"],
            "evidence_source": "CYCLEGRPO_NATIVE_V14B"
        })

    save_locked(
        smoke / "native_evidence_joined.json",
        joined
    )

    report = {
        "status": "E3C_NATIVE_UNARY_PILOT_COMPLETE",
        "queries": len(selected),
        "candidates": len(rows),
        "semantic": {
            k: sum(r["semantic"] == k for r in rows)
            for k in ("YES", "NO", "UNKNOWN")
        },
        "whole": {
            k: sum(r["whole"] == k for r in rows)
            for k in ("YES", "NO", "UNKNOWN")
        },
        "eligible": sum(r["eligible"] for r in rows),
        "pairwise_identity_executed": False,
        "historical_runtime_parity": False,
        "gt_used": False,
        "decisions_sha256": sha(decisions.read_bytes())
    }

    save_locked(
        smoke / "pilot_report.json",
        report
    )

    print(json.dumps(report, indent=2))
    print("E3C NATIVE INTEGRATION PILOT PASS")
