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

smoke = work / "native_transfer_smoke"

smoke.mkdir(exist_ok=True)

source = Path(
    "/mlcv1/WorkingSpace/Personal/core_baotg/"
    "thuy/ZOC/external/CycleGRPO"
)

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

print("\n=== PREPARE FIXED NATIVE SMOKE ===")

routing_raw = (
    work / "ser8_baseline_tasks.jsonl"
).read_bytes()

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

roster_raw = (
    e2a / "pilot_inputs.jsonl"
).read_bytes()

assert sha(roster_raw) == load(
    e2a / "inference_report.json"
)["input_sha256"]

roster = {
    r["query_id"]: r
    for r in map(json.loads, roster_raw.splitlines())
}

items = []
seen = set()

# Deterministic selection without labels.
for t in sorted(
    tasks,
    key=lambda t: sha(
        (
            "NATIVE_SMOKE_V1|"
            + t["neutral_query_id"]
            + "|"
            + t["task_id"]
        ).encode()
    )
):

    qid = t["neutral_query_id"]

    if qid in seen:
        continue

    assert t["role"] == "baseline"
    assert t["route_selected"] is True

    r = roster[qid]

    assert t["query_text"] == r["query_text"]
    assert t["image_path"] == r["image_path"]

    candidate = next(
        c for c in r["candidates"]
        if c["candidate_id"] == t["task_id"]
    )

    assert candidate["box_xyxy"] == t["box_xyxy"]

    image = (images / r["image_path"]).resolve()

    assert image.is_relative_to(images)
    assert sha(image.read_bytes()) == r["image_sha256"]

    with Image.open(image) as im:
        width, height = im.size

    box = [float(x) for x in t["box_xyxy"]]

    x0, y0, x1, y1 = box

    if not (
        0 <= x0 < x1 <= width
        and 0 <= y0 < y1 <= height
    ):
        continue

    items.append({
        "task_id": f"native_smoke_{len(items)+1:02d}",
        "candidate_id": t["task_id"],
        "query_id": t["query_id"],
        "neutral_query_id": qid,
        "query": t["query_text"],
        "image_path": str(image),
        "image_sha256": r["image_sha256"],
        "box_xyxy": box,
        "geometry_valid": True
    })

    seen.add(qid)

    if len(items) == 2:
        break

assert len(items) == 2

manifest = {
    "schema": "fqie_native_transfer_smoke_v1",
    "uses_gt": False,
    "seed": 0,
    "max_new_tokens": 8,
    "runtime_lock_sha256": sha(lock_path.read_bytes()),
    "items": items
}

save_locked(
    smoke / "identity_manifest.json",
    manifest
)

for x in items:

    print(
        x["task_id"],
        x["query"],
        x["box_xyxy"]
    )

print("SMOKE TASKS:", len(items))
print("GT LOADED: FALSE")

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

stage = sys.argv[1]

if stage == "encode":

    import hydra

    print("\n=== SAMTOK ENCODING ===")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, total = torch.cuda.mem_get_info()
    free_gib = free / 1024**3
    print(f'LOWVRAM EXPERIMENT: {free_gib:.2f} GiB free; gate=12 GiB')
    if free_gib < 12:
        raise RuntimeError('Insufficient VRAM for LOWVRAM experiment')

    original.encode()

    for x in items:

        p = (
            smoke / "identity_encodings"
            / (x["task_id"] + ".json")
        )

        obj = load(p)

        assert obj["task_id"] == x["task_id"]

        assert parser.parse_native_mask_tokens(
            obj["mask_tokens"]
        )["status"] == "mask_tokens_valid"

        print(
            x["task_id"],
            obj["mask_tokens"]
        )

    print("NATIVE SAMTOK ENCODE PASS")

elif stage == "unary":

    print("\n=== CYCLEGRPO UNARY ===")

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    free, total = torch.cuda.mem_get_info()
    free_gib = free / 1024**3
    print(f'LOWVRAM EXPERIMENT: {free_gib:.2f} GiB free; gate=12 GiB')
    if free_gib < 12:
        raise RuntimeError('Insufficient VRAM for LOWVRAM experiment')

    original.unary()

    for x in items:

        p = (
            smoke / "identity_unary"
            / (x["task_id"] + ".json")
        )

        result = load(p)

        for kind in ("semantic", "whole"):

            answer = result["answers"][kind]

            verdict = original.strict_parse(
                answer["raw_response"],
                answer["output_tokens"]
            )

            assert verdict == answer["decision"]

            print(
                x["task_id"],
                x["query"],
                kind,
                repr(answer["raw_response"]),
                "->",
                verdict
            )

    decisions = (
        smoke / "identity_unary_decisions.jsonl"
    )

    if not decisions.exists():

        original.freeze_unary()

    freeze = load(
        smoke / "identity_unary_freeze.json"
    )

    assert sha(decisions.read_bytes()) == (
        freeze["decisions_sha256"]
    )

    assert freeze["counts"]["total"] == 2

    print("NATIVE CYCLEGRPO UNARY PASS")

    report = {
        "status": "NATIVE_TRANSFER_SMOKE_COMPLETE",
        "tasks": 2,
        "planned_semantic_calls": 2,
        "planned_whole_calls": 2,
        "original_native_adapters": True,
        "original_v14b_prompts": True,
        "gt_used": False,
        "historical_runtime_gate_executed": False,
        "historical_source_parity": False,
        "historical_smoke_parity": False,
        "historical_detector_parity": False,
        "decisions_sha256": sha(
            decisions.read_bytes()
        )
    }

    save_locked(
        smoke / "smoke_report.json",
        report
    )

    print(json.dumps(report, indent=2))

    print("E3 NATIVE TRANSFER SMOKE PASS")

else:

    raise ValueError(stage)
