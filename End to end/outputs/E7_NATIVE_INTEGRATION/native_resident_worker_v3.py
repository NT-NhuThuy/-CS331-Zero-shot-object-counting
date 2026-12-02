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

smoke = Path(os.environ["E7"]) / "native_worker_runtime"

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



import time
import torch

import inspect

from projects.transformers.vq_sam2 import VQ_SAM2

assert Path(
    inspect.getfile(VQ_SAM2)
).resolve().is_relative_to(source)

free, total = torch.cuda.mem_get_info()

print("FREE VRAM:", free / 1024**3)

# Conservative gate for the shared GPU diagnostic.
assert free / 1024**3 >= 18

started = time.monotonic()

torch.manual_seed(original.SEED)

vq_model = native.load_vq(lock)

torch.cuda.synchronize()

torch.manual_seed(original.SEED)

qwen_model, processor = native.load_qwen(lock)

torch.cuda.synchronize()

print(
    "RESIDENT MODEL LOAD SECONDS:",
    time.monotonic() - started
)

mask_cache = {}
image_cache = {}

current_image = None


def process_request(request_path):

    global current_image

    started = time.monotonic()

    request_path = Path(request_path).resolve()

    job = request_path.parent

    req = load(request_path)

    request_sha = sha(request_path.read_bytes())

    assert req["schema"] == "unicount_native_action_v1"
    assert req["uses_gt"] is False

    op = req["op"]

    assert op in {
        "REGION_SEMANTIC",
        "REGION_WHOLE",
        "PAIR_IDENTITY"
    }

    image = Path(req["image_path"]).resolve()

    assert image.is_relative_to(images)

    image_sha = sha(image.read_bytes())

    assert image_sha == req["image_sha256"]

    if current_image != image_sha:

        mask_cache.clear()
        image_cache.clear()

        current_image = image_sha

    with Image.open(image) as im:
        width, height = im.size

    regions = req["regions"]

    assert len(regions) == (
        2 if op == "PAIR_IDENTITY" else 1
    )

    assert len({
        r["candidate_id"] for r in regions
    }) == len(regions)

    torch.manual_seed(original.SEED)

    torch.cuda.reset_peak_memory_stats()

    records = []
    hits = 0

    encode_started = time.monotonic()

    for region in regions:

        x0, y0, x1, y1 = region["box_xyxy"]

        assert 0 <= x0 < x1 <= width
        assert 0 <= y0 < y1 <= height

        key = (
            image_sha,
            tuple(region["box_xyxy"]),
            sha(lock_path.read_bytes())
        )

        if key in mask_cache:

            tokens = mask_cache[key]
            hits += 1

        else:

            with torch.inference_mode():

                encoded = (
                    bridge.encode_rectangle_region_native(
                        str(image),
                        region["box_xyxy"],
                        vq_model
                    )
                )

            tokens = encoded["mask_tokens"]

            parsed = parser.parse_native_mask_tokens(
                tokens
            )

            assert parsed["status"] == (
                "mask_tokens_valid"
            )

            mask_cache[key] = tokens

        records.append({
            "candidate_id": region["candidate_id"],
            "mask_tokens": tokens
        })

    torch.cuda.synchronize()

    encode_seconds = (
        time.monotonic() - encode_started
    )

    encode_peak = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    save_locked(
        job / "encodings.json",
        {
            "request_sha256": request_sha,
            "encodings": records,
            "wall_seconds": encode_seconds,
            "peak_vram_gib": encode_peak
        }
    )

    if image_sha not in image_cache:

        image_cache[image_sha] = (
            parser.clean_jpeg_data_url(str(image))
        )

    kind = {
        "REGION_SEMANTIC": "semantic",
        "REGION_WHOLE": "whole",
        "PAIR_IDENTITY": "same"
    }[op]

    other = (
        records[1]["mask_tokens"]
        if kind == "same"
        else None
    )

    messages = original.message(
        records[0]["mask_tokens"],
        req["query"],
        image_cache[image_sha],
        kind,
        other
    )

    torch.manual_seed(original.SEED)

    torch.cuda.reset_peak_memory_stats()

    generation_started = time.monotonic()

    with torch.inference_mode():

        generated = bridge.generate_native_message(
            qwen_model,
            processor,
            messages,
            original.MAX_NEW_TOKENS
        )

    torch.cuda.synchronize()

    generation_seconds = (
        time.monotonic() - generation_started
    )

    verdict = original.strict_parse(
        generated["raw_response"],
        generated["output_tokens"]
    )

    assert verdict in {"YES", "NO", "UNKNOWN"}

    result = {
        "status": "NATIVE_ACTION_COMPLETE",
        "origin": "REAL_CYCLEGRPO_NATIVE_V14B",
        "runtime": "PERSISTENT_V2",
        "request_sha256": request_sha,
        "runtime_lock_sha256":
            sha(lock_path.read_bytes()),
        "op": op,
        "verdict": verdict,
        "raw_response":
            generated["raw_response"],
        "output_tokens":
            generated["output_tokens"],
        "generation_attempts": 1,
        "sam_tokenizer_regions": len(records),
        "mask_cache_hits": hits,
        "encode_wall_seconds": encode_seconds,
        "generation_wall_seconds":
            generation_seconds,
        "encode_peak_vram_gib": encode_peak,
        "generation_peak_vram_gib":
            torch.cuda.max_memory_allocated() / 1024**3,
        "memory_scope": "COMBINED_RESIDENT_MODELS",
        "worker_wall_seconds":
            time.monotonic() - started,
        "historical_runtime_parity": False,
        "uses_gt": False
    }

    save_locked(job / "result.json", result)

    print(json.dumps(result), flush=True)


print("E7_RESIDENT_READY", flush=True)

# Serve multiple requests without reloading models.
for line in sys.stdin:

    request = json.loads(line)

    if request.get("command") == "shutdown":
        break

    process_request(request["request_path"])

    print("E7_RESIDENT_DONE", flush=True)

print("E7_RESIDENT_WORKER_STOPPED", flush=True)
