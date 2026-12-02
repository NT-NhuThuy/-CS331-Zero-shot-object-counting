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

from pathlib import Path

import tempfile

e7 = Path(os.environ["E7"])

folder = e7 / "integrated_pilot_v1"

requests = []

# Reuse the two completed diagnostic queries.
for p in sorted(
    folder.glob("FSCQ_*.json")
):

    record = load(p)

    assert record["gt_used"] is False

    for entry in record["t11_run"]["execution_log"]:

        if "native_result" not in entry:
            continue

        old = entry["native_result"]

        job = Path(old["artifact_dir"])

        rp = job / "request.json"

        assert sha(rp.read_bytes()) == (
            old["request_sha256"]
        )

        req = load(rp)

        assert req["uses_gt"] is False

        requests.append((req, old, job))

assert len(requests) == 7

out = Path(tempfile.mkdtemp(
    prefix="resident_benchmark_",
    dir=e7
))

print("OUTPUT:", out)

free, total = torch.cuda.mem_get_info()

print("FREE VRAM:", free / 1024**3)

assert free / 1024**3 >= 12

print("=== LOAD SAMTOK ONCE ===")

started = time.monotonic()

torch.manual_seed(original.SEED)

vq_model = native.load_vq(lock)

torch.cuda.synchronize()

vq_load_seconds = time.monotonic() - started

print("SAMTOK LOAD SECONDS:", vq_load_seconds)

print("=== LOAD CYCLEGRPO ONCE ===")

started = time.monotonic()

torch.manual_seed(original.SEED)

qwen_model, processor = native.load_qwen(lock)

torch.cuda.synchronize()

qwen_load_seconds = time.monotonic() - started

print("CYCLEGRPO LOAD SECONDS:", qwen_load_seconds)

mask_cache = {}

image_cache = {}

results = []

for req, old, old_job in requests:

    started = time.monotonic()

    torch.manual_seed(original.SEED)

    image = Path(req["image_path"]).resolve()

    assert image.is_relative_to(images)

    assert sha(image.read_bytes()) == (
        req["image_sha256"]
    )

    records = []

    cache_hits = 0

    encode_started = time.monotonic()

    for region in req["regions"]:

        key = (
            req["image_sha256"],
            tuple(region["box_xyxy"]),
            sha(lock_path.read_bytes())
        )

        if key in mask_cache:

            tokens = mask_cache[key]

            cache_hits += 1

        else:

            with torch.inference_mode():

                encoded = bridge.encode_rectangle_region_native(
                    str(image),
                    region["box_xyxy"],
                    vq_model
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

    previous = load(
        old_job / "encodings.json"
    )

    mask_match = (
        records == previous["encodings"]
    )

    image_key = req["image_sha256"]

    if image_key not in image_cache:

        image_cache[image_key] = (
            parser.clean_jpeg_data_url(str(image))
        )

    kind = {
        "REGION_SEMANTIC": "semantic",
        "REGION_WHOLE": "whole",
        "PAIR_IDENTITY": "same"
    }[req["op"]]

    other = (
        records[1]["mask_tokens"]
        if kind == "same"
        else None
    )

    messages = original.message(
        records[0]["mask_tokens"],
        req["query"],
        image_cache[image_key],
        kind,
        other
    )

    generation_started = time.monotonic()

    torch.manual_seed(original.SEED)

    with torch.inference_mode():

        result = bridge.generate_native_message(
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
        result["raw_response"],
        result["output_tokens"]
    )

    row = {
        "query": req["query"],
        "op": req["op"],
        "mask_cache_hits": cache_hits,
        "mask_tokens_exact_match": mask_match,
        "old_verdict": old["verdict"],
        "new_verdict": verdict,
        "verdict_match": verdict == old["verdict"],
        "raw_response_match": (
            result["raw_response"] == old["raw_response"]
        ),
        "old_backend_seconds":
            old["total_backend_wall_seconds"],
        "encode_seconds": encode_seconds,
        "generation_seconds": generation_seconds,
        "new_backend_seconds":
            time.monotonic() - started,
        "gt_used": False
    }

    results.append(row)

    save_locked(
        out / f"action_{len(results):02d}.json",
        row
    )

    print(json.dumps(row, indent=2), flush=True)

old_total = sum(
    x["old_backend_seconds"] for x in results
)

warm_total = sum(
    x["new_backend_seconds"] for x in results
)

load_total = (
    vq_load_seconds + qwen_load_seconds
)

cold_total = warm_total + load_total

report = {
    "status": "RESIDENT_RUNTIME_BENCHMARK_COMPLETE",
    "actions": len(results),
    "verdict_matches": sum(
        x["verdict_match"] for x in results
    ),
    "mask_token_matches": sum(
        x["mask_tokens_exact_match"] for x in results
    ),
    "raw_response_matches": sum(
        x["raw_response_match"] for x in results
    ),
    "mask_cache_hits": sum(
        x["mask_cache_hits"] for x in results
    ),
    "old_backend_seconds": old_total,
    "resident_model_load_seconds": load_total,
    "resident_warm_action_seconds": warm_total,
    "resident_load_plus_action_seconds": cold_total,
    "warm_speedup": old_total / warm_total,
    "load_plus_action_speedup": old_total / cold_total,
    "combined_peak_allocated_vram_gib":
        torch.cuda.max_memory_allocated() / 1024**3,
    "historical_runtime_parity": False,
    "full_pipeline_speedup_validated": False,
    "gt_used": False
}

save_locked(
    out / "resident_runtime_report.json",
    report
)

print(json.dumps(report, indent=2))

print("ARTIFACTS:", out)

assert report["verdict_matches"] == 7

assert report["mask_token_matches"] == 7

print("RESIDENT NATIVE PARITY TEST PASS")
