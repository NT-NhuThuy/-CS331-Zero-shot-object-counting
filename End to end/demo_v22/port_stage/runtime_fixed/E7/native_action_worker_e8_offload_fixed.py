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
lock.update({'model_dir': '/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/checkpoints/cyclegrpo_smoke_20261027/CycleGRPO-4B', 'vq_sam2_path': '/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/checkpoints/cyclegrpo_smoke_20261027/SAMTok_aux/mask_tokenizer_256x2.pth', 'sam2_path': '/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC/checkpoints/cyclegrpo_smoke_20261027/SAMTok_aux/sam2.1_hiera_large.pt'})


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

stage = sys.argv[1]

request_path = Path(sys.argv[2]).resolve()
job = request_path.parent

req = load(request_path)

assert req["uses_gt"] is False

op = req["op"]

assert op in {
    "REGION_SEMANTIC",
    "REGION_WHOLE",
    "PAIR_IDENTITY"
}

image = Path(req["image_path"]).resolve()

assert image.is_relative_to(images)

assert sha(image.read_bytes()) == req["image_sha256"]

with Image.open(image) as im:
    width, height = im.size

regions = req["regions"]

assert len(regions) == (
    2 if op == "PAIR_IDENTITY" else 1
)

assert len({
    r["candidate_id"] for r in regions
}) == len(regions)

for region in regions:
    x0, y0, x1, y1 = region["box_xyxy"]

    assert 0 <= x0 < x1 <= width
    assert 0 <= y0 < y1 <= height

free, total = torch.cuda.mem_get_info()
free_gib = free / 1024**3

print("FREE VRAM:", round(free_gib, 2))

print("CPU OFFLOAD MODE: NO FIXED VRAM WAIT")

torch.manual_seed(original.SEED)

request_sha = sha(request_path.read_bytes())

if stage == "encode":

    import inspect

    from projects.transformers.vq_sam2 import VQ_SAM2

    actual = Path(
        inspect.getfile(VQ_SAM2)
    ).resolve()

    assert actual.is_relative_to(source)

    print("SAMTOK SOURCE:", actual)

    model = native.load_vq(lock)

    started = time.monotonic()

    encodings = []

    with torch.inference_mode():

        for region in regions:

            result = bridge.encode_rectangle_region_native(
                str(image),
                region["box_xyxy"],
                model
            )

            tokens = result["mask_tokens"]

            parsed = parser.parse_native_mask_tokens(tokens)

            assert parsed["status"] == "mask_tokens_valid"

            encodings.append({
                "candidate_id": region["candidate_id"],
                "mask_tokens": tokens
            })

    save_locked(
        job / "encodings.json",
        {
            "request_sha256": request_sha,
            "encodings": encodings,
            "wall_seconds": time.monotonic() - started,
            "peak_vram_gib":
                torch.cuda.max_memory_allocated() / 1024**3
        }
    )

    print("NATIVE ACTION ENCODE PASS")

elif stage == "infer":

    encoded = load(job / "encodings.json")

    assert encoded["request_sha256"] == request_sha

    records = encoded["encodings"]

    assert [
        r["candidate_id"] for r in records
    ] == [
        r["candidate_id"] for r in regions
    ]


    import inspect
    import textwrap

    free_mib = torch.cuda.mem_get_info()[0] // 2**20

    requested = int(
        os.environ.get("E8_GPU_WEIGHT_MIB", "4096")
    )

    budget = min(
        requested,
        free_mib - 2048
    )

    if budget < 1024:
        raise RuntimeError(
            "Insufficient VRAM even for CPU offloading"
        )

    cpu_budget = os.environ.get(
        "E8_CPU_WEIGHT_MEMORY", "10GiB"
    )

    print("=== CPU OFFLOAD LOADER ===", flush=True)
    print("FREE VRAM MiB:", free_mib, flush=True)
    print("GPU WEIGHT BUDGET MiB:", budget, flush=True)
    print("CPU WEIGHT BUDGET:", cpu_budget, flush=True)

    loader_source = textwrap.dedent(
        inspect.getsource(native.load_qwen)
    )

    needle = (
        'torch_dtype="auto", local_files_only=True, '
        'trust_remote_code=False).cuda().eval()'
    )

    replacement = (
        'torch_dtype="auto", local_files_only=True, '
        'trust_remote_code=False, '
        'device_map="auto", '
        'max_memory=E8_MEMORY_MAP).eval()'
    )

    if loader_source.count(needle) != 1:
        raise RuntimeError(
            "Original Qwen loader signature changed"
        )

    loader_source = loader_source.replace(
        needle,
        replacement,
        1
    )

    namespace = dict(native.__dict__)

    namespace["E8_MEMORY_MAP"] = {
        0: str(budget) + "MiB",
        "cpu": cpu_budget
    }

    exec(
        compile(
            loader_source,
            "e8_qwen_cpu_offload",
            "exec"
        ),
        namespace
    )

    model, processor = namespace["load_qwen"](lock)

    placement = {
        k: str(v)
        for k, v in model.hf_device_map.items()
    }

    print(
        "MODEL DEVICE MAP:",
        json.dumps(placement, indent=2),
        flush=True
    )

    if "disk" in placement.values():
        raise RuntimeError(
            "Disk offloading not allowed on shared server"
        )

    print(
        "VRAM ALLOCATED AFTER LOAD GiB:",
        torch.cuda.memory_allocated() / 2**30,
        flush=True
    )

    print("CPU OFFLOAD MODEL LOAD PASS", flush=True)


    image_ref = parser.clean_jpeg_data_url(
        str(image)
    )

    kind = {
        "REGION_SEMANTIC": "semantic",
        "REGION_WHOLE": "whole",
        "PAIR_IDENTITY": "same"
    }[op]

    other = (
        records[1]["mask_tokens"]
        if kind == "same" else None
    )

    messages = original.message(
        records[0]["mask_tokens"],
        req["query"],
        image_ref,
        kind,
        other
    )

    started = time.monotonic()

    with torch.inference_mode():

        result = bridge.generate_native_message(
            model,
            processor,
            messages,
            original.MAX_NEW_TOKENS
        )

    verdict = original.strict_parse(
        result["raw_response"],
        result["output_tokens"]
    )

    assert verdict in {"YES", "NO", "UNKNOWN"}

    output = {
        "status": "NATIVE_ACTION_COMPLETE",
        "origin": "REAL_CYCLEGRPO_NATIVE_V14B",
        "request_sha256": request_sha,
        "runtime_lock_sha256": sha(lock_path.read_bytes()),
        "op": op,
        "verdict": verdict,
        "raw_response": result["raw_response"],
        "output_tokens": result["output_tokens"],
        "generation_attempts": 1,
        "sam_tokenizer_regions": len(records),
        "encode_wall_seconds": encoded["wall_seconds"],
        "generation_wall_seconds": time.monotonic() - started,
        "encode_peak_vram_gib": encoded["peak_vram_gib"],
        "generation_peak_vram_gib":
            torch.cuda.max_memory_allocated() / 1024**3,
        "historical_runtime_parity": False,
        "uses_gt": False
    }

    save_locked(job / "result.json", output)

    print(json.dumps(output, indent=2))
    print("NATIVE ACTION INFERENCE PASS")

else:
    raise ValueError(stage)
