import os
import sys
import json
import time
import fcntl
import runpy
import shutil
import hashlib
import tempfile
import subprocess
from pathlib import Path

BASE = Path("/mlcv1/WorkingSpace/Personal/core_baotg/thu")
NEW = BASE / "UNICOUNT_GPU152_V22"
STAGE = NEW / "port_stage"
BRIDGE = STAGE / "runtime_bridge"
NATIVE = STAGE / "runtime_fixed"
E7 = NATIVE / "E7"
WORK = NATIVE / "WORK"
ROOT = E7 / "native_action_runs"

REF = ROOT / "action_78n_3d1n"
WORKER = E7 / "native_action_worker_e8_offload_fixed.py"
ADAPTER = BRIDGE / "native_jpeg_transport.py"

ALLOWED_IMAGES = (
    BRIDGE / "generalized_sessions/e84_mgve43h4/images"
).resolve()

EXPECTED_REQUEST_SHA = (
    "082803e7de84f637cc4d69221461557a"
    "8e3fa0ba903cc411a9e47a29bd01c64d"
)

def load(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require_host():
    assert os.uname().nodename == "pc-152-Precision-T7610"
    assert os.getuid() == 1011
    assert os.environ.get("UNICOUNT_DIRECT_GPU152") == "1"

def gpu_gate():
    raw = subprocess.check_output([
        "nvidia-smi", "-i", "0",
        "--query-gpu=memory.free,utilization.gpu",
        "--format=csv,noheader,nounits"
    ], text=True)

    free, util = map(int, raw.strip().split(","))

    print("GPU FREE:", free, "UTIL:", util, flush=True)

    assert free >= 20480, "BLOCKED_VRAM"
    assert util <= 10, "BLOCKED_GPU_UTIL"

    available = next(
        int(x.split()[1])
        for x in Path("/proc/meminfo").read_text().splitlines()
        if x.startswith("MemAvailable:")
    )

    assert available >= 20 * 1024**2, "BLOCKED_RAM"

    print("RESOURCE GATE PASS", flush=True)

require_host()

if sys.argv[1] == "--child":
    import torch

    free, total = torch.cuda.mem_get_info()

    assert free >= 12 * 2**30

    torch.cuda.set_per_process_memory_fraction(
        min(1.0, 10 * 2**30 / total),
        device=0
    )

    phase, request = sys.argv[2:4]

    req = load(Path(request))
    image = Path(req["image_path"]).resolve()

    assert image.is_relative_to(ALLOWED_IMAGES)
    assert sha(image) == req["image_sha256"]
    assert req["uses_gt"] is False

    os.environ["FSC_IMAGES"] = str(ALLOWED_IMAGES)
    os.environ["E7"] = str(E7)
    os.environ["WORK"] = str(WORK)

    print("IMAGE ROOT:", ALLOWED_IMAGES, flush=True)
    print("IMAGE PATH VALIDATION PASS", flush=True)
    print("CUDA ALLOCATOR CAP: 10 GiB", flush=True)

    if phase == "encode":

        sys.argv = [str(WORKER), phase, request]
        sys.path.insert(0, str(E7))

        runpy.run_path(
            str(WORKER),
            run_name="__main__"
        )

    else:

        assert phase == "infer"

        sys.argv = [
            str(ADAPTER),
            str(WORKER),
            request
        ]

        runpy.run_path(
            str(ADAPTER),
            run_name="__main__"
        )

    print(
        "PEAK ALLOCATED GiB:",
        torch.cuda.max_memory_allocated() / 2**30,
        flush=True
    )

    print(
        "PEAK RESERVED GiB:",
        torch.cuda.max_memory_reserved() / 2**30,
        flush=True
    )

    raise SystemExit(0)

budget = int(sys.argv[1])

assert budget in (3072, 6144)

locks = []

for p in (
    NEW / "locks/website_comparison.lock",
    NEW / "locks/gpu152_demo.lock",
    WORK / "native_smoke.lock"
):
    f = p.open("a+")

    fcntl.flock(
        f.fileno(),
        fcntl.LOCK_EX | fcntl.LOCK_NB
    )

    locks.append(f)

gpu_gate()

sys.path.insert(0, str(BRIDGE))

import unicount_ws165_live as bridge

bridge.require_direct_gpu152()
bridge.rt.check_sources()

old = load(REF / "result.json")
req = load(REF / "request.json")

assert sha(REF / "request.json") == EXPECTED_REQUEST_SHA
assert old["request_sha256"] == EXPECTED_REQUEST_SHA

image = Path(req["image_path"]).resolve()

assert image.is_relative_to(ALLOWED_IMAGES)
assert sha(image) == req["image_sha256"]

assert req["uses_gt"] is False
assert old["uses_gt"] is False
assert old["status"] == "NATIVE_ACTION_COMPLETE"
assert old["op"] == "REGION_WHOLE"

os.environ["E7"] = str(E7)
os.environ["WORK"] = str(WORK)
os.environ["FSC_IMAGES"] = str(ALLOWED_IMAGES)
os.environ["E8_GPU_WEIGHT_MIB"] = str(budget)
os.environ["E8_CPU_WEIGHT_MEMORY"] = "10GiB"

print("BENCHMARK INPUT LOCK PASS", flush=True)
print("IMAGE ROOT:", ALLOWED_IMAGES, flush=True)
print("WEIGHT BUDGET MiB:", budget, flush=True)

job = Path(tempfile.mkdtemp(
    prefix=f"perf_p1_{budget}_",
    dir=ROOT
))

shutil.copy2(
    REF / "request.json",
    job / "request.json"
)

print("BENCHMARK:", job, flush=True)

times = {}

for phase in ("encode", "infer"):

    gpu_gate()

    started = time.monotonic()

    subprocess.run([
        sys.executable,
        "-B", "-u",
        str(Path(__file__).resolve()),
        "--child",
        phase,
        str(job / "request.json")
    ],
        check=True,
        timeout=900,
        pass_fds=tuple(f.fileno() for f in locks)
    )

    times[phase] = time.monotonic() - started

    print(
        "PHASE COMPLETE:",
        phase,
        times[phase],
        flush=True
    )

r = load(job / "result.json")

assert r["status"] == "NATIVE_ACTION_COMPLETE"
assert r["origin"] == old["origin"]
assert r["request_sha256"] == old["request_sha256"]
assert r["runtime_lock_sha256"] == old["runtime_lock_sha256"]
assert r["uses_gt"] is False

old_enc = load(REF / "encodings.json")
new_enc = load(job / "encodings.json")

old_tokens = [
    x["mask_tokens"]
    for x in old_enc["encodings"]
]

new_tokens = [
    x["mask_tokens"]
    for x in new_enc["encodings"]
]

summary = {
    "weight_budget_mib": budget,
    "allocator_cap_gib": 10,
    "encode_wall_seconds": times["encode"],
    "infer_wall_seconds": times["infer"],
    "total_wall_seconds": sum(times.values()),
    "generation_seconds": r["generation_wall_seconds"],
    "peak_vram_gib": r["generation_peak_vram_gib"],
    "verdict": r["verdict"],
    "verdict_parity": r["verdict"] == old["verdict"],
    "raw_parity": r["raw_response"] == old["raw_response"],
    "mask_token_parity": old_tokens == new_tokens,
    "jpeg_parity": (
        sha(job / "native_transport.jpg")
        == sha(REF / "native_transport.jpg")
    ),
    "evidence": str(job)
}

summary["parity_pass"] = all(
    summary[k] for k in (
        "verdict_parity",
        "raw_parity",
        "mask_token_parity",
        "jpeg_parity"
    )
)

(job / "benchmark_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2), flush=True)

assert summary["parity_pass"], "BENCHMARK PARITY FAIL"

print("BENCHMARK PARITY PASS", flush=True)
