import os
import sys
import json
import time
import inspect
import hashlib

from pathlib import Path

from PIL import Image

import torch

from countlab.integrations.t10_candidate_bridge import (
    project_candidate
)

out = Path(os.environ["E7"])

images = Path(os.environ["FSC_IMAGES"]).resolve()

def load(p):
    return json.loads(Path(p).read_text())

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()



free, total = torch.cuda.mem_get_info()

print("DETECTOR STARTUP FREE VRAM:", free / 1024**3)

assert free / 1024**3 >= 6

load_started = time.monotonic()

# Reuse exactly the detector initialization that
# succeeded in E7.2C.8.
source = (
    out / "smoke_loc_v7_feedback.py"
).read_text()

start = source.index(
    "# Preserve original E2A compatibility bridge."
)

end = source.index(
    "original = OriginalV7Provider(root)"
)

initialization = source[start:end]

exec(
    compile(
        initialization,
        "verified_detector_initialization",
        "exec"
    ),
    globals()
)



torch.cuda.synchronize()

print(
    "RESIDENT DETECTOR LOAD SECONDS:",
    time.monotonic() - load_started,
    flush=True
)

free, total = torch.cuda.mem_get_info()

print("FREE VRAM AFTER DETECTOR LOAD:", free / 1024**3)

assert free / 1024**3 >= 4


def process_request(request_path):
    request_path = Path(request_path).resolve()

    req = load(request_path)

    assert req["gt_used"] is False

    image_path = Path(req["image_path"]).resolve()

    assert image_path.is_relative_to(images)

    assert sha(image_path) == req["image_sha256"]

    with Image.open(image_path) as im:

        width, height = im.size

        x0, y0, x1, y1 = req["tile_xyxy"]

        assert 0 <= x0 < x1 <= width
        assert 0 <= y0 < y1 <= height

        crop = im.convert("RGB").crop(
            (x0, y0, x1, y1)
        )

    tile_path = request_path.parent / "tile.png"

    crop.save(tile_path)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    started = time.monotonic()

    raw = detector.infer(
        tile_path,
        req["query_text"],
        role="rescue",
        view_id=req["view_id"],
        offset=(x0, y0),
        image_id=req["image_id"]
    )

    candidates = [
        project_candidate(r)
        for r in raw
    ]

    for c in candidates:

        assert c["view_id"] == req["view_id"]

        bx0, by0, bx1, by1 = c["box_xyxy"]

        assert x0 <= bx0 < bx1 <= x1
        assert y0 <= by0 < by1 <= y1

        extra = c["provenance"]["detector_extra"]

        assert 0 <= extra["native_query_index"] < 900

    run = detector.runs[-1]

    assert run["view_id"] == req["view_id"]

    assert run["output_candidates"] == len(candidates)

    torch.cuda.synchronize()

    result = {
        "status": "LIVE_RECOVERY_COMPLETE",
        "runtime": "PERSISTENT_DETECTOR_V3",
        "peak_reserved_vram_gib":
            torch.cuda.max_memory_reserved() / 1024**3,
        "request_sha256": sha(request_path),
        "candidates": candidates,
        "detector_run": run,
        "detector_forward_calls": run["detector_calls"],
        "wall_seconds": time.monotonic() - started,
        "peak_allocated_vram_gib":
            torch.cuda.max_memory_allocated() / 1024**3,
        "gt_used": False
    }

    path = request_path.parent / "result.json"

    with path.open("x") as f:
        json.dump(
            result,
            f,
            indent=2,
            allow_nan=False
        )

    print("RECOVERY CANDIDATES:", len(candidates))

    print("LIVE RECOVERY WORKER PASS")



print("E7_RECOVERY_READY", flush=True)

for line in sys.stdin:

    request = json.loads(line)

    if request.get("command") == "shutdown":
        break

    process_request(request["request_path"])

    print("E7_RECOVERY_DONE", flush=True)

print("E7_RECOVERY_WORKER_STOPPED", flush=True)
