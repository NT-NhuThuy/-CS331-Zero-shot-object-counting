import json
import hashlib

from pathlib import Path
from types import SimpleNamespace

import e7_integrated_executor as integration

original_native = integration.execute_native


def fake_native_backend(request):

    assert request["uses_gt"] is False

    op = request["op"]

    # Arbitrary injected observations for
    # software contract testing only.
    # These are NOT model predictions or GT.

    verdict = (
        "NO"
        if request["query"] == "potatoes"
        else "YES"
    )

    return {
        "origin": "INJECTED_TEST",
        "op": op,
        "verdict": verdict,
        "generation_attempts": 0,
        "uses_gt": False
    }


def injected_native(executor, action, backend):

    return original_native(
        executor,
        action,
        fake_native_backend,
        test_mode=True
    )


def fake_subprocess_run(args, *, check):

    # Only intercept the recovery worker.
    # Never launch a real subprocess.

    assert check is True

    assert Path(args[2]).name == (
        "live_recovery_worker.py"
    )

    path = Path(args[3])

    request = json.loads(path.read_text())

    assert request["gt_used"] is False

    x0, y0, x1, y1 = request["tile_xyxy"]

    # Empty recovery fixture:
    # test state synchronization without inventing
    # detector proposals or candidate identities.

    result = {
        "status": "LIVE_RECOVERY_COMPLETE",

        "request_sha256": hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),

        "candidates": [],

        "detector_run": {
            "view_id": request["view_id"],
            "original_size": [
                x1 - x0,
                y1 - y0
            ],
            "output_candidates": 0,
            "second_stage_queries": 900,
            "detector_calls": 0,
            "test_double": True
        },

        "detector_forward_calls": 0,
        "wall_seconds": 0.0,
        "peak_allocated_vram_gib": 0.0,
        "test_double": True,
        "gt_used": False
    }

    with (path.parent / "result.json").open("x") as f:

        json.dump(result, f, indent=2)

    print(
        "INJECTED EMPTY RECOVERY:",
        request["view_id"]
    )

    return SimpleNamespace(returncode=0)


def install():

    integration.execute_native = injected_native

    # Replace only the recovery module's subprocess
    # reference, not Python's global subprocess module.

    integration.subprocess = SimpleNamespace(
        run=fake_subprocess_run
    )

    print("CPU TEST BACKENDS INSTALLED")
    print("REAL MODEL EXECUTION DISABLED")
