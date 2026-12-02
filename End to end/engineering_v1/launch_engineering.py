import os
import json
import runpy
import hashlib

from copy import deepcopy
from pathlib import Path

freeze = Path(os.environ["FREEZE"])

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

manifest = json.loads(
    (freeze / "freeze_manifest.json").read_text()
)

for path, expected in manifest["files"].items():

    actual = sha(path)

    assert actual == expected, (
        f"Frozen artifact mismatch: {path}"
    )

print("ENGINEERING V1 FREEZE HASH PASS", flush=True)

from joint_reconciliation import audit

import countlab.integrations.thu_t11_live_loop as t11

original = t11.run_t11_live

calls = 0


def run_with_reconciliation(executor, *args, **kwargs):

    global calls

    provider = executor.provider

    # Runner has just completed baseline inference.
    start = len(provider.runs) - 1

    assert start >= 0

    assert provider.runs[start]["view_id"] == "full"

    result = original(
        executor, *args, **kwargs
    )

    before = deepcopy(
        result["final_t09_result"]
    )

    detector_runs = provider.runs[start:]

    engineering = audit({
        "t11_run": result,
        "model_detector_runs": detector_runs
    })

    assert result["gt_used"] is False

    assert engineering["gt_used"] is False

    assert result["final_t09_result"] == before

    assert engineering[
        "operational_count_correction_authorized"
    ] is False

    result["engineering_v1"] = engineering

    calls += 1

    print(
        "ENGINEERING V1:",
        json.dumps(engineering),
        flush=True
    )

    return result


t11.run_t11_live = run_with_reconciliation

try:

    runpy.run_path(
        str(
            Path(os.environ["R4E"])
            / "launch_r4e.py"
        ),
        run_name="__main__"
    )

finally:

    t11.run_t11_live = original

    print(
        "ENGINEERING RECONCILIATION CALLS:",
        calls,
        flush=True
    )
