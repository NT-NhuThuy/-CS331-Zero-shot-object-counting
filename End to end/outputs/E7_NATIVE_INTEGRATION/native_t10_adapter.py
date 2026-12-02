import os
import sys
import json
import time
import hashlib
import tempfile
import subprocess

from pathlib import Path
from copy import deepcopy
from types import MethodType

from countlab.integrations.t10_live_qwen import (
    LiveActionResult
)

from countlab.integrations.t10_replay_executor import (
    action_key
)

from countlab.method.joint_solver_v2 import (
    validate_event_contract
)

NATIVE_OPS = {
    "REGION_SEMANTIC",
    "REGION_WHOLE",
    "PAIR_IDENTITY"
}

def digest(obj):
    raw = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":")
    ).encode()

    return hashlib.sha256(raw).hexdigest()

def real_native_backend(request):

    e7 = Path(os.environ["E7"])

    runs = e7 / "native_action_runs"

    runs.mkdir(exist_ok=True)

    job = Path(tempfile.mkdtemp(
        prefix="action_",
        dir=runs
    ))

    rp = job / "request.json"

    rp.write_text(
        json.dumps(request, indent=2) + "\n"
    )

    worker = e7 / "native_action_worker.py"

    started = time.monotonic()

    for stage in ("encode", "infer"):

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(worker),
                stage,
                str(rp)
            ],
            check=True
        )

    result = json.loads(
        (job / "result.json").read_text()
    )

    expected = hashlib.sha256(
        rp.read_bytes()
    ).hexdigest()

    assert result["request_sha256"] == expected

    assert result["status"] == "NATIVE_ACTION_COMPLETE"

    assert result["uses_gt"] is False

    result["total_backend_wall_seconds"] = (
        time.monotonic() - started
    )

    result["artifact_dir"] = str(job)

    return result

def execute_native(
    executor,
    action,
    backend,
    *,
    test_mode=False
):

    op = action["type"]

    assert op in NATIVE_OPS

    key = action_key(action)

    if key in executor.used_actions:
        raise ValueError("Action already executed")

    if op == "PAIR_IDENTITY":

        ids = [action["a"], action["b"]]

        assert ids == sorted(ids)
        assert ids[0] != ids[1]

    else:
        ids = [action["candidate_id"]]

    regions = []

    manifest_candidates = {
        c["candidate_id"]: c
        for role in ("baseline", "rescue")
        for c in executor.manifest[role]
    }

    assert len(manifest_candidates) == (
        len(executor.manifest["baseline"])
        + len(executor.manifest["rescue"])
    )

    for cid in ids:

        assert cid in executor.candidates

        candidate = manifest_candidates[cid]

        assert candidate["candidate_id"] == cid

        regions.append({
            "candidate_id": cid,
            "box_xyxy": candidate["box_xyxy"]
        })

    request = {
        "schema": "unicount_native_action_v1",
        "query_id": executor.manifest["query_id"],
        "query": executor.manifest["query_text"],
        "image_path": str(
            Path(executor.image_path).resolve()
        ),
        "image_sha256": executor.image_sha256,
        "op": op,
        "regions": regions,
        "uses_gt": False
    }

    result = backend(request)

    verdict = result["verdict"]

    assert verdict in {
        "YES", "NO", "UNKNOWN"
    }

    assert result["op"] == op

    assert result["uses_gt"] is False

    origin = result["origin"]

    if test_mode:
        assert origin == "INJECTED_TEST"
    else:
        assert origin == (
            "REAL_CYCLEGRPO_NATIVE_V14B"
        )

    ref = "native_v14b:" + digest({
        "run_id": executor.run_id,
        "request": request,
        "result": result
    })

    if op == "PAIR_IDENTITY":

        relation = {
            "YES": "SAME",
            "NO": "DIFFERENT",
            "UNKNOWN": "UNKNOWN"
        }[verdict]

        event = {
            "op": op,
            "a": ids[0],
            "b": ids[1],
            "relation": relation,
            "evidence_ref": ref
        }

    else:

        event = {
            "op": op,
            "candidate_id": ids[0],
            "verdict": verdict,
            "evidence_ref": ref
        }

    validate_event_contract([event])

    executor.used_actions.add(key)

    executor.execution_log.append({
        "action": deepcopy(action),
        "evidence_ref": ref,
        "origin": origin,
        "generation_attempts":
            result["generation_attempts"],
        "native_result": result,
        "gt_used": False
    })

    return LiveActionResult(
        status=(
            "INJECTED_TEST_OBSERVATION"
            if test_mode
            else "LIVE_NATIVE_OBSERVATION"
        ),
        event=event,
        rescues=[],
        provenance=origin
    )

def install_native_adapter(
    executor,
    backend=real_native_backend,
    native_ops=None
):

    enabled = (
        NATIVE_OPS
        if native_ops is None
        else set(native_ops)
    )

    assert enabled <= NATIVE_OPS

    original_execute = executor.execute

    def dispatch(self, action):

        if action["type"] in enabled:
            return execute_native(
                self,
                action,
                backend
            )

        # Original Loc provider remains available.
        # RECOVER_VIEW is never handled by native unary.
        return original_execute(action)

    executor.execute = MethodType(
        dispatch,
        executor
    )

    return original_execute
