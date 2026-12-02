import os
import sys
import json
import math
import time
import hashlib
import tempfile
import subprocess

from pathlib import Path
from copy import deepcopy

from PIL import Image

from countlab.integrations.t10_live_recovery import (
    LiveQwenRecoveryExecutor
)

from countlab.integrations.t10_live_qwen import (
    LiveActionResult
)

from countlab.integrations.t10_replay_executor import (
    action_key
)

from countlab.method.t03_contract_v1 import (
    validate_candidate_pool
)

from native_t10_adapter import (
    execute_native,
    real_native_backend
)


def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()


def recovery_views(width, height):

    # Original V7.5 tile geometry.
    # Controller chooses views rather than exhaustively
    # executing all three grids.

    views = {}

    for grid in (4, 8, 12):

        for gy in range(grid):

            for gx in range(grid):

                cx0 = int(round(gx * width / grid))
                cx1 = int(round((gx + 1) * width / grid))

                cy0 = int(round(gy * height / grid))
                cy1 = int(round((gy + 1) * height / grid))

                dx = (cx1 - cx0) * .20
                dy = (cy1 - cy0) * .20

                x0 = max(0, math.floor(cx0 - dx))
                x1 = min(width, math.ceil(cx1 + dx))

                y0 = max(0, math.floor(cy0 - dy))
                y1 = min(height, math.ceil(cy1 + dy))

                if min(x1 - x0, y1 - y0) < 8:
                    continue

                vid = f"g{grid}_r{gy}_c{gx}"

                views[vid] = (x0, y0, x1, y1)

    return views


class E7IntegratedExecutor(
    LiveQwenRecoveryExecutor
):

    def __init__(
        self,
        manifest,
        image_path,
        *,
        run_id,
        max_recovery_views=1
    ):

        # Explicit implementation of the fields consumed
        # by original T11. GPU providers run in isolated
        # subprocesses instead of the parent process.

        validate_candidate_pool(manifest)

        self.manifest = deepcopy(manifest)

        self.image_path = Path(image_path).resolve()

        self.image_sha256 = sha(self.image_path)

        assert self.image_sha256 == (
            manifest["metadata"]["image_sha256"]
        )

        self.run_id = run_id

        self.used_actions = set()

        self.execution_log = []

        self.detector_runs = []

        self.origin = "REAL_CYCLEGRPO_NATIVE_V14B"

        self.recovery_origin = (
            "REAL_COUNTGD_UNVERIFIED"
        )

        self.candidates = {
            c["candidate_id"]: c
            for role in ("baseline", "rescue")
            for c in self.manifest[role]
        }

        with Image.open(self.image_path) as im:
            self.image_size = im.size

        self.tile_lookup = recovery_views(
            *self.image_size
        )

        self.max_recovery_views = max_recovery_views

        self.recovery_count = 0

    @property
    def available_recovery_views(self):

        if self.recovery_count >= (
            self.max_recovery_views
        ):
            return []

        return list(self.tile_lookup)

    def execute(self, action):

        op = action["type"]

        if op != "RECOVER_VIEW":

            return execute_native(
                self,
                action,
                real_native_backend
            )

        key = action_key(action)

        assert key not in self.used_actions

        view = action["view_id"]

        assert view in self.available_recovery_views

        e7 = Path(os.environ["E7"])

        runs = e7 / (
            "integrated_recovery_cpu_tests"
            if self.recovery_origin == "TEST_DOUBLE"
            else "integrated_recovery_runs"
        )
        runs.mkdir(exist_ok=True)

        job = Path(tempfile.mkdtemp(
            prefix="recovery_",
            dir=runs
        ))

        request = {
            "query_id": self.manifest["query_id"],
            "query_text": self.manifest["query_text"],
            "image_id": self.manifest["image_id"],
            "image_path": str(self.image_path),
            "image_sha256": self.image_sha256,
            "view_id": view,
            "tile_xyxy": list(
                self.tile_lookup[view]
            ),
            "gt_used": False
        }

        rp = job / "request.json"

        rp.write_text(
            json.dumps(request, indent=2)
        )

        started = time.monotonic()

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(e7 / "live_recovery_worker.py"),
                str(rp)
            ],
            check=True
        )

        result = json.loads(
            (job / "result.json").read_text()
        )

        assert result["request_sha256"] == sha(rp)

        assert result["status"] == (
            "LIVE_RECOVERY_COMPLETE"
        )

        assert result["gt_used"] is False

        rescues = result["candidates"]

        prospective = deepcopy(self.manifest)

        prospective["rescue"].extend(
            deepcopy(rescues)
        )

        validate_candidate_pool(prospective)

        for c in rescues:

            cid = c["candidate_id"]

            assert cid not in self.candidates

            self.candidates[cid] = c

        self.manifest = prospective

        self.used_actions.add(key)

        self.recovery_count += 1

        self.detector_runs.append(
            result["detector_run"]
        )

        self.execution_log.append({
            "action": deepcopy(action),
            "origin": self.recovery_origin,
            "status": "RECOVERY_COMPLETED",
            "view_id": view,
            "tile_xyxy": request["tile_xyxy"],
            "new_candidate_ids": [
                c["candidate_id"]
                for c in rescues
            ],
            "new_candidate_count": len(rescues),
            "detector_forward_calls":
                result["detector_forward_calls"],
            "worker_result": result,
            "total_backend_wall_seconds":
                time.monotonic() - started,
            "artifact_dir": str(job),
            "gt_used": False
        })

        return LiveActionResult(
            status="LIVE_RECOVERY",
            event=None,
            rescues=deepcopy(rescues),
            provenance=self.recovery_origin
        )
