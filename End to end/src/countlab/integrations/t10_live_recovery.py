"""T10 live CountGD++ recovery integration.

Uses C2's frozen tile geometry and official detector interface.
Mock providers are supported for CPU integration testing.
No GT or fabricated detector responses are permitted.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import tempfile
import time

from PIL import Image

from countlab.integrations.countgd_official import (
    OfficialCountGD,
    PROTOCOL_ID,
)
from countlab.integrations.recovery import tile_bounds
from countlab.integrations.t10_candidate_bridge import (
    project_candidate,
)
from countlab.integrations.t10_live_actions import (
    LiveQwenActionExecutor,
)
from countlab.integrations.t10_live_qwen import LiveActionResult
from countlab.integrations.t10_replay_executor import action_key
from countlab.method.schema import Proposal
from countlab.method.t03_contract_v1 import validate_candidate_pool


class LiveQwenRecoveryExecutor(LiveQwenActionExecutor):
    """Execute unary, pair and targeted recovery actions."""

    def __init__(
        self,
        *,
        provider,
        grids=(2,),
        overlap=0.2,
        max_tiles=4,
        recovery_origin="TEST_DOUBLE",
        **kwargs,
    ):
        super().__init__(**kwargs)

        if getattr(provider, "protocol_id", None) != PROTOCOL_ID:
            raise ValueError("Official CountGD++ protocol required")

        if recovery_origin not in (
            "TEST_DOUBLE",
            "REAL_COUNTGD_UNVERIFIED",
        ):
            raise ValueError("Invalid recovery origin")

        if recovery_origin == "REAL_COUNTGD_UNVERIFIED":
            if not isinstance(provider, OfficialCountGD):
                raise ValueError("Real recovery requires OfficialCountGD")

            if provider.provenance.get("evidence_level") != (
                "GPU_PATH_UNVALIDATED"
            ):
                raise ValueError("Actual GPU-backed provider required")

        self.provider = provider
        self.recovery_origin = recovery_origin

        with Image.open(self.image_path) as image:
            self.image_size = image.size

        tiles = tile_bounds(
            *self.image_size,
            grids=tuple(grids),
            overlap=overlap,
            max_tiles=max_tiles,
        )

        self.tile_lookup = dict(tiles)

        if len(self.tile_lookup) != len(tiles):
            raise ValueError("Duplicate recovery view ID")

    @property
    def available_recovery_views(self):
        return list(self.tile_lookup)

    def execute(self, action: dict) -> LiveActionResult:
        if not isinstance(action, dict):
            raise ValueError("Action must be a dictionary")

        if action.get("type") != "RECOVER_VIEW":
            return super().execute(action)

        key = action_key(action)

        if key in self.used_actions:
            raise ValueError("Recovery action already executed")

        view_id = action["view_id"]

        if view_id not in self.tile_lookup:
            raise ValueError("Unknown recovery view ID")

        x0, y0, x1, y1 = self.tile_lookup[view_id]

        self.used_actions.add(key)
        started = time.perf_counter()

        # Only the selected tile is sent to the detector.
        with Image.open(self.image_path) as image:
            crop = image.convert("RGB").crop(
                (x0, y0, x1, y1)
            )

        with tempfile.TemporaryDirectory(
            prefix="unicount_t10_recovery_"
        ) as temp:
            tile_path = Path(temp) / (view_id + ".png")
            crop.save(tile_path)

            # Same detector interface used in C2 recovery.py.
            raw_candidates = self.provider.infer(
                tile_path,
                self.manifest["query_text"],
                role="rescue",
                view_id=view_id,
                offset=(x0, y0),
                image_id=self.manifest["image_id"],
            )

        if not isinstance(raw_candidates, list):
            raise ValueError("Detector output must be a list")

        projected = []

        for raw in raw_candidates:
            if raw.get("view_id") != view_id:
                raise ValueError("Recovery view mismatch")

            candidate = project_candidate(raw)

            # Boxes must be in ORIGINAL image coordinates.
            bx0, by0, bx1, by1 = candidate["box_xyxy"]

            if not (
                x0 <= bx0 < bx1 <= x1
                and y0 <= by0 < by1 <= y1
            ):
                raise ValueError(
                    "Recovery box outside source tile"
                )

            projected.append(candidate)

        prospective = deepcopy(self.manifest)
        prospective["rescue"].extend(
            deepcopy(projected)
        )

        # Validate before changing the active state.
        validate_candidate_pool(prospective)

        new_proposals = {
            p["candidate_id"]: Proposal.parse(p, "rescue")
            for p in projected
        }

        self.manifest = prospective
        self.candidates.update(new_proposals)

        elapsed = time.perf_counter() - started

        self.execution_log.append({
            "action": deepcopy(action),
            "origin": self.recovery_origin,
            "status": "RECOVERY_COMPLETED",
            "view_id": view_id,
            "tile_xyxy": [x0, y0, x1, y1],
            "new_candidate_ids": [
                p["candidate_id"] for p in projected
            ],
            "new_candidate_count": len(projected),
            "detector_protocol": PROTOCOL_ID,
            "elapsed_seconds": elapsed,
            "model_calls_measured": False,
            "gpu_cost_measured": False,
        })

        return LiveActionResult(
            status=(
                "LIVE_RECOVERY"
                if self.recovery_origin == "REAL_COUNTGD_UNVERIFIED"
                else "INJECTED_RECOVERY"
            ),
            event=None,
            rescues=deepcopy(projected),
            provenance=self.recovery_origin,
        )
