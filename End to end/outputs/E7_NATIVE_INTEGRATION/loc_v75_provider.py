import ast
import re
import json
import math
import hashlib
import zipfile

from pathlib import Path

import numpy as np

from PIL import Image, ImageDraw, ImageOps


class OriginalV75Provider:

    def __init__(self, root):

        self.root = Path(root)

        archive = (
            self.root / "outputs"
            / "TEAM_ORIGINAL_METHODS_20261125_003351.zip"
        )

        name = (
            "loc_shared/notebooks/04_validation/"
            "V7_5_Replication_240.ipynb"
        )

        with zipfile.ZipFile(archive) as z:
            raw = z.read(name)

        self.notebook_sha256 = hashlib.sha256(
            raw
        ).hexdigest()

        assert self.notebook_sha256 == (
            "acd1bd498df4e13d0d266a865df74a292"
            "5b0560954c36df33da409e656d6bc00"
        )

        self.cells = json.loads(raw)["cells"]

        self.ns = {
            "np": np,
            "math": math,
            "re": re,
            "json": json,
            "Path": Path,
            "Image": Image,
            "ImageDraw": ImageDraw,
            "ImageOps": ImageOps
        }

        constants = {
            "SEED",
            "COUNTGD_THRESH",
            "TILE_OVERLAP_FRAC",
            "NMS_IOU",
            "N_SAMPLE",
            "MIN_LOCAL_YES",
            "CONTEXT_MULTIPLIER",
            "PANEL_SIZE",
            "TRIGGER_BASELINE_MAX",
            "MIN_TILED",
            "MAX_SCALE_RATIO",
            "FINE_GRIDS",
            "QWEN_MODEL_ID",
            "PROTOCOL"
        }

        nodes = [
            n for n in ast.parse(self.source(1)).body
            if isinstance(n, ast.Assign)
            and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name)
            and n.targets[0].id in constants
        ]

        module = ast.Module(
            body=nodes,
            type_ignores=[]
        )

        exec(
            compile(module, "V75_ORIGINAL_CONFIG", "exec"),
            self.ns
        )

        assert constants.issubset(self.ns)

        for i in (9, 15):

            exec(
                compile(
                    self.source(i),
                    f"V75_ORIGINAL_CELL_{i}",
                    "exec"
                ),
                self.ns
            )

        self.verifier_bound = False

        print("ORIGINAL V75 NOTEBOOK HASH PASS")
        print("ORIGINAL GEOMETRY AND PARSER LOADED")

    def source(self, i):
        return "".join(self.cells[i]["source"])

    def bind_verifier(self, verifier):

        import torch

        from qwen_vl_utils import (
            process_vision_info
        )

        self.ns.update(
            torch=torch,
            processor=verifier.processor,
            model=verifier.model,
            process_vision_info=process_vision_info
        )

        exec(
            compile(
                self.source(16),
                "V75_ORIGINAL_QWEN_GATE",
                "exec"
            ),
            self.ns
        )

        self.verifier_bound = True

    def count_tiled(
        self,
        image,
        target,
        grid,
        count_callback
    ):

        assert grid in self.ns["FINE_GRIDS"]

        self.ns["countgd_namespace"] = {
            "count": count_callback
        }

        try:

            return self.ns["count_tiled"](
                image, target, grid
            )

        finally:

            self.ns.pop("countgd_namespace")

    def gate(
        self,
        baseline,
        boxes,
        *,
        full_presence,
        local_confirmation
    ):

        ns = self.ns

        n4 = len(boxes["grid4"])
        n8 = len(boxes["grid8"])
        n12 = len(boxes["grid12"])

        minimum = ns["MIN_TILED"]

        approved = False
        full_label = "NOT_RUN"
        local_yes = 0
        panel_complete = False
        raw_full = ""
        raw_panel = ""
        chosen = []
        parsed = {}
        calls = 0

        count = baseline

        ratio = max(n8, n12) / max(
            1, min(n8, n12)
        )

        if n8 >= minimum and n12 >= minimum:

            raw_full = full_presence()
            calls += 1

            full_label = ns["parse_full"](raw_full)

            if full_label == "YES":

                chosen = ns["choose_diverse"](
                    boxes["grid12"],
                    ns["N_SAMPLE"]
                )

                if len(chosen) == ns["N_SAMPLE"]:

                    raw_panel = local_confirmation(chosen)
                    calls += 1

                    parsed = ns["parse_panel"](
                        raw_panel,
                        ns["N_SAMPLE"]
                    )

                    panel_complete = (
                        len(parsed) == ns["N_SAMPLE"]
                    )

                    local_yes = sum(
                        x == "YES"
                        for x in parsed.values()
                    )

            approved = (
                full_label == "YES"
                and panel_complete
                and local_yes >= ns["MIN_LOCAL_YES"]
                and ratio <= ns["MAX_SCALE_RATIO"]
            )

            if approved:

                count = max(
                    baseline,
                    int(round((n8 + n12) / 2))
                )

        observations = []

        for i, box in enumerate(chosen):

            verdict = parsed.get(
                i, "UNCERTAIN"
            )

            observations.append({
                "box_xyxy": box["box"],
                "score": box["score"],
                "grid": box["grid"],
                "cell": box["cell"],
                "verdict": (
                    "UNKNOWN"
                    if verdict == "UNCERTAIN"
                    else verdict
                ),
                "scope": "V75_LOCAL_PANEL",
                "exact_candidate_id_bound": False
            })

        return {
            "baseline_count": baseline,
            "grid4": n4,
            "grid8": n8,
            "grid12": n12,
            "ratio_8_12": round(ratio, 4),
            "full_gate": full_label,
            "full_raw": raw_full,
            "local_yes": local_yes,
            "panel_complete": panel_complete,
            "panel_raw": raw_panel,
            "rescue_accepted": bool(approved),
            "v75rep_count": count,
            "qwen_logical_calls": calls,
            "sample_observations": observations,
            "operational_count_correction_authorized": False,
            "gt_used": False
        }

    def live_gate(
        self,
        image,
        target,
        baseline,
        boxes
    ):

        assert self.verifier_bound

        def full():
            return self.ns["full_presence"](
                image, target
            )

        def local(chosen):
            raw, sheet = (
                self.ns["local_confirmation"](
                    image, target, chosen
                )
            )
            return raw

        return self.gate(
            baseline,
            boxes,
            full_presence=full,
            local_confirmation=local
        )
