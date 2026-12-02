import os
import ast
import json
import inspect
import hashlib
import zipfile
import subprocess

from pathlib import Path
from copy import deepcopy

NOTEBOOK_SHA256 = (
    "2d66bf59ca1c42bd503aac3fd944f095"
    "af3d3c0bae0508e2fd0c7c92971c49f3"
)

NATIVE_SOURCE_SHA256 = (
    "3bee2ab0a48c564991fd87b75f0be681"
    "df69e7efa8acc3c4f1863cc2ce9f1b9a"
)

def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


class OriginalV7Provider:

    def __init__(self, root):

        self.root = Path(root).resolve()

        self.images = Path(
            os.environ["FSC_IMAGES"]
        ).resolve()

        self.repo = (
            self.root.parent
            / "CountGDPlusPlus_UNICOUNT_PINNED"
        )

        archive = (
            self.root / "outputs"
            / "TEAM_ORIGINAL_METHODS_20261125_003351.zip"
        )

        name = (
            "loc_shared/notebooks/02_joint_test/"
            "V7_Auto_Run_Remaining_944.ipynb"
        )

        with zipfile.ZipFile(archive) as z:
            raw = z.read(name)

        assert hashlib.sha256(
            raw
        ).hexdigest() == NOTEBOOK_SHA256

        cells = json.loads(raw)["cells"]

        self.ns = {
            "__name__": "unicount_loc_v7_original",
            "CONTACT_SHEET_SIZE": 12,
            "PANEL_SIZE": 224,
            "CROP_PADDING_FRAC": 0.30,
            "MAX_POS_BOXES_TO_VERIFY_PER_IMAGE": 80,
            "DISCOVERY_REJECTED_CROPS": 6,
            "MAX_KEEP_CROPS": 6,
            "MAX_REJECT_CROPS": 6,
            "MIN_KEEP_BOXES_FOR_TARGET_CONSENSUS": 5,
            "RETENTION_THRESHOLD": 0.50,
            "KEEP_ON_PARSE_FAILURE": True,
            "COUNTGD_THRESH": 0.23
        }

        # Load original utility, prompts, parser,
        # feedback wrapper and router.
        for index in (9, 10, 11, 12, 13, 14):

            source = "".join(
                cells[index]["source"]
            )

            exec(
                compile(
                    source,
                    f"LOC_ORIGINAL_CELL_{index}",
                    "exec"
                ),
                self.ns
            )

        assert callable(
            self.ns["route_v7"]
        )

        assert callable(
            self.ns["countgd_feedback"]
        )

        self.detector = None

        print("ORIGINAL V7 NOTEBOOK HASH PASS")
        print("ORIGINAL V7 FUNCTIONS LOADED")

    def route(
        self,
        evidence,
        negative_text_count,
        negative_exemplar_count
    ):

        assert evidence["gt_used"] is False

        payload = {
            **deepcopy(evidence),

            "neg_text_count":
                negative_text_count,

            "neg_text_exemplar_count":
                negative_exemplar_count
        }

        route, count, reason = (
            self.ns["route_v7"](payload)
        )

        assert int(count) >= 0

        return {
            "route": route,
            "count_proposal": int(count),
            "reason": reason,
            "scope": "QUERY_LEVEL",
            "scene_zero_certified": False,
            "gt_used": False
        }

    def bind_detector(self, provider):

        from countlab.integrations.countgd_official import (
            OfficialCountGD,
            PROTOCOL_ID
        )

        assert isinstance(
            provider,
            OfficialCountGD
        )

        assert provider.protocol_id == PROTOCOL_ID

        native_path = self.repo / "test_dataset.py"

        raw = native_path.read_bytes()

        assert sha(native_path) == (
            NATIVE_SOURCE_SHA256
        )

        git_raw = subprocess.check_output([
            "git", "-C", str(self.repo),
            "show", "HEAD:test_dataset.py"
        ])

        assert raw == git_raw

        source = raw.decode("utf-8")

        cut = source.find("logging.basicConfig")

        assert cut >= 0

        definitions = source[:cut]

        tree = ast.parse(definitions)

        names = {
            n.name
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
        }

        assert "_predict" in names

        assert "get_box_coords_from_boxes" in names

        native = {
            "__name__": "unicount_loc_native_feedback",
            "__file__": str(native_path)
        }

        previous_cwd = os.getcwd()

        try:

            os.chdir(self.repo)

            exec(
                compile(
                    definitions,
                    str(native_path),
                    "exec"
                ),
                native
            )

        finally:

            os.chdir(previous_cwd)

        backend = provider.engine.backend

        native.update(
            model=backend.model,
            transform=backend.transform,
            device=backend.device,
            CONF_THRESH=0.23
        )

        inspect.signature(
            native["_predict"]
        ).bind(None, "", {}, [], [])

        self.ns["ns"] = native

        self.detector = provider

        print("ORIGINAL V7 LIVE DETECTOR BOUND")

    def execute_feedback(
        self,
        row,
        evidence,
        *,
        evidence_origin
    ):

        import time
        import torch

        assert evidence["gt_used"] is False

        assert evidence["query_id"] == row["query_id"]

        assert evidence["baseline_count"] == (
            row["baseline_count"]
        )

        image = (
            self.images / row["image_path"]
        ).resolve()

        assert image.is_relative_to(self.images)

        assert sha(image) == row["image_sha256"]

        baseline = row["baseline_count"]

        negative_text = baseline
        negative_exemplar = baseline

        feedback = {}

        calls = [0]

        started = time.monotonic()

        if evidence["decision"] == "USE":

            assert self.detector is not None

            assert evidence["confounder"]

            assert evidence["representative_box"] is not None

            def count_forward(module, args):
                calls[0] += 1

            handle = (
                self.detector.engine.backend.model
                .register_forward_pre_hook(count_forward)
            )

            try:

                with torch.inference_mode():

                    with self.detector.engine.seeded():

                        text_result = (
                            self.ns["countgd_feedback"](
                                image,
                                row["query_text"],
                                evidence["confounder"],
                                None,
                                False
                            )
                        )

                    with self.detector.engine.seeded():

                        exemplar_result = (
                            self.ns["countgd_feedback"](
                                image,
                                row["query_text"],
                                evidence["confounder"],
                                evidence["representative_box"],
                                True
                            )
                        )

                feedback = {
                    "negative_text": text_result,
                    "negative_exemplar": exemplar_result
                }

                negative_text = text_result["count"]

                negative_exemplar = exemplar_result["count"]

                assert calls[0] > 0

            finally:

                handle.remove()

        routed = self.route(
            evidence,
            negative_text,
            negative_exemplar
        )

        return {
            "source": "ORIGINAL_LOC_V7",
            "query_id": row["query_id"],
            "image_sha256": row["image_sha256"],
            "evidence_origin": evidence_origin,
            "feedback": feedback,
            "negative_text_count": negative_text,
            "negative_exemplar_count": negative_exemplar,
            "routing": routed,
            "detector_forward_calls": calls[0],
            "wall_seconds": time.monotonic() - started,
            "scene_zero_certified": False,
            "candidate_removal_authorized": False,
            "gt_used": False
        }
