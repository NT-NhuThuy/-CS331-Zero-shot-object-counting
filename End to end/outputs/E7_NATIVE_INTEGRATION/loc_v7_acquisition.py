import os
import ast
import json
import time
import hashlib
import inspect

from pathlib import Path
from PIL import Image

from loc_v7_provider import OriginalV7Provider


def sha(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_original_acquisition(root):

    source_path = (
        Path(root)
        / "outputs/E2A_LOC_V7_FSC1301"
        / "run_full_v7.py"
    )

    source = source_path.read_text()

    tree = ast.parse(source)

    matches = []

    for node in ast.walk(tree):

        if not isinstance(node, ast.For):
            continue

        target = ast.unparse(node.target)
        iterator = ast.unparse(node.iter)

        if (
            target == "(index, row)"
            and iterator == "enumerate(pending, 1)"
        ):

            segment = ast.get_source_segment(
                source, node
            )

            if (
                "qwen_verify_sheet" in segment
                and "qwen_route_evidence" in segment
                and "qwen_discover_confounder" in segment
            ):
                matches.append(node)

    assert len(matches) == 1, (
        "Original V7 acquisition loop ambiguous",
        len(matches)
    )

    original_loop = matches[0]

    body = []
    found_result = False

    # Preserve the original per-query implementation.
    # Stop after constructing the result dictionary,
    # before historical file writes and progress prints.
    for stmt in original_loop.body:

        body.append(stmt)

        if isinstance(stmt, ast.Assign):

            names = [
                x.id
                for x in stmt.targets
                if isinstance(x, ast.Name)
            ]

            if "result" in names:

                found_result = True

                break

    assert found_result

    body.append(
        ast.Return(
            value=ast.Name(
                id="result",
                ctx=ast.Load()
            )
        )
    )

    module = ast.parse(
        "def acquire_one(row, ns, images):\n"
        "    pass\n"
    )

    module.body[0].body = body

    ast.fix_missing_locations(module)

    namespace = {
        "json": json,
        "time": time,
        "Image": Image
    }

    exec(
        compile(
            module,
            str(source_path),
            "exec"
        ),
        namespace
    )

    function = namespace["acquire_one"]

    print("ORIGINAL ACQUISITION EXTRACTED")
    print("SOURCE SHA256:", sha(source_path))

    return function, sha(source_path)


class LiveV7Acquisition:

    def __init__(self, original_provider):

        assert isinstance(
            original_provider,
            OriginalV7Provider
        )

        self.original = original_provider

        (
            self.acquire_one,
            self.source_sha256
        ) = load_original_acquisition(
            original_provider.root
        )

        self.verifier = None

    def bind_verifier(self, verifier):

        from qwen_vl_utils import (
            process_vision_info
        )

        self.verifier = verifier

        self.original.ns.update(
            qwen_processor=verifier.processor,
            qwen_model=verifier.model,
            process_vision_info=process_vision_info
        )

        print("ORIGINAL V7 LIVE QWEN BOUND")

    def acquire(self, row, *, max_qwen_calls):

        assert self.verifier is not None

        assert row["query_id"].startswith("FSCQ_")

        assert len(row["candidates"]) == (
            row["baseline_count"]
        )

        image = (
            self.original.images
            / row["image_path"]
        ).resolve()

        assert image.is_relative_to(
            self.original.images
        )

        assert sha(image) == row["image_sha256"]

        selected = sorted(
            row["candidates"],
            key=lambda c: (
                -float(c["confidence"]),
                c["candidate_id"]
            )
        )[:80]

        n = len(selected)

        # Original macro-action:
        # contact sheets + optional discovery + router.
        upper_bound = (
            (n + 11) // 12 + 2
            if n else 0
        )

        if upper_bound > max_qwen_calls:
            raise RuntimeError(
                "Insufficient budget for original V7 "
                f"macro-action: need <= {upper_bound}, "
                f"available={max_qwen_calls}"
            )

        started = time.monotonic()

        result = self.acquire_one(
            row,
            self.original.ns,
            self.original.images
        )

        assert result["gt_used"] is False

        assert result["query_id"] == row["query_id"]

        assert result["baseline_count"] == (
            row["baseline_count"]
        )

        assert result["qwen_calls"] <= upper_bound

        original_candidates = {
            c["candidate_id"]: c
            for c in row["candidates"]
        }

        assert len(original_candidates) == len(
            row["candidates"]
        )

        verified = result["verified"]

        assert len(verified) == n

        assert [
            r["candidate_id"] for r in verified
        ] == [
            r["candidate_id"] for r in selected
        ]

        records = []

        for r in verified:

            cid = r["candidate_id"]

            assert json.loads(r["box_json"]) == (
                original_candidates[cid]["box_xyxy"]
            )

            assert r["verdict"] in {"YES", "NO"}

            # Original V7 conservatively keeps boxes
            # on parse failure.
            # UNICOUNT must not treat that as positive
            # verified evidence.
            graph_verdict = (
                "UNKNOWN"
                if r["parse_fallback"]
                else r["verdict"]
            )

            records.append({
                "candidate_id": cid,
                "source": "LOC_V7_CONTACT_SHEET",
                "original_verdict": r["verdict"],
                "graph_verdict": graph_verdict,
                "parse_fallback": r["parse_fallback"],
                "scope": "CONTACT_SHEET_VERIFICATION",
                "op_mapping_authorized": False
            })

        return {
            "source": "ORIGINAL_LOC_V7_ACQUISITION",
            "query_id": row["query_id"],
            "image_sha256": row["image_sha256"],
            "source_sha256": self.source_sha256,
            "original_evidence": result,
            "candidate_observations": records,
            "qwen_calls_reported": result["qwen_calls"],
            "qwen_call_upper_bound": upper_bound,
            "wall_seconds": time.monotonic() - started,
            "scene_zero_certified": False,
            "candidate_removal_authorized": False,
            "gt_used": False
        }
