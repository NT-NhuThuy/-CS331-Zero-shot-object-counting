import os
import json
import hashlib
from pathlib import Path

DEPLOY = Path(os.environ["DEMO_DEPLOY"]).resolve()

METHODS = ("unicount_v2", "thu", "loc", "thuy")


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def empty(status="WAITING"):
    return {
        "status": status,
        "count": None,
        "runtime_seconds": None,
        "boxes_xyxy_original": None
    }


def baseline_record(run):

    pending = empty("WAITING")

    try:
        log = run / "unicount_v2/runtime.log"

        sessions = [
            x.removeprefix("SESSION:").strip()
            for x in log.read_text().splitlines()
            if x.startswith("SESSION:")
        ]

        if len(sessions) != 1:
            return None, pending

        session = Path(sessions[0]).resolve()

        if not session.is_relative_to(
            DEPLOY / "runtime_bridge/generalized_sessions"
        ):
            return None, pending

        request_path = session / "request.json"

        receipt_path = session / "baseline.receipt.json"

        req = read_json(request_path)
        receipt = read_json(receipt_path)
        original = read_json(run / "request.json")

        if not req or not receipt or not original:
            return None, pending

        assert req["image_sha256"] == original["image_sha256"]
        assert req["query_text"] == original["query"]

        assert receipt["stage"] == "baseline"
        assert receipt["gt_used"] is False

        assert receipt["request_sha256"] == hashlib.sha256(
            request_path.read_bytes()
        ).hexdigest()

        data = receipt["data"]

        count = data["count"]

        assert type(count) is int and count >= 0
        assert data["gt_used"] is False
        assert data["detector_run"]["output_candidates"] == count

        return session, {
            "status": "COMPLETE",
            "count": count,
            "runtime_seconds": receipt["wall_seconds"],
            "boxes_xyxy_original": None,
            "artifact": str(receipt_path.relative_to(DEPLOY)),
            "gt_used": False
        }

    except (OSError, ValueError, KeyError, AssertionError):
        return None, pending


def snapshot(run):

    req = read_json(run / "request.json")

    if not req:
        return None

    methods = {}

    for name in METHODS:

        work = run / name

        result = read_json(work / "response.json")

        if result is None:
            result = read_json(work / "failure.json")

        if result is None:
            result = empty(
                "RUNNING" if work.exists() else "WAITING"
            )

        methods[name] = result

    return {
        "schema_version": "unicount.demo.compare.v1",
        "request_id": run.name,
        "query": req["query"],
        "image_sha256": req["image_sha256"],
        "baseline": baseline_record(run)[1],
        "methods": methods
    }
