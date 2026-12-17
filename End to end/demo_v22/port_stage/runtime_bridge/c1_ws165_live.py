import argparse
import fcntl
import math
import os
import subprocess
import sys
import time

from pathlib import Path
from types import SimpleNamespace

import unicount_ws165_live as bridge

g = bridge.g
rt = bridge.rt


def compute_c1(session, output):

    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""

    import numpy as np
    from c1_live import C1Features

    rt.check_sources()

    req = g.request(session)
    base = g.read_stage(session, "baseline")

    started = time.monotonic()

    with np.load(
        session / "decoder_features.npz",
        allow_pickle=False
    ) as z:

        hs = z["hs"]

        raw2 = {
            k: z[k]
            for k in (
                "boxes_cxcywh_normalized",
                "token_probabilities",
                "input_ids"
            )
        }

    print("===== C1 A3 / V4 FEATURES =====", flush=True)

    features = C1Features().compute(
        Path(req["image_path"]),
        req["query_text"],
        base["raw_candidates"],
        hs,
        raw2
    )

    features["detector_protocol_sha256"] = (
        base["detector_protocol_sha256"]
    )

    features["second_stage_raw_sha256"] = (
        base["detector_run"]["second_stage_raw_sha256"]
    )

    print("===== C1 JOINT + CLIP =====", flush=True)

    joint = rt.JointStage().compute(
        features,
        base["raw_candidates"]
    )

    assert joint["gt_used"] is False

    raw_count = float(joint["clip_count"])

    assert math.isfinite(raw_count)
    assert raw_count >= 0

    count = int(math.floor(raw_count + 0.5))

    result = {
        "schema": "C1_STANDALONE_LIVE_DEMO_V1",
        "query_id": req["query_id"],
        "query": req["query_text"],
        "image_sha256": req["image_sha256"],
        "count": count,
        "raw_count": raw_count,
        "baseline_count": base["count"],
        "joint_count": joint["joint_count"],
        "clip_count": joint["clip_count"],
        "clip_cosine": joint["clip_cosine"],
        "clip_threshold": joint["clip_threshold"],
        "joint_accepted": joint["joint_accepted"],
        "source_hashes": joint["source_hashes"],
        "final_boxes": None,
        "gt_used": False,
        "session": str(session),
        "baseline_seconds": rt.load(
            g.receipt_path(session, "baseline")
        )["wall_seconds"],
        "c1_seconds": time.monotonic() - started
    }

    rt.save(
        session / "c1_features.json",
        features
    )

    rt.save(output, result)

    print("BASELINE:", result["baseline_count"])
    print("JOINT:", result["joint_count"])
    print("CLIP COSINE:", result["clip_cosine"])
    print("CLIP THRESHOLD:", result["clip_threshold"])
    print("RAW COUNT:", raw_count)
    print("FINAL COUNT:", count)

    print("C1 FRESH INFERENCE PASS", flush=True)


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--image")
    p.add_argument("--query")
    p.add_argument("--output", required=True)
    p.add_argument("--cpu-session")

    args = p.parse_args()

    bridge.require_direct_gpu152()

    output = Path(args.output).resolve()

    assert not output.exists()

    if args.cpu_session:

        session = Path(args.cpu_session).resolve()

        assert session.is_relative_to(
            bridge.PRIVATE / "generalized_sessions"
        )

        compute_c1(session, output)

        return

    assert args.image and args.query

    rt.preflight()

    g.HERE = bridge.PRIVATE

    session = g.create_session(
        SimpleNamespace(
            case=None,
            image=str(Path(args.image).resolve()),
            query=args.query
        )
    )

    print("SESSION:", session, flush=True)

    with (session / "run.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        bridge.run_stage(
            session,
            "baseline",
            lock.fileno()
        )

        env = os.environ.copy()

        env["CUDA_VISIBLE_DEVICES"] = ""

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--cpu-session",
                str(session),
                "--output",
                str(output)
            ],
            env=env,
            check=True,
            pass_fds=(lock.fileno(),)
        )

    result = rt.load(output)

    assert result["image_sha256"] == bridge.sha(args.image)
    assert result["query"] == args.query
    assert result["gt_used"] is False

    print("C1 STANDALONE LIVE PASS", flush=True)
    print("OUTPUT:", output, flush=True)


if __name__ == "__main__":
    main()
