"""E8.4 generalized staged UNICOUNT V2 runtime."""

import os
import sys
import json
import time
import fcntl
import argparse
import tempfile
import subprocess

from pathlib import Path
from types import SimpleNamespace

import live_runtime_v2 as rt

HERE = rt.HERE
E7 = rt.E7
ROOT = rt.ROOT

STAGES = [
    "baseline",
    "acquire",
    "feedback",
    "gate",
    "thu",
    "native"
]


def receipt_path(session, stage):

    return session / (stage + ".receipt.json")


def read_stage(session, stage):

    p = receipt_path(session, stage)

    obj = rt.load(p)

    assert obj["stage"] == stage

    assert obj["gt_used"] is False

    assert obj["request_sha256"] == rt.sha(
        session / "request.json"
    )

    for name, digest in obj["parents"].items():

        assert rt.sha(
            receipt_path(session, name)
        ) == digest

    if stage == "baseline":

        assert rt.sha(
            session / "decoder_features.npz"
        ) == obj["data"]["decoder_sha256"]

    return obj["data"]


def save_stage(session, stage, data, seconds):

    assert data["gt_used"] is False

    parents = {}

    for name in STAGES[:STAGES.index(stage)]:

        p = receipt_path(session, name)

        assert p.is_file()

        parents[name] = rt.sha(p)

    obj = {
        "stage": stage,
        "request_sha256": rt.sha(
            session / "request.json"
        ),
        "parents": parents,
        "wall_seconds": seconds,
        "data": data,
        "gt_used": False
    }

    dest = receipt_path(session, stage)

    assert not dest.exists()

    fd, tmp = tempfile.mkstemp(
        dir=session,
        prefix=stage + "_"
    )

    with os.fdopen(fd, "w") as f:

        json.dump(
            obj, f,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        )

    os.replace(tmp, dest)


def request(session):

    req = rt.load(session / "request.json")

    path = Path(req["image_path"]).resolve()

    assert path.is_relative_to(
        session / "images"
    )

    assert rt.sha(path) == req["image_sha256"]

    os.environ["FSC_IMAGES"] = str(
        session / "images"
    )

    return req


def baseline_stage(session, req):

    import numpy as np
    import torch

    from countlab.integrations.t10_candidate_bridge import (
        project_candidate
    )

    detector = rt.init_detector()

    raw, (hs, raw2), detector_run = (
        rt.capture_baseline(
            detector,
            Path(req["image_path"]),
            req["query_text"],
            req["image_id"]
        )
    )

    candidates = [
        project_candidate(c)
        for c in raw
    ]

    # Store only the original tensors needed by C1.
    # NPZ avoids arbitrary pickle execution.

    p = session / "decoder_features.npz"
    tmp = session / "decoder_features.tmp.npz"

    np.savez_compressed(
        tmp,
        hs=np.asarray(hs),
        boxes_cxcywh_normalized=np.asarray(
            raw2["boxes_cxcywh_normalized"]
        ),
        token_probabilities=np.asarray(
            raw2["token_probabilities"]
        ),
        input_ids=np.asarray(
            raw2["input_ids"]
        )
    )

    os.replace(tmp, p)

    n = len(candidates)

    assert n == detector_run["output_candidates"]

    return {
        "count": n,
        "candidates": candidates,
        "raw_candidates": raw,
        "detector_run": detector_run,
        "detector_protocol_sha256":
            detector.config["protocol_sha256"],
        "decoder_sha256": rt.sha(p),
        "peak_allocated_gib":
            torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib":
            torch.cuda.max_memory_reserved() / 2**30,
        "gt_used": False
    }


def row_from_base(req, base):

    return {
        **req,
        "baseline_count": base["count"],
        "candidates": base["candidates"]
    }


def load_loc_qwen():

    from countlab.integrations.qwen_unary import (
        QwenRegionUnary
    )

    return QwenRegionUnary(
        revision=os.environ["QWEN_REVISION"]
    )


def acquire_stage(session, req):

    import torch

    from loc_v7_provider import OriginalV7Provider
    from loc_v7_acquisition import LiveV7Acquisition

    base = read_stage(session, "baseline")

    original = OriginalV7Provider(ROOT)

    acquisition = LiveV7Acquisition(original)

    acquisition.bind_verifier(
        load_loc_qwen()
    )

    result = acquisition.acquire(
        row_from_base(req, base),
        max_qwen_calls=9
    )

    assert result["gt_used"] is False

    assert result["query_id"] == req["query_id"]

    assert result["image_sha256"] == (
        req["image_sha256"]
    )

    result["peak_allocated_gib"] = (
        torch.cuda.max_memory_allocated() / 2**30
    )

    result["peak_reserved_gib"] = (
        torch.cuda.max_memory_reserved() / 2**30
    )

    return result


def feedback_stage(session, req):

    from PIL import Image

    from loc_v7_provider import OriginalV7Provider
    from loc_v75_provider import OriginalV75Provider

    base = read_stage(session, "baseline")

    acquisition = read_stage(session, "acquire")

    n = base["count"]

    ev = acquisition["original_evidence"]

    assert ev["baseline_count"] == n

    original = OriginalV7Provider(ROOT)

    v75 = OriginalV75Provider(ROOT)

    eligible = n <= v75.ns[
        "TRIGGER_BASELINE_MAX"
    ]

    detector = None

    if ev["decision"] == "USE" or eligible:

        detector = rt.init_detector()

    if ev["decision"] == "USE":

        original.bind_detector(detector)

    feedback = original.execute_feedback(
        row_from_base(req, base),
        ev,
        evidence_origin="E8_GENERALIZED_FRESH_V7"
    )

    assert feedback["gt_used"] is False

    assert feedback["candidate_removal_authorized"] is False

    boxes = {
        "grid4": [],
        "grid8": [],
        "grid12": []
    }

    tile_calls = 0
    tile_forwards = 0

    if eligible:

        with Image.open(req["image_path"]) as im:

            image = im.convert("RGB")

        with tempfile.TemporaryDirectory(
            prefix="v75_",
            dir=session
        ) as td:

            tile_path = Path(td) / "tile.png"

            def callback(
                crop, target, exemplar,
                positive, negative, threshold, other
            ):

                nonlocal tile_calls
                nonlocal tile_forwards

                assert exemplar["image"] is crop
                assert exemplar["points"] == []
                assert positive == negative == []
                assert threshold == v75.ns["COUNTGD_THRESH"]
                assert other is False

                tile_calls += 1

                crop.save(tile_path, format="PNG")

                cs = detector.infer(
                    tile_path,
                    target,
                    role="rescue",
                    view_id=f"tile_{tile_calls:06d}",
                    image_id=req["image_id"]
                )

                tile_forwards += (
                    detector.runs[-1]["detector_calls"]
                )

                if tile_calls % 16 == 0:

                    print(
                        "V75 TILES COMPLETED:",
                        tile_calls,
                        flush=True
                    )

                return (
                    [c["box_xyxy"] for c in cs],
                    [c["confidence"] for c in cs],
                    None
                )

            for grid in (4, 8):

                boxes[f"grid{grid}"] = (
                    v75.count_tiled(
                        image,
                        req["query_text"],
                        grid,
                        callback
                    )
                )

                print(
                    "GRID", grid,
                    "COUNT", len(boxes[f"grid{grid}"]),
                    flush=True
                )

            if len(boxes["grid8"]) >= v75.ns["MIN_TILED"]:

                boxes["grid12"] = v75.count_tiled(
                    image,
                    req["query_text"],
                    12,
                    callback
                )

                print(
                    "GRID 12 COUNT:",
                    len(boxes["grid12"]),
                    flush=True
                )

    return {
        "feedback": feedback,
        "v75_eligible": eligible,
        "boxes": boxes,
        "tile_calls": tile_calls,
        "tile_detector_forwards": tile_forwards,
        "gt_used": False
    }


def gate_stage(session, req):

    from PIL import Image
    from loc_v75_provider import OriginalV75Provider

    base = read_stage(session, "baseline")

    acq = read_stage(session, "acquire")

    f = read_stage(session, "feedback")

    feedback = f["feedback"]

    n = base["count"]

    v7_count = feedback["routing"]["count_proposal"]

    eligible = f["v75_eligible"]

    gate = None

    accepted = False
    standalone = n
    calls = 0

    if eligible:

        v75 = OriginalV75Provider(ROOT)

        boxes = f["boxes"]

        enough = (
            len(boxes["grid8"]) >= v75.ns["MIN_TILED"]
            and
            len(boxes["grid12"]) >= v75.ns["MIN_TILED"]
        )

        if enough:

            v75.bind_verifier(
                load_loc_qwen()
            )

            with Image.open(req["image_path"]) as im:

                image = im.convert("RGB")

            gate = v75.live_gate(
                image,
                req["query_text"],
                n,
                boxes
            )

        else:

            def forbidden(*args):

                raise RuntimeError(
                    "Unexpected Qwen call"
                )

            gate = v75.gate(
                n,
                boxes,
                full_presence=forbidden,
                local_confirmation=forbidden
            )

        assert gate["gt_used"] is False

        accepted = gate["rescue_accepted"]

        standalone = gate["v75rep_count"]

        calls = gate["qwen_logical_calls"]

        assert type(accepted) is bool

        assert type(standalone) is int

        assert standalone >= n

        assert accepted or standalone == n

    combined = standalone if accepted else v7_count

    print("BASELINE:", n, flush=True)
    print("V7 COUNT:", v7_count, flush=True)
    print("V75 ELIGIBLE:", eligible, flush=True)
    print("V75 ACCEPTED:", accepted, flush=True)
    print("LOC COMBINED:", combined, flush=True)

    return {
        "count": combined,
        "v7": {
            "count": v7_count,
            "route": feedback["routing"]["route"],
            "reason": feedback["routing"]["reason"],
            "acquisition": acq,
            "feedback": feedback,
            "gt_used": False
        },
        "v75": {
            "eligible": eligible,
            "accepted": accepted,
            "standalone_count": standalone,
            "combined_count": combined,
            "live_macro_executed": eligible,
            "qwen_logical_calls": calls,
            "gate": gate,
            "gt_used": False
        },
        "tile_calls": f["tile_calls"],
        "tile_detector_forwards":
            f["tile_detector_forwards"],
        "gt_used": False
    }


def thu_stage(session, req):

    import numpy as np

    from c1_live import C1Features

    base = read_stage(session, "baseline")

    loc = read_stage(session, "gate")

    assert loc["count"] == base["count"]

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

    c1 = C1Features()

    features = c1.compute(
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

    joint = rt.JointStage()

    result = joint.compute(
        features,
        base["raw_candidates"]
    )

    result["features"] = features

    return result


def native_stage(session, req):

    # Existing modules expect argv[1] = session.
    assert Path(sys.argv[1]).resolve() == session

    import live_low_vram_native_v4_fixed as v4

    old = v4.old

    base = read_stage(session, "baseline")

    loc = read_stage(session, "gate")

    thu = read_stage(session, "thu")

    assert loc["count"] == base["count"]

    # Reuse the successful CPU-offload worker.
    # Do not reuse the old elephant-specific cache.

    v4.v3.prepare_worker = v4.prepare_worker

    old.gated_run = v4.v3.direct_run

    runtime = old.LowVRAMNativeSession(session)

    try:

        result = runtime.run(
            req,
            base,
            loc,
            thu
        )

    finally:

        runtime.close()

    assert result["gt_used"] is False

    assert result["native_calls"] <= 4

    assert result["recovery_views"] <= 1

    result["worker_records"] = old.worker_records

    result["execution_profile"] = (
        "E8_CPU_OFFLOAD_V4_FIXED"
    )

    return result


def execute_stage(session, stage):

    rt.check_sources()

    req = request(session)

    functions = {
        "baseline": baseline_stage,
        "acquire": acquire_stage,
        "feedback": feedback_stage,
        "gate": gate_stage,
        "thu": thu_stage,
        "native": native_stage
    }

    assert not receipt_path(
        session, stage
    ).exists()

    started = time.monotonic()

    data = functions[stage](session, req)

    seconds = time.monotonic() - started

    save_stage(
        session,
        stage,
        data,
        seconds
    )

    print(
        "E8.4 STAGE PASS:",
        stage,
        "| seconds:", round(seconds, 3),
        flush=True
    )


def needs_gpu(session, stage):

    if stage in {"baseline", "acquire"}:

        return True

    if stage == "feedback":

        base = read_stage(session, "baseline")

        a = read_stage(session, "acquire")

        return (
            a["original_evidence"]["decision"] == "USE"
            or base["count"] <= 3
        )

    if stage == "gate":

        f = read_stage(session, "feedback")

        return (
            f["v75_eligible"]
            and len(f["boxes"]["grid8"]) >= 6
            and len(f["boxes"]["grid12"]) >= 6
        )

    # Native manages its own GPU lock.
    return False


def run_stage(session, stage, run_fd):

    if receipt_path(session, stage).exists():

        read_stage(session, stage)

        print(
            "RESUME: VERIFIED COMPLETED STAGE",
            stage,
            flush=True
        )

        return

    cmd = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        str(session),
        stage
    ]

    print(
        "\n=== RUN STAGE:", stage, "===",
        flush=True
    )

    env = os.environ.copy()

    if stage == "thu":

        env["CUDA_VISIBLE_DEVICES"] = ""

    if needs_gpu(session, stage):

        lock_path = Path(
            os.environ["WORK"]
        ) / "native_smoke.lock"

        with lock_path.open("a") as lock:

            print(
                "WAITING FOR UNICOUNT GPU LOCK",
                flush=True
            )

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX
            )

            subprocess.run(
                cmd,
                env=env,
                check=True,
                pass_fds=(
                    run_fd,
                    lock.fileno()
                )
            )

    else:

        subprocess.run(
            cmd,
            env=env,
            check=True,
            pass_fds=(run_fd,)
        )

    read_stage(session, stage)


def finish(session):

    from adaptive_pipeline import run_query

    req = request(session)

    base = read_stage(session, "baseline")

    loc = read_stage(session, "gate")

    early = loc["count"] != base["count"]

    thu = None
    native = None

    if not early:

        thu = read_stage(session, "thu")

        native = read_stage(session, "native")

    def get_thu(*args):

        assert thu is not None

        return thu

    def get_native(*args):

        assert native is not None

        return native

    result = run_query(
        req,
        baseline_provider=lambda *_: base,
        loc_provider=lambda *_: loc,
        thu_provider=get_thu,
        native_provider=get_native
    )

    result["receipt_lookup_seconds"] = (
        result.pop("wall_seconds")
    )

    result.pop("stage_seconds")

    stage_times = {}

    for stage in STAGES:

        p = receipt_path(session, stage)

        if p.exists():

            stage_times[stage] = (
                rt.load(p)["wall_seconds"]
            )

    result.update({
        "status": "E8_GENERALIZED_COMPLETE",
        "query_id": req["query_id"],
        "query_text": req["query_text"],
        "image_sha256": req["image_sha256"],
        "final_unicount_count": result["count"],
        "v7_count": loc["v7"]["count"],
        "v75": loc["v75"],
        "v75_tile_calls": loc["tile_calls"],
        "v75_detector_forwards":
            loc["tile_detector_forwards"],
        "early_exit": early,
        "thu_executed": not early,
        "stage_wall_seconds": stage_times,
        "completed_stage_seconds":
            sum(stage_times.values()),
        "full_pipeline_complete": True,
        "independent_benchmark": False,
        "gt_used": False
    })

    path = session / "final_result.json"

    rt.save(path, result)

    print(json.dumps(
        result,
        indent=2,
        ensure_ascii=False
    ), flush=True)

    print(
        "\nE8.4 GENERALIZED LIVE PASS",
        flush=True
    )

    print("OUTPUT:", session, flush=True)


def create_session(args):

    sessions = HERE / "generalized_sessions"

    sessions.mkdir(exist_ok=True)

    session = Path(
        tempfile.mkdtemp(
            prefix="e84_",
            dir=sessions
        )
    ).resolve()

    input_args = SimpleNamespace(
        smoke=bool(args.case),
        image=args.image,
        query=args.query
    )

    rt.make_requests(input_args, session)

    requests = rt.load(
        session / "requests.json"
    )

    if args.case:

        requests = [
            r for r in requests
            if r["query_text"].strip().lower()
            == args.case.lower()
        ]

    assert len(requests) == 1, (
        "Requested smoke query not uniquely found"
    )

    rt.save(
        session / "request.json",
        requests[0]
    )

    return session


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--image")
    parser.add_argument("--query")

    parser.add_argument(
        "--case",
        choices=[
            "potatoes",
            "keyboard keys"
        ]
    )

    parser.add_argument("--resume")

    args = parser.parse_args()

    modes = sum([
        bool(args.case),
        bool(args.resume),
        bool(args.image and args.query)
    ])

    assert modes == 1

    assert bool(args.image) == bool(args.query)

    rt.check_sources()

    if args.resume:

        session = Path(args.resume).resolve()

        assert session.is_relative_to(
            HERE / "generalized_sessions"
        )

        assert session.is_dir()

    else:

        session = create_session(args)

    print("SESSION:", session, flush=True)

    with (session / "run.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        request(session)

        final_path = session / "final_result.json"

        if final_path.exists():

            print(
                "FINAL RESULT ALREADY EXISTS",
                flush=True
            )

            print(
                json.dumps(
                    rt.load(final_path),
                    indent=2
                )
            )

            return

        for stage in (
            "baseline",
            "acquire",
            "feedback",
            "gate"
        ):

            run_stage(
                session,
                stage,
                lock.fileno()
            )

        base = read_stage(session, "baseline")

        loc = read_stage(session, "gate")

        if loc["count"] != base["count"]:

            print(
                "EARLY EXIT: SKIP THU AND NATIVE",
                flush=True
            )

        else:

            for stage in ("thu", "native"):

                run_stage(
                    session,
                    stage,
                    lock.fileno()
                )

        finish(session)


if __name__ == "__main__":

    if (
        len(sys.argv) == 3
        and sys.argv[2] in STAGES
        and not sys.argv[1].startswith("--")
    ):

        execute_stage(
            Path(sys.argv[1]).resolve(),
            sys.argv[2]
        )

    else:

        main()
