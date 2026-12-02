"""Low-VRAM staged native execution with frozen V2 policy."""

import os
import sys
import json
import time
import fcntl
import subprocess

from pathlib import Path
from types import SimpleNamespace
from collections import Counter

import live_runtime_v2 as rt

import native_t10_adapter as adapter
import e7_integrated_executor as integration

from adaptive_pipeline import run_query


SESSION = Path(sys.argv[1]).resolve()

WORK = Path(os.environ["WORK"])

MIN_FREE_MIB = 12288

CHECK_INTERVAL = 30

gpu_wait_seconds = 0.0
worker_seconds = 0.0

worker_records = []


def free_mib():

    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "-i", "0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits"
        ],
        text=True
    )

    return int(raw.strip())


def gated_run(args, *, check):

    global gpu_wait_seconds
    global worker_seconds

    assert check is True

    worker = Path(args[2]).name

    assert worker in {
        "native_action_worker.py",
        "live_recovery_worker.py"
    }

    stage = (
        args[3]
        if worker == "native_action_worker.py"
        else "recovery"
    )

    print(
        "\n=== GPU STAGE:", stage, "===",
        flush=True
    )

    print(
        "Required free MiB:", MIN_FREE_MIB,
        flush=True
    )

    wait_started = time.monotonic()

    lock_path = WORK / "native_smoke.lock"

    with lock_path.open("a") as lock:

        while True:

            free = free_mib()

            print(
                time.strftime("[%Y-%m-%d %H:%M:%S]"),
                "Free VRAM:",
                free,
                "MiB",
                flush=True
            )

            if free >= MIN_FREE_MIB:

                acquired = False

                try:

                    fcntl.flock(
                        lock.fileno(),
                        fcntl.LOCK_EX | fcntl.LOCK_NB
                    )

                    acquired = True

                except BlockingIOError:

                    pass

                if acquired:

                    if free_mib() >= MIN_FREE_MIB:

                        break

                    fcntl.flock(
                        lock.fileno(),
                        fcntl.LOCK_UN
                    )

            print(
                "Waiting for available GPU...",
                flush=True
            )

            time.sleep(CHECK_INTERVAL)

        waited = time.monotonic() - wait_started

        gpu_wait_seconds += waited

        print(
            "GPU READY:",
            free_mib(),
            "MiB",
            flush=True
        )

        started = time.monotonic()

        try:

            result = subprocess.run(
                args,
                check=True,
                pass_fds=(lock.fileno(),)
            )

            elapsed = time.monotonic() - started

            worker_seconds += elapsed

            worker_records.append({
                "worker": worker,
                "stage": stage,
                "wait_seconds": waited,
                "execution_seconds": elapsed,
                "return_code": result.returncode
            })

        finally:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_UN
            )

    print(
        "GPU STAGE COMPLETE:",
        stage,
        flush=True
    )

    return result


class LowVRAMNativeSession(rt.NativeSession):

    def __init__(self, session):

        super().__init__(session)

        self.installed = False

    def start(self):

        if self.installed:
            return

        # Retain original native backend and recovery.
        # Only replace subprocess scheduling.

        self.original_adapter_subprocess = (
            adapter.subprocess
        )

        self.original_integration_subprocess = (
            integration.subprocess
        )

        adapter.subprocess = SimpleNamespace(
            run=gated_run
        )

        integration.subprocess = SimpleNamespace(
            run=gated_run
        )

        self.installed = True

        print(
            "LOW VRAM NATIVE BACKEND INSTALLED",
            flush=True
        )

    def close(self):

        if not self.installed:
            return

        adapter.subprocess = (
            self.original_adapter_subprocess
        )

        integration.subprocess = (
            self.original_integration_subprocess
        )

        self.installed = False


def main():

    print(
        "=== E8 LOW VRAM NATIVE ===",
        flush=True
    )

    rt.check_sources()

    baseline_path = (
        SESSION / "baseline_evidence.json"
    )

    acquisition_path = (
        SESSION / "live_v7_acquisition.json"
    )

    feedback_path = (
        SESSION / "live_v7_feedback.json"
    )

    final_path = (
        SESSION / "final_unicount_v2.json"
    )

    if final_path.exists():

        print(
            "FINAL RESULT ALREADY EXISTS",
            flush=True
        )

        print(
            json.dumps(
                rt.load(final_path),
                indent=2
            ),
            flush=True
        )

        return

    b = rt.load(baseline_path)
    a = rt.load(acquisition_path)
    f = rt.load(feedback_path)

    feedback = f["feedback"]
    summary = f["summary"]

    req = b["request"]

    qid = req["query_id"]
    digest = req["image_sha256"]

    assert b["gt_used"] is False
    assert a["gt_used"] is False
    assert feedback["gt_used"] is False
    assert summary["gt_used"] is False

    assert a["query_id"] == qid
    assert feedback["query_id"] == qid
    assert summary["query_id"] == qid

    assert a["image_sha256"] == digest
    assert feedback["image_sha256"] == digest

    assert rt.sha(req["image_path"]) == digest

    assert a["baseline_evidence_sha256"] == (
        rt.sha(baseline_path)
    )

    assert summary["acquisition_sha256"] == (
        rt.sha(acquisition_path)
    )

    n = len(b["candidates"])

    assert n == summary["baseline"]

    assert n == b["detector_run"][
        "output_candidates"
    ]

    assert n == a["original_evidence"][
        "baseline_count"
    ]

    ids = {
        c["candidate_id"]
        for c in b["candidates"]
    }

    assert len(ids) == n

    assert set(
        b["features"]["per_candidate"]
    ) == ids

    assert b["features"][
        "second_stage_raw_sha256"
    ] == b["detector_run"][
        "second_stage_raw_sha256"
    ]

    assert all(
        c["candidate_id"] in ids
        for c in a["candidate_observations"]
    )

    # This smoke query is not eligible for V75.

    assert n > 3

    assert summary["v75_eligible"] is False

    count = summary["loc_count"]

    assert count == feedback["routing"][
        "count_proposal"
    ]

    assert count == n
    assert summary["native_required"] is True

    os.environ["FSC_IMAGES"] = str(
        SESSION / "images"
    )

    base = {
        "count": n,
        "candidates": b["candidates"],
        "detector_run": b["detector_run"],
        "gt_used": False
    }

    thu = {
        **b["thu"],
        "features": b["features"],
        "gt_used": False
    }

    loc = {
        "count": count,
        "v7": {
            "count": count,
            "route": feedback["routing"]["route"],
            "reason": feedback["routing"]["reason"],
            "acquisition": a,
            "feedback": feedback,
            "gt_used": False
        },
        "v75": {
            "eligible": False,
            "accepted": False,
            "standalone_count": n,
            "combined_count": count,
            "live_macro_executed": False,
            "gt_used": False
        },
        "gt_used": False
    }

    print(
        "FRESH EVIDENCE BINDING: PASS",
        flush=True
    )

    print("QUERY:", req["query_text"])
    print("BASELINE:", n)
    print("LOC:", count)
    print("THU JOINT:", thu["joint_count"])
    print("THU CLIP:", thu["clip_count"])

    runtime = LowVRAMNativeSession(SESSION)

    native_details = []

    def native_provider(request, b, l, u):

        result = runtime.run(
            request, b, l, u
        )

        native_details.append(result)

        return result

    started = time.monotonic()

    try:

        result = run_query(
            req,
            baseline_provider=lambda *_: base,
            loc_provider=lambda *_: loc,
            thu_provider=lambda *_: thu,
            native_provider=native_provider
        )

    finally:

        runtime.close()

    elapsed = time.monotonic() - started

    assert len(native_details) == 1

    native = native_details[0]

    assert native["gt_used"] is False

    assert native["native_calls"] <= 4

    assert native["recovery_views"] <= 1

    events = native["t11_run"][
        "observed_events"
    ]

    verdicts = Counter(
        e["op"] + ":" + (
            e.get("verdict")
            or e.get("relation")
            or "UNKNOWN"
        )
        for e in events
    )

    detail = {
        "query_id": qid,
        "native": native,
        "decision": result,
        "worker_records": worker_records,
        "gt_used": False
    }

    rt.save(
        SESSION / "live_native_detail.json",
        detail
    )

    final = {
        "status": "LOW_VRAM_UNICOUNT_V2_COMPLETE",
        "query_id": qid,
        "query": req["query_text"],
        "image_sha256": digest,

        "baseline_count": n,
        "loc_count": count,
        "thu_joint_count": thu["joint_count"],
        "thu_clip_count": thu["clip_count"],
        "thu_joint_accepted": thu["joint_accepted"],

        "native_count": native["count"],
        "native_dual_yes": native["dual_yes"],
        "native_calls": native["native_calls"],
        "native_verdicts": dict(verdicts),
        "recovery_views": native["recovery_views"],

        "loc_qwen_calls": a["qwen_calls_reported"],
        "loc_detector_forwards":
            feedback["detector_forward_calls"],

        "final_unicount_count": result["count"],
        "final_route": result["route"],
        "certification": result["certification"],

        "native_stage_wall_seconds": elapsed,
        "gpu_wait_seconds": gpu_wait_seconds,
        "worker_execution_seconds": worker_seconds,

        "runtime_mode":
            "STAGED_LOW_VRAM_SUBPROCESS",

        "full_pipeline_complete": True,
        "independent_benchmark": False,
        "gt_used": False
    }

    rt.save(final_path, final)

    print(
        "\n=== FINAL UNICOUNT V2 RESULT ===",
        flush=True
    )

    print(
        json.dumps(final, indent=2),
        flush=True
    )

    print(
        "\nE8 LOW VRAM UNICOUNT V2 PASS",
        flush=True
    )


if __name__ == "__main__":

    with (SESSION / "native_queue.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        main()
