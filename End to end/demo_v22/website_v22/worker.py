# RESUME_V2
import os
import sys
import json
import time
import signal
import hashlib
import subprocess
from pathlib import Path

WEB = Path(__file__).resolve().parent
NEW = WEB.parent

KEYS = ("baseline", "unicount_v2", "thu", "loc", "thuy")


def load(p):
    return json.loads(Path(p).read_text())


def save(p, data):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    os.replace(tmp, p)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(count, seconds, **extra):
    assert type(count) is int and count >= 0
    return {
        "status": "COMPLETE",
        "count": count,
        "runtime_seconds": float(seconds),
        "boxes_xyxy_original": None,
        **extra
    }


def terminate_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        pass

    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

    proc.wait()


def execute(cmd, log, limit, fds):
    started = time.monotonic()

    with log.open("xb") as stream:
        proc = subprocess.Popen(
            cmd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=fds
        )

        try:
            rc = proc.wait(timeout=limit)
        except BaseException:
            terminate_group(proc)
            raise

        if rc != 0:
            terminate_group(proc)
            raise RuntimeError(
                f"Method failed: exit={rc}, log={log.name}"
            )

    return time.monotonic() - started


def main():
    folder = Path(sys.argv[1]).resolve()
    fds = tuple(int(x) for x in sys.argv[2:])

    assert folder.parent == WEB / "jobs"

    meta = load(folder / "job.json")
    image = folder / "input.png"
    digest = meta["image_sha256"]
    query = meta["query"]
    rid = folder.name

    results = meta["results"]

    def update():
        save(folder / "job.json", meta)

    def running(keys, stage):
        meta["stage"] = stage
        for k in keys:
            results[k]["status"] = "RUNNING"
        update()

    active = ()

    try:
        assert sha(image) == digest

        active = ("baseline", "unicount_v2", "thu")
        if not (os.environ.get("UNICOUNT_RESUME_RID") == rid):
            running(active, "GROUP_A")

        log = folder / "group_a.log"

        if os.environ.get("UNICOUNT_RESUME_RID") == rid:
            assert all(results[k]["status"] == "COMPLETE" for k in active)
            wall = meta["group_a_wall_seconds"]
            print("RESUME: existing Group A", flush=True)
        else:
            wall = execute(['bash', str(NEW / 'run_group_a_web.sh'), str(image), query, digest], log, 6600, fds)

        paths = [
            x.removeprefix("EVIDENCE DIRECTORY: ").strip()
            for x in log.read_text().splitlines()
            if x.startswith("EVIDENCE DIRECTORY: ")
        ]

        assert len(paths) == 1

        evidence = Path(paths[0]).resolve()
        assert evidence.parent == NEW / "runs"

        data = load(evidence / "group_a_result.json")

        assert data["status"] == "COMPLETED_LIVE"
        assert data["image_sha256"] == digest
        assert data["query"] == query
        assert data["gt_used"] is False
        assert data["shared_fresh_baseline"] is True

        counts = data["counts"]

        results["baseline"] = record(
            counts["countgd_baseline"],
            data["baseline_seconds"]
        )

        results["unicount_v2"] = record(
            counts["unicount_v2"],
            data["unicount_completed_stage_seconds"],
            route=data["unicount_route"]
        )

        results["thu"] = record(
            counts["thu"],
            data["baseline_seconds"] + data["c1_seconds"],
            shared_baseline=True,
            additional_cpu_seconds=data["c1_seconds"]
        )

        meta["group_a_wall_seconds"] = wall
        meta["group_a_evidence"] = str(evidence)

        update()

        for method in ("loc", "thuy"):

            active = (method,)
            running(active, method.upper())

            work = folder / method

            # AUTO_RETRY_V2
            cmd = ['bash', str(WEB / 'run_member_web.sh'), method, '--image', str(image), '--query', query, '--sha', digest, '--request-id', rid, '--work', str(work)]
            log = folder / f"{method}.log"
            deadline = time.monotonic() + 900
            
            while True:
                try:
                    wall = execute(cmd, log, 5400, fds)
                    break
                except RuntimeError as exc:
                    blocked = (
                        "exit=2," in str(exc)
                        and log.is_file()
                        and "BLOCKED_RESOURCE" in log.read_text().splitlines()
                        and not work.exists()
                    )
            
                    if not blocked:
                        raise
            
                    if deadline - time.monotonic() < 30:
                        raise RuntimeError("GPU waiting limit reached")
            
                    log.rename(folder / f"{method}.blocked.{time.time_ns()}.log")
            
                    results[method]["status"] = "WAITING_GPU"
                    meta["stage"] = method.upper() + "_WAITING_GPU"
                    update()
            
                    print("WAITING_GPU:", method, "| retry in 30s", flush=True)
            
                    time.sleep(30)
                    running(active, method.upper())

            data = load(work / "response.json")

            assert data["status"] == "COMPLETE"
            assert data["method"] == method
            assert data["request_id"] == rid
            assert data["image_sha256"] == digest
            assert data["query"] == query

            if method == "loc":
                assert data["gpu_only_verified"] is True
                assert data["effective_policy"] == "resident"

            results[method] = record(
                data["count"],
                wall,
                startup_seconds=data["startup_seconds"],
                inference_seconds=data["inference_seconds"],
                evidence=data["evidence"]
            )

            update()

        assert all(
            r["status"] == "COMPLETE"
            for r in results.values()
        )

        meta["status"] = "COMPLETE"
        meta["stage"] = "FINISHED"

    except Exception as exc:

        for k in active:
            if results[k]["status"] == "RUNNING":
                results[k]["status"] = "FAILED"

        for r in results.values():
            if r["status"] == "WAITING":
                r["status"] = "SKIPPED"

        meta["error"] = str(exc)

        meta["status"] = (
            "PARTIAL" if any(
                r["status"] == "COMPLETE"
                for r in results.values()
            ) else "FAILED"
        )

        print("WORKER ERROR:", repr(exc), flush=True)

    finally:
        meta["finished_at"] = time.time()
        update()

        print(
            "WEB JOB END:", rid, meta["status"],
            flush=True
        )


if __name__ == "__main__":
    main()
