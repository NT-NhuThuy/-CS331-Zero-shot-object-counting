import os
import sys
import json
import time
import fcntl
import hashlib
import shutil
import signal
import subprocess
from pathlib import Path

web = Path(__file__).resolve().parent
new = web.parent
rid = sys.argv[1]

assert rid == "9ceef1091557fa5ca84a3444ce442e0d"
assert os.uname().nodename == "pc-152-Precision-T7610"
assert os.getuid() == 1011
assert os.environ.get("UNICOUNT_DIRECT_GPU152") == "1"

job = web / "jobs" / rid
image = job / "input.png"

locks = []

for path in (
    new / "locks/website_comparison.lock",
    job / "worker.lock"
):
    f = path.open("a+")
    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    locks.append(f)

fds = tuple(f.fileno() for f in locks)

def load(p):
    return json.loads(p.read_text())

meta = load(job / "job.json")
assert meta.get("selected_method", "all") == "all", "Legacy resume supports compare-all only"
assert meta["status"] in ("FAILED", "PARTIAL")

digest = hashlib.sha256(image.read_bytes()).hexdigest()
query = meta["query"]

evidence = Path(
    (job / "recovered_group_a.path").read_text().strip()
).resolve()

assert evidence.parent == new / "runs"

a = load(evidence / "group_a_result.json")

assert a["schema"] == "unicount.gpu152.group_a.v1"
assert a["status"] == "COMPLETED_LIVE"
assert a["gt_used"] is False
assert a["shared_fresh_baseline"] is True
assert a["image_sha256"] == digest == meta["image_sha256"]
assert a["query"] == query

session = Path(a["session"]).resolve()

assert session.parent == (
    new / "port_stage/runtime_bridge/generalized_sessions"
)

final = load(session / "final_result.json")

assert final["status"] == "E8_GENERALIZED_COMPLETE"
assert final["full_pipeline_complete"] is True
assert final["gt_used"] is False
assert final["image_sha256"] == digest
assert final["query_text"] == query
assert final["final_unicount_count"] == a["counts"]["unicount_v2"]

def update():
    tmp = job / "job.recovered.tmp"
    tmp.write_text(json.dumps(meta, indent=2))
    os.replace(tmp, job / "job.json")

def record(count, seconds, **extra):
    assert type(count) is int and count >= 0
    return {
        "status": "COMPLETE",
        "count": count,
        "runtime_seconds": float(seconds),
        "boxes": None,
        **extra
    }

print("RECOVERED EVIDENCE VERIFIED", flush=True)

results = meta["results"]

results["baseline"] = record(
    a["counts"]["countgd_baseline"],
    a["baseline_seconds"]
)

results["unicount_v2"] = record(
    a["counts"]["unicount_v2"],
    a["unicount_completed_stage_seconds"],
    route=a["unicount_route"]
)

results["thu"] = record(
    a["counts"]["thu"],
    a["baseline_seconds"] + a["c1_seconds"],
    shared_baseline=True,
    additional_cpu_seconds=a["c1_seconds"]
)

for method in ("loc", "thuy"):
    if results[method]["status"] == "COMPLETE":
        old = load(Path(results[method]["resume_response"]))
        assert old["status"] == "COMPLETE"
        assert old["request_id"] == rid
        assert old["method"] == method
        assert old["image_sha256"] == digest
        assert old["query"] == query
        assert old["count"] == results[method]["count"]
    else:
        results[method] = {"status": "WAITING"}

shutil.copy2(
    job / "job.json",
    job / f"job.before_recovered.{time.time_ns()}.json"
)

meta["group_a_evidence"] = str(evidence)
meta["status"] = "RUNNING"
meta["stage"] = "GROUP_A_RECOVERED"
meta["resumed_at"] = time.time()
meta.pop("error", None)
meta.pop("finished_at", None)

update()

print("GROUP A RESTORED:", a["counts"], flush=True)

def run_member(method):

    deadline = time.monotonic() + 900

    while True:

        stamp = str(time.time_ns())
        work = job / f"{method}.resume.{stamp}"
        log = job / f"{method}.resume.{stamp}.log"

        meta["stage"] = method.upper()
        results[method] = {"status": "RUNNING"}
        update()

        cmd = [
            "bash", str(web / "run_member_web.sh"),
            method,
            "--image", str(image),
            "--query", query,
            "--sha", digest,
            "--request-id", rid,
            "--work", str(work)
        ]

        print("START:", method, flush=True)
        print("LOG:", log, flush=True)

        started = time.monotonic()

        with log.open("xb") as f:
            proc = subprocess.Popen(
                cmd,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                pass_fds=fds
            )

            try:
                rc = proc.wait(timeout=5400)
            except BaseException:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                        proc.wait()
                raise

        wall = time.monotonic() - started

        if rc == 0:
            break

        blocked = (
            rc == 2
            and "BLOCKED_RESOURCE" in log.read_text().splitlines()
            and not work.exists()
        )

        if not blocked:
            raise RuntimeError(f"{method} FAILED: {log}")

        remaining = deadline - time.monotonic()

        if remaining <= 0:
            raise RuntimeError(f"{method}: GPU WAIT LIMIT")

        results[method] = {"status": "WAITING_GPU"}
        meta["stage"] = method.upper() + "_WAITING_GPU"
        update()

        print("WAITING_GPU:", method, flush=True)

        time.sleep(min(30, remaining))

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
        data["count"], wall,
        startup_seconds=data.get("startup_seconds"),
        inference_seconds=data.get("inference_seconds"),
        evidence=data.get("evidence"),
        resume_response=str(work / "response.json")
    )

    update()

    print("COMPLETE:", method, data["count"], flush=True)

active = None

try:
    for method in ("loc", "thuy"):
        if results[method]["status"] == "COMPLETE":
            continue
        active = method
        run_member(method)

    assert all(
        results[k]["status"] == "COMPLETE"
        for k in ("baseline", "unicount_v2", "thu", "loc", "thuy")
    )

    meta["status"] = "COMPLETE"
    meta["stage"] = "FINISHED"
    print("WEBSITE LIVE 5/5 PASS", flush=True)

except BaseException as exc:

    if active and results[active]["status"] != "COMPLETE":
        results[active]["status"] = "FAILED"

    for k in ("loc", "thuy"):
        if results[k]["status"] == "WAITING":
            results[k]["status"] = "SKIPPED"

    meta["status"] = "PARTIAL"
    meta["error"] = str(exc)

    print("RESUME ERROR:", repr(exc), flush=True)
    raise

finally:
    meta["finished_at"] = time.time()
    update()
