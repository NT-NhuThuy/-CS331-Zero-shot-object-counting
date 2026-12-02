"""Stage-specific VRAM guards and exact encode resume."""

import os
import sys
import time
import json
import fcntl
import subprocess

from pathlib import Path

import live_low_vram_native as old

rt = old.rt

SESSION = old.SESSION
WORK = old.WORK
E7 = rt.E7
HERE = rt.HERE

# External gate includes 512 MiB CUDA overhead.
GATES = {
    "encode": 6656,
    "infer": 12288,
    "recovery": 6656
}

# Only reuse explicitly identified previous live attempts.
PREVIOUS_ENCODE_JOBS = [
    E7 / "native_action_runs/action_89pxpxch",
    E7 / "native_action_runs/action_fy7d24_k"
]


def write_variant(source, dest, before, after):

    text = source.read_text()

    assert text.count(before) == 1, (
        "Unexpected original worker source"
    )

    patched = text.replace(before, after, 1)

    compile(patched, str(dest), "exec")

    if dest.exists():

        assert dest.read_text() == patched

    else:

        with dest.open("x") as f:
            f.write(patched)

    print("WORKER VARIANT:", dest.name, flush=True)

    print("ORIGINAL SHA:", rt.sha(source), flush=True)
    print("VARIANT SHA:", rt.sha(dest), flush=True)


def prepare_workers():

    write_variant(
        E7 / "native_action_worker.py",
        HERE / "native_action_worker_low_vram.py",
        'assert free_gib >= 12, "VRAM gate failed"',
        (
            'minimum = 6.0 if stage == "encode" else 11.5\n'
            'print("STAGE VRAM GATE:", minimum, flush=True)\n'
            'if free_gib < minimum:\n'
            '    raise RuntimeError("E8_STAGE_VRAM_GATE")'
        )
    )

    write_variant(
        E7 / "live_recovery_worker.py",
        HERE / "live_recovery_worker_low_vram.py",
        'assert free / 1024**3 >= 12',
        (
            'if free / 1024**3 < 6:\n'
            '    raise RuntimeError("E8_STAGE_VRAM_GATE")'
        )
    )


def resume_encode(request_path):

    request = rt.load(request_path)

    expected = rt.sha(request_path)

    target = request_path.parent / "encodings.json"

    if target.exists():

        raise RuntimeError(
            "Unexpected existing encode output"
        )

    assert request["uses_gt"] is False

    assert rt.sha(request["image_path"]) == (
        request["image_sha256"]
    )

    expected_ids = [
        r["candidate_id"]
        for r in request["regions"]
    ]

    matches = []

    for job in PREVIOUS_ENCODE_JOBS:

        rp = job / "request.json"
        ep = job / "encodings.json"

        if not rp.is_file() or not ep.is_file():
            continue

        if rt.sha(rp) != expected:
            continue

        encoded = rt.load(ep)

        if encoded["request_sha256"] != expected:
            continue

        records = encoded["encodings"]

        if [
            r["candidate_id"] for r in records
        ] != expected_ids:
            continue

        if not all(
            r.get("mask_tokens") for r in records
        ):
            continue

        matches.append((ep, encoded))

    if not matches:

        print("NO EXACT ENCODE CACHE MATCH", flush=True)

        return False

    # Conflicting cached tokens must not be reused.
    if any(
        encoded["encodings"] !=
        matches[0][1]["encodings"]
        for _, encoded in matches
    ):

        print("ENCODE CACHE CONFLICT", flush=True)

        return False

    source = matches[0][0]

    with target.open("xb") as f:
        f.write(source.read_bytes())

    assert rt.sha(source) == rt.sha(target)

    old.worker_records.append({
        "stage": "encode",
        "worker": "native_action_worker.py",
        "reused": True,
        "request_sha256": expected,
        "source": str(source),
        "wait_seconds": 0.0,
        "execution_seconds": 0.0,
        "return_code": 0
    })

    print("EXACT ENCODE RESUME PASS", flush=True)
    print("SOURCE:", source, flush=True)

    return True


def gated_run(args, *, check):

    assert check is True

    args = list(args)

    worker = Path(args[2]).name

    if worker == "native_action_worker.py":

        stage = args[3]

        assert stage in {"encode", "infer"}

        rp = Path(args[4]).resolve()

        if stage == "encode" and resume_encode(rp):

            return subprocess.CompletedProcess(
                args, 0
            )

        args[2] = str(
            HERE / "native_action_worker_low_vram.py"
        )

    elif worker == "live_recovery_worker.py":

        stage = "recovery"

        args[2] = str(
            HERE / "live_recovery_worker_low_vram.py"
        )

    else:

        raise RuntimeError(
            f"Unexpected worker: {worker}"
        )

    minimum = GATES[stage]

    attempt = 0

    while True:

        attempt += 1

        print(
            "\n=== GPU STAGE:", stage,
            "| ATTEMPT:", attempt, "===",
            flush=True
        )

        print(
            "Required free MiB:", minimum,
            flush=True
        )

        wait_started = time.monotonic()

        with (WORK / "native_smoke.lock").open("a") as lock:

            while True:

                free = old.free_mib()

                print(
                    time.strftime("[%F %T]"),
                    "Free VRAM:", free, "MiB",
                    flush=True
                )

                if free >= minimum:

                    try:

                        fcntl.flock(
                            lock.fileno(),
                            fcntl.LOCK_EX |
                            fcntl.LOCK_NB
                        )

                    except BlockingIOError:

                        pass

                    else:

                        if old.free_mib() >= minimum:
                            break

                        fcntl.flock(
                            lock.fileno(),
                            fcntl.LOCK_UN
                        )

                print(
                    "Waiting for available GPU...",
                    flush=True
                )

                time.sleep(30)

            waited = time.monotonic() - wait_started

            old.gpu_wait_seconds += waited

            print(
                "GPU READY:", old.free_mib(),
                "MiB", flush=True
            )

            started = time.monotonic()

            gate_failed = False

            process = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                pass_fds=(lock.fileno(),)
            )

            for line in process.stdout:

                print(line, end="", flush=True)

                if line.strip() == (
                    "RuntimeError: E8_STAGE_VRAM_GATE"
                ):

                    gate_failed = True

            rc = process.wait()

            elapsed = time.monotonic() - started

            old.worker_seconds += elapsed

            old.worker_records.append({
                "worker": worker,
                "stage": stage,
                "attempt": attempt,
                "reused": False,
                "gate_failed": gate_failed,
                "wait_seconds": waited,
                "execution_seconds": elapsed,
                "return_code": rc
            })

        if rc == 0:

            print(
                "GPU STAGE COMPLETE:", stage,
                flush=True
            )

            return subprocess.CompletedProcess(
                args, rc
            )

        if gate_failed:

            print(
                "VRAM changed during initialization.",
                "Retrying automatically in 30 seconds.",
                flush=True
            )

            time.sleep(30)

            continue

        # Do not conceal OOM or unrelated model errors.
        raise subprocess.CalledProcessError(
            rc, args
        )


if __name__ == "__main__":

    with (SESSION / "native_queue.lock").open("a") as lock:

        try:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX |
                fcntl.LOCK_NB
            )

        except BlockingIOError:

            raise SystemExit(
                "Another native session is still running"
            )

        rt.check_sources()

        prepare_workers()

        old.gated_run = gated_run

        print(
            "E8 NATIVE LOW VRAM V2 READY",
            flush=True
        )

        old.main()
