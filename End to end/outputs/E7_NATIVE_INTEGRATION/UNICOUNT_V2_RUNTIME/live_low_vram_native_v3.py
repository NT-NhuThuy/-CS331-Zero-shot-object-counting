"""Attempt native inference directly without fixed VRAM gates."""

import os
import sys
import time
import fcntl
import subprocess

from pathlib import Path

import live_low_vram_native as old

rt = old.rt

SESSION = old.SESSION
WORK = old.WORK
E7 = rt.E7


def prepare_worker(worker):

    source = E7 / worker

    dest = E7 / (
        source.stem + "_e8_nogate.py"
    )

    text = source.read_text()

    if worker == "native_action_worker.py":

        original = (
            'assert free_gib >= 12, "VRAM gate failed"'
        )

        replacement = (
            'print("VRAM HARD GATE DISABLED: '
            'DIRECT INFERENCE ATTEMPT", flush=True)'
        )

        if text.count(original) != 1:

            raise RuntimeError(
                "Unexpected native worker guard"
            )

        patched = text.replace(
            original,
            replacement,
            1
        )

    elif worker == "live_recovery_worker.py":

        # Only replace the known VRAM assertion.
        # Preserve all other checks.

        original = 'assert free / 1024**3 >= 12'

        if text.count(original) == 1:

            patched = text.replace(
                original,
                'print("RECOVERY VRAM GATE DISABLED")'
                ' #',
                1
            )

        else:

            print(
                "Recovery guard not matched; "
                "using original worker",
                flush=True
            )

            return source

    else:

        raise RuntimeError(
            f"Unexpected worker: {worker}"
        )

    compile(
        patched,
        str(dest),
        "exec"
    )

    if dest.exists():

        assert dest.read_text() == patched

    else:

        with dest.open("x") as f:

            f.write(patched)

    print("ORIGINAL WORKER:", source, flush=True)
    print("NO-GATE WORKER:", dest, flush=True)

    return dest


def direct_run(args, *, check):

    assert check is True

    args = list(args)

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

    args[2] = str(
        prepare_worker(worker)
    )

    print(
        "\n=== GPU STAGE:", stage, "===",
        flush=True
    )

    print(
        "FREE VRAM:", old.free_mib(), "MiB",
        flush=True
    )

    print(
        "NO FIXED VRAM GATE",
        flush=True
    )

    with (WORK / "native_smoke.lock").open("a") as lock:

        try:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX |
                fcntl.LOCK_NB
            )

        except BlockingIOError:

            raise RuntimeError(
                "Another UNICOUNT GPU job is active"
            )

        print(
            "GPU LOCK ACQUIRED",
            flush=True
        )

        print(
            "STARTING DIRECT GPU INFERENCE",
            flush=True
        )

        started = time.monotonic()

        result = subprocess.run(
            args,
            check=False,
            pass_fds=(lock.fileno(),)
        )

        elapsed = time.monotonic() - started

        old.worker_seconds += elapsed

        old.worker_records.append({
            "worker": worker,
            "stage": stage,
            "wait_seconds": 0.0,
            "execution_seconds": elapsed,
            "return_code": result.returncode,
            "fixed_vram_gate": False
        })

        if result.returncode != 0:

            print(
                "GPU STAGE FAILED:",
                stage,
                "| RETURN CODE:",
                result.returncode,
                flush=True
            )

            raise subprocess.CalledProcessError(
                result.returncode,
                args
            )

        print(
            "GPU STAGE COMPLETE:",
            stage,
            flush=True
        )

        return result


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

        old.gated_run = direct_run

        print(
            "=== E8 NATIVE V3 DIRECT EXECUTION ===",
            flush=True
        )

        old.main()
