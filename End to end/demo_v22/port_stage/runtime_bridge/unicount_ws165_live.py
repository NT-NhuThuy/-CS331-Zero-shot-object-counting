import argparse
import fcntl
import functools
import hashlib
import os
import subprocess
import sys

from pathlib import Path
from types import SimpleNamespace

import live_unicount_generalized as g

rt = g.rt

JOBROOT = Path(os.environ["JOBROOT"]).resolve()
DEPLOY = Path(os.environ["DEMO_DEPLOY"]).resolve()

PRIVATE = DEPLOY / "runtime_bridge"
PRIVATE_WORK = DEPLOY / "runtime_fixed/WORK"

NATIVE_RUNNER = PRIVATE / "ws165_runtime_fix.py"

NF4_HASH = (
    "6906b52b74e2ead7c190a16aaa85342b"
    "a1a8ffabffb0110a520de0da09191b41"
)


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def configure_gpu(stage):

    import torch

    assert torch.cuda.is_available()

    cap = 14 if stage in {
        "baseline", "feedback"
    } else 6

    free, total = torch.cuda.mem_get_info()

    print("GPU FREE GiB:", free / 2**30, flush=True)
    print("GPU CAP GiB:", cap, flush=True)

    if free < (cap * 2**30 + 256 * 2**20):
        raise RuntimeError("Insufficient GPU memory")

    torch.cuda.set_per_process_memory_fraction(
        min(1.0, cap * 2**30 / total),
        device=0
    )


def stage_worker(session, stage):

    rt.check_sources()

    gpu_required = g.needs_gpu(session, stage)

    if gpu_required:
        configure_gpu(stage)

    if stage in {"baseline", "feedback"} and gpu_required:

        from ws165_runtime_fix import install_detector

        install_detector()

    elif stage in {"acquire", "gate"} and gpu_required:

        nf4_path = rt.HERE / "e84_qwen_4bit_pilot.py"

        assert sha(nf4_path) == NF4_HASH

        import e84_qwen_4bit_pilot as nf4

        assert Path(nf4.__file__).resolve() == nf4_path.resolve()

        g.load_loc_qwen = functools.lru_cache(
            maxsize=1
        )(nf4.load_quantized)

    elif stage == "thu":

        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""

    g.execute_stage(session, stage)

    g.read_stage(session, stage)


def run_stage(session, stage, run_fd):

    assert not g.receipt_path(session, stage).exists()

    print(
        "\n===== LIVE STAGE:", stage, "=====",
        flush=True
    )

    env = os.environ.copy()

    if stage == "native":

        subprocess.run(
            [
                sys.executable,
                "-u",
                str(NATIVE_RUNNER),
                str(session),
                "native"
            ],
            env=env,
            check=True,
            pass_fds=(run_fd,)
        )

    else:

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--stage",
            stage,
            "--session",
            str(session)
        ]

        if stage == "thu":
            env["CUDA_VISIBLE_DEVICES"] = ""

        if g.needs_gpu(session, stage):

            lock_path = PRIVATE_WORK / "native_smoke.lock"

            assert lock_path.is_file()

            with lock_path.open("a") as lock:

                fcntl.flock(
                    lock.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB
                )

                subprocess.run(
                    cmd,
                    env=env,
                    check=True,
                    pass_fds=(run_fd, lock.fileno())
                )

        else:

            subprocess.run(
                cmd,
                env=env,
                check=True,
                pass_fds=(run_fd,)
            )

    g.read_stage(session, stage)


def require_direct_gpu152():
    if (
        os.uname().nodename != "pc-152-Precision-T7610"
        or os.getuid() != 1011
        or os.environ.get("UNICOUNT_DIRECT_GPU152") != "1"
    ):
        raise RuntimeError("Authorized direct GPU152 execution required")


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--image")
    p.add_argument("--query")
    p.add_argument("--stage")
    p.add_argument("--session")

    args = p.parse_args()

    require_direct_gpu152()

    if args.stage:

        session = Path(args.session).resolve()

        assert session.is_relative_to(
            PRIVATE / "generalized_sessions"
        )

        stage_worker(session, args.stage)

        return

    assert args.image and args.query

    rt.preflight()

    assert sha(
        rt.HERE / "e84_qwen_4bit_pilot.py"
    ) == NF4_HASH

    assert NATIVE_RUNNER.is_file()

    assert (PRIVATE_WORK / "native_smoke.lock").is_file()

    print("ORIGINAL SOURCE PREFLIGHT PASS", flush=True)

    g.HERE = PRIVATE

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

        for stage in (
            "baseline",
            "acquire",
            "feedback",
            "gate"
        ):

            run_stage(session, stage, lock.fileno())

        base = g.read_stage(session, "baseline")

        loc = g.read_stage(session, "gate")

        if loc["count"] == base["count"]:

            for stage in ("thu", "native"):

                run_stage(session, stage, lock.fileno())

        else:

            print(
                "EARLY EXIT: SKIP THU AND NATIVE",
                flush=True
            )

        g.finish(session)

    result = rt.load(session / "final_result.json")

    assert result["status"] == "E8_GENERALIZED_COMPLETE"

    assert result["gt_used"] is False

    assert result["full_pipeline_complete"] is True

    assert result["image_sha256"] == sha(args.image)

    assert result["query_text"] == args.query

    assert type(result["final_unicount_count"]) is int

    assert result["final_unicount_count"] >= 0

    print(
        "FINAL COUNT:",
        result["final_unicount_count"],
        flush=True
    )

    print("UNICOUNT PRIVATE LIVE PASS", flush=True)


if __name__ == "__main__":
    main()
