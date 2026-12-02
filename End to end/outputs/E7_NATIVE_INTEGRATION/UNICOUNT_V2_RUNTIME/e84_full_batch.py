import os
import sys
import json
import fcntl
import shutil
import argparse
import subprocess
import functools

from pathlib import Path
from contextlib import ExitStack

import live_unicount_generalized as g

rt = g.rt

ROOT = rt.ROOT

BATCH = (
    rt.HERE /
    "generalized_sessions/E84_FULL_FSC1301_V1"
).resolve()

ROSTER = (
    ROOT /
    "outputs/E2A_LOC_V7_FSC1301/pilot_inputs.jsonl"
)

STAGES = [
    "baseline",
    "acquire",
    "feedback",
    "gate",
    "thu",
    "native"
]


def worker(stage, sessions):

    # Keep one model instance per worker chunk.
    # A subprocess exit releases CPU/GPU memory.

    rt.init_detector = functools.lru_cache(
        maxsize=1
    )(rt.init_detector)

    g.load_loc_qwen = functools.lru_cache(
        maxsize=1
    )(g.load_loc_qwen)

    gpu_locked = False

    with ExitStack() as stack:

        for i, s in enumerate(sessions, 1):

            s = Path(s).resolve()

            print(
                "CHUNK:",
                stage,
                i, "/", len(sessions),
                s.name,
                flush=True
            )

            with (s / "run.lock").open("a") as lock:

                fcntl.flock(
                    lock.fileno(),
                    fcntl.LOCK_EX |
                    fcntl.LOCK_NB
                )

                if g.receipt_path(s, stage).exists():

                    g.read_stage(s, stage)

                    continue

                if (
                    not gpu_locked
                    and g.needs_gpu(s, stage)
                ):

                    gpu = stack.enter_context(
                        (
                            Path(os.environ["WORK"])
                            / "native_smoke.lock"
                        ).open("a")
                    )

                    fcntl.flock(
                        gpu.fileno(),
                        fcntl.LOCK_EX
                    )

                    gpu_locked = True

                    print(
                        "GPU LOCK ACQUIRED",
                        flush=True
                    )

                g.execute_stage(s, stage)

    print("CHUNK COMPLETE:", stage, flush=True)


def initialize():

    assert rt.sha(ROSTER) == (
        "b40e4c15d669bb9395b70225fb9862a3f"
        "8afff2f4874a7db265e19e2aecca7f3"
    )

    images_root = rt.env_path("FSC_IMAGES")

    rows = [
        json.loads(line)
        for line in ROSTER.read_text().splitlines()
        if line.strip()
    ]

    assert len(rows) == 1301

    sessions = []

    ids = set()

    for r in rows:

        qid = r["query_id"]

        assert qid not in ids

        assert qid.startswith("FSCQ_")

        assert Path(qid).name == qid

        ids.add(qid)

        req = {
            k: r[k]
            for k in (
                "query_id",
                "image_id",
                "query_text",
                "image_sha256",
                "image_path"
            )
        }

        src = (
            images_root / req["image_path"]
        ).resolve()

        s = BATCH / qid

        inbox = s / "images"

        inbox.mkdir(
            parents=True,
            exist_ok=True
        )

        dest = inbox / (qid + src.suffix)

        assert rt.sha(src) == req["image_sha256"]

        if not dest.exists():

            tmp = inbox / (dest.name + ".tmp")

            shutil.copyfile(src, tmp)

            assert rt.sha(tmp) == req["image_sha256"]

            os.replace(tmp, dest)

        assert rt.sha(dest) == req["image_sha256"]

        req["image_path"] = str(dest)

        rp = s / "request.json"

        if rp.exists():

            assert rt.load(rp) == req

        else:

            rt.save(rp, req)

        sessions.append(s)

    print(
        "FULL ROSTER READY:",
        len(sessions),
        flush=True
    )

    return sessions


def finalize(s):

    with (s / "run.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX |
            fcntl.LOCK_NB
        )

        if not (s / "final_result.json").exists():

            g.finish(s)


def run_chunks(stage, sessions, size, fd):

    pending = []

    for s in sessions:

        if g.receipt_path(s, stage).exists():

            g.read_stage(s, stage)

        else:

            pending.append(s)

    print(
        "\n=== FULL STAGE:", stage,
        "| pending:", len(pending),
        "===",
        flush=True
    )

    for i in range(0, len(pending), size):

        group = pending[i:i+size]

        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--worker",
            stage,
            *map(str, group)
        ]

        env = os.environ.copy()

        if stage == "thu":

            env["CUDA_VISIBLE_DEVICES"] = ""

        subprocess.run(
            cmd,
            env=env,
            check=True,
            pass_fds=(fd,)
        )

        print(
            "STAGE PROGRESS:",
            stage,
            min(i+size, len(pending)),
            "/", len(pending),
            flush=True
        )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chunk",
        type=int,
        default=32
    )

    parser.add_argument(
        "--phase",
        choices=["loc", "all"],
        default="all"
    )

    args = parser.parse_args()

    assert args.chunk > 0

    rt.check_sources()

    BATCH.mkdir(
        parents=True,
        exist_ok=True
    )

    with (BATCH / "batch.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX |
            fcntl.LOCK_NB
        )

        sessions = initialize()

        for stage in STAGES[:4]:

            run_chunks(
                stage,
                sessions,
                args.chunk,
                lock.fileno()
            )

        remaining = []

        early = 0

        for s in sessions:

            base = g.read_stage(s, "baseline")

            loc = g.read_stage(s, "gate")

            if loc["count"] != base["count"]:

                finalize(s)

                early += 1

            else:

                remaining.append(s)

        print(
            "EARLY EXIT COMPLETED:",
            early,
            flush=True
        )

        print(
            "NEED THU AND NATIVE:",
            len(remaining),
            flush=True
        )

        if args.phase == "loc":

            print("LOC PHASE COMPLETE", flush=True)

            return

        run_chunks(
            "thu",
            remaining,
            args.chunk,
            lock.fileno()
        )

        # Native keeps the verified V4 CPU offload
        # execution profile, one session at a time.

        for i, s in enumerate(remaining, 1):

            print(
                "NATIVE QUERY:",
                i, "/", len(remaining),
                s.name,
                flush=True
            )

            with (s / "run.lock").open("a") as slock:

                fcntl.flock(
                    slock.fileno(),
                    fcntl.LOCK_EX |
                    fcntl.LOCK_NB
                )

                if not (
                    s / "final_result.json"
                ).exists():

                    g.run_stage(
                        s,
                        "native",
                        slock.fileno()
                    )

                    g.finish(s)

        completed = sum(
            (s / "final_result.json").is_file()
            for s in sessions
        )

        assert completed == 1301

        print("FULL LIVE FSC1301 PASS")
        print("OUTPUT:", BATCH)


if __name__ == "__main__":

    if len(sys.argv) > 3 and sys.argv[1] == "--worker":

        stage = sys.argv[2]

        assert stage in STAGES[:-1]

        worker(stage, sys.argv[3:])

    else:

        main()
