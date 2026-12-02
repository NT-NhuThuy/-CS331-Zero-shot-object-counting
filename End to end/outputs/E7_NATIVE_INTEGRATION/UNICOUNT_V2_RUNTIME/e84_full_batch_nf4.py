import os
import sys
import json
import fcntl
import hashlib

from pathlib import Path

# Import pilot before installing any other loader.
import e84_qwen_4bit_pilot as nf4
import e84_full_batch as batch

from e84_cuda_cap import apply_cap

g = nf4.g

HERE = Path(__file__).resolve().parent

BATCH = (
    HERE /
    "generalized_sessions/E84_FULL_FSC1301_V1"
)

ARCHIVE = BATCH / "_ORIGINAL_ACQUIRE_ARCHIVE"

PROFILE = "QWEN_V7_NF4_GPU_V1"

batch.__file__ = str(
    Path(__file__).resolve()
)

g.load_loc_qwen = nf4.load_quantized


def sha(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def prepare_profile():

    assert BATCH.is_dir(), BATCH

    sessions = sorted(
        s for s in BATCH.glob("FSCQ_*")
        if s.is_dir()
    )

    assert len(sessions) == 1301

    assert all(
        (s / "baseline.receipt.json").is_file()
        for s in sessions
    ), "Missing baseline receipts"

    with (BATCH / "batch.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        ARCHIVE.mkdir(exist_ok=True)

        manifest = ARCHIVE / "manifest.json"

        if not manifest.exists():

            # Do not invalidate downstream receipts.
            for s in sessions:

                for name in [
                    "feedback.receipt.json",
                    "gate.receipt.json",
                    "thu.receipt.json",
                    "native.receipt.json",
                    "final_result.json"
                ]:

                    assert not (s / name).exists(), (
                        f"Existing downstream result: {s / name}"
                    )

            originals = {}

            for s in sessions:

                p = s / "acquire.receipt.json"

                if p.exists():

                    originals[s.name] = sha(p)

            data = {
                "profile": PROFILE,
                "baseline_reused": 1301,
                "original_acquisition": originals,
                "original_count": len(originals),
                "quantized": True,
                "gt_used": False
            }

            tmp = manifest.with_suffix(".tmp")

            tmp.write_text(
                json.dumps(data, indent=2)
            )

            os.replace(tmp, manifest)

        data = json.loads(
            manifest.read_text()
        )

        assert data["profile"] == PROFILE

        for qid, expected in (
            data["original_acquisition"].items()
        ):

            src = (
                BATCH / qid /
                "acquire.receipt.json"
            )

            dst = (
                ARCHIVE /
                f"{qid}.receipt.json"
            )

            if dst.exists():

                assert sha(dst) == expected
                continue

            assert src.exists()
            assert sha(src) == expected

            os.replace(src, dst)

            assert sha(dst) == expected

        print(
            "ORIGINAL RECEIPTS PRESERVED:",
            data["original_count"],
            flush=True
        )

        print(
            "BASELINE REUSED: 1301",
            flush=True
        )

        print(
            "EXECUTION PROFILE:",
            PROFILE,
            flush=True
        )


def worker(stage, sessions):

    original_execute = g.execute_stage

    cap_applied = False

    def execute(session, stage):

        nonlocal cap_applied

        if (
            not cap_applied
            and g.needs_gpu(session, stage)
        ):

            apply_cap()
            cap_applied = True

        return original_execute(
            session, stage
        )

    g.execute_stage = execute

    batch.worker(stage, sessions)


if __name__ == "__main__":

    if (
        len(sys.argv) > 3
        and sys.argv[1] == "--worker"
    ):

        worker(
            sys.argv[2],
            sys.argv[3:]
        )

    else:

        print(
            "E84 FULL NF4 BATCH",
            flush=True
        )

        prepare_profile()

        batch.main()
