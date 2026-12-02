import sys
import subprocess

from pathlib import Path
from types import SimpleNamespace

import e84_full_batch_ultralow as ultra

from e84_cuda_cap import apply_cap

batch = ultra.batch
g = ultra.g

HERE = Path(__file__).resolve().parent

# All chunk subprocesses must use this entry point.
batch.__file__ = str(
    Path(__file__).resolve()
)

# Native-stage subprocesses must also use this entry point.
g.__file__ = str(
    Path(__file__).resolve()
)


def run_chunk(stage, sessions):

    original_execute = g.execute_stage

    cap_applied = False

    def execute(session, stage):

        nonlocal cap_applied

        # Apply after GPU lock acquisition,
        # before the model is loaded.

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

    batch.worker(
        stage, sessions
    )


def run_native(session):

    import live_low_vram_native_v4_fixed as v4

    v3 = v4.v3

    original_subprocess = v3.subprocess

    def capped_run(args, **kwargs):

        args = list(args)

        # Initialize CUDA cap inside the actual
        # SAMTok/CycleGRPO/recovery worker.

        cmd = [
            args[0],
            "-u",
            str(HERE / "e84_cuda_cap.py"),
            *args[2:]
        ]

        return subprocess.run(
            cmd, **kwargs
        )

    v3.subprocess = SimpleNamespace(
        run=capped_run,
        CompletedProcess=subprocess.CompletedProcess,
        CalledProcessError=subprocess.CalledProcessError
    )

    try:

        g.execute_stage(
            session, "native"
        )

    finally:

        v3.subprocess = original_subprocess


if __name__ == "__main__":

    if (
        len(sys.argv) > 3
        and sys.argv[1] == "--worker"
    ):

        run_chunk(
            sys.argv[2],
            sys.argv[3:]
        )

    elif (
        len(sys.argv) == 3
        and sys.argv[2] == "native"
    ):

        run_native(
            Path(sys.argv[1]).resolve()
        )

    else:

        # Coordinator does not initialize CUDA.
        # Every actual GPU worker applies its own cap.

        print(
            "E84 ULTRALOW FIXED",
            flush=True
        )

        print(
            "EXPLICIT PER-WORKER CUDA CAP",
            flush=True
        )

        batch.main()
