import os
import sys
import runpy

from pathlib import Path


def apply_cap():

    import torch

    limit_mib = int(
        os.environ.get("E84_CUDA_CAP_MIB", "3072")
    )

    total = torch.cuda.get_device_properties(
        0
    ).total_memory

    fraction = min(
        1.0,
        limit_mib * 2**20 / total
    )

    torch.cuda.set_per_process_memory_fraction(
        fraction,
        device=0
    )

    actual = (
        torch.cuda.get_per_process_memory_fraction(0)
        * total / 2**20
    )

    assert actual <= limit_mib + 1

    print(
        "PID:", os.getpid(),
        "| CUDA ALLOCATOR CAP MiB:",
        round(actual, 2),
        flush=True
    )

    print(
        "CUDA MEMORY CAP PASS",
        flush=True
    )


if __name__ == "__main__":

    apply_cap()

    if len(sys.argv) > 1:

        script = Path(sys.argv[1]).resolve()

        sys.argv = sys.argv[1:]

        sys.path.insert(
            0, str(script.parent)
        )

        runpy.run_path(
            str(script),
            run_name="__main__"
        )
