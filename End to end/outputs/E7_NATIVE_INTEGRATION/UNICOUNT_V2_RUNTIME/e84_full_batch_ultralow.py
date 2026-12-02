"""Resume E84 full batch with bounded GPU allocation."""

import os
import sys
import json

from pathlib import Path

import e84_full_batch as batch
import live_unicount_generalized as g

original_load = g.load_loc_qwen


def load_loc_qwen_ultralow():

    import torch

    from transformers import (
        Qwen3VLForConditionalGeneration
    )

    cls = Qwen3VLForConditionalGeneration

    original = cls.from_pretrained

    own_descriptor = cls.__dict__.get(
        "from_pretrained"
    )

    loaded = []

    def bounded_loader(*args, **kwargs):

        gpu_budget = int(
            os.environ.get(
                "E84_LOC_GPU_WEIGHT_MIB",
                "2048"
            )
        )

        cpu_budget = os.environ.get(
            "E84_CPU_WEIGHT_MEMORY",
            "12GiB"
        )

        kwargs["device_map"] = "auto"

        kwargs["max_memory"] = {
            0: f"{gpu_budget}MiB",
            "cpu": cpu_budget
        }

        print(
            "\n=== LOC ULTRA LOW VRAM ===",
            flush=True
        )

        print(
            "GPU WEIGHT BUDGET MiB:",
            gpu_budget,
            flush=True
        )

        print(
            "CPU WEIGHT BUDGET:",
            cpu_budget,
            flush=True
        )

        model = original(*args, **kwargs)

        placement = {
            k: str(v)
            for k, v in model.hf_device_map.items()
        }

        if "disk" in placement.values():

            raise RuntimeError(
                "Disk weight placement is not allowed"
            )

        print(
            "DEVICE MAP:",
            json.dumps(placement, indent=2),
            flush=True
        )

        print(
            "ALLOCATED AFTER LOAD GiB:",
            round(
                torch.cuda.memory_allocated()
                / 2**30, 3
            ),
            flush=True
        )

        print(
            "RESERVED AFTER LOAD GiB:",
            round(
                torch.cuda.memory_reserved()
                / 2**30, 3
            ),
            flush=True
        )

        loaded.append(True)

        return model

    cls.from_pretrained = staticmethod(
        bounded_loader
    )

    try:

        verifier = original_load()

        if not loaded:

            raise RuntimeError(
                "Qwen loader interception was not applied"
            )

        print(
            "LOC CPU OFFLOAD PASS",
            flush=True
        )

        return verifier

    finally:

        if own_descriptor is None:

            delattr(cls, "from_pretrained")

        else:

            setattr(
                cls,
                "from_pretrained",
                own_descriptor
            )


def verify_allocator():

    import torch

    fraction = (
        torch.cuda.get_per_process_memory_fraction()
    )

    total = (
        torch.cuda.get_device_properties(0)
        .total_memory
    )

    limit = fraction * total / 2**30

    print(
        "PYTORCH ALLOCATOR LIMIT GiB:",
        round(limit, 3),
        flush=True
    )

    if limit > 3.05:

        raise RuntimeError(
            "GPU allocator limit was not applied"
        )


# Ensure child chunks also use this wrapper.
batch.__file__ = str(
    Path(__file__).resolve()
)

# Replace only the model loading lifecycle.
g.load_loc_qwen = load_loc_qwen_ultralow


if __name__ == "__main__":

    if (
        len(sys.argv) > 3
        and sys.argv[1] == "--worker"
    ):

        stage = sys.argv[2]

        assert stage in {
            "baseline",
            "acquire",
            "feedback",
            "gate",
            "thu"
        }

        if stage in {"acquire", "gate"}:

            verify_allocator()

        batch.worker(
            stage,
            sys.argv[3:]
        )

    else:

        verify_allocator()

        print(
            "E84 ULTRA LOW VRAM BATCH",
            flush=True
        )

        print(
            "EXISTING RECEIPTS WILL BE REUSED",
            flush=True
        )

        batch.main()
