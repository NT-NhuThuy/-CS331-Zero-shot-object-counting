"""Qwen V7 NF4 pilot with bounded VRAM and evidence parity."""

import os
import json
import time
import fcntl
import tempfile
import functools

from pathlib import Path

import torch
import bitsandbytes

from transformers import (
    Qwen3VLForConditionalGeneration,
    BitsAndBytesConfig
)

from e84_cuda_cap import apply_cap

import live_unicount_generalized as g

rt = g.rt

BATCH = (
    rt.HERE /
    "generalized_sessions/E84_FULL_FSC1301_V1"
)

WORK = Path(os.environ["WORK"])

PROFILE = "QWEN_V7_NF4_GPU_V1"

original_load = g.load_loc_qwen


def load_quantized():

    cls = Qwen3VLForConditionalGeneration

    original = cls.from_pretrained

    descriptor = cls.__dict__.get(
        "from_pretrained"
    )

    loaded = []

    def quantized_loader(*args, **kwargs):

        kwargs.pop("max_memory", None)

        kwargs["device_map"] = {"": 0}

        kwargs["quantization_config"] = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16
            )
        )

        print(
            "=== LOADING QWEN NF4 ===",
            flush=True
        )

        model = original(*args, **kwargs)

        assert getattr(
            model, "is_loaded_in_4bit", False
        ), "4-bit quantization not applied"

        device_map = getattr(
            model, "hf_device_map", None
        )

        placement = {
            k: str(v)
            for k, v in (device_map or {}).items()
        }

        # Inspect actual parameter placement.
        param_devices = {}

        for name, param in model.named_parameters():

            device = str(param.device)

            param_devices[device] = (
                param_devices.get(device, 0) + 1
            )

        print(
            "ACTUAL PARAMETER DEVICES:",
            json.dumps(param_devices),
            flush=True
        )

        assert param_devices, "No model parameters found"

        assert all(
            d.startswith("cuda")
            for d in param_devices
        ), f"Non-GPU parameters found: {param_devices}"

        if not placement:

            placement = {
                "actual_parameters": "cuda:0"
            }

        quant_layers = sum(
            isinstance(m, bitsandbytes.nn.Linear4bit)
            for m in model.modules()
        )

        print(
            "NF4 LINEAR LAYERS:",
            quant_layers,
            flush=True
        )

        assert quant_layers > 0, (
            "No quantized linear layers found"
        )

        assert not any(
            v in {"cpu", "disk"}
            for v in placement.values()
        ), placement

        print(
            "DEVICE MAP:",
            json.dumps(placement),
            flush=True
        )

        print(
            "ALLOCATED GiB:",
            torch.cuda.memory_allocated()/2**30,
            flush=True
        )

        print(
            "RESERVED GiB:",
            torch.cuda.memory_reserved()/2**30,
            flush=True
        )

        loaded.append(True)

        return model

    cls.from_pretrained = staticmethod(
        quantized_loader
    )

    try:

        verifier = original_load()

        assert loaded, (
            "Original Qwen loader was not intercepted"
        )

        print(
            "QWEN NF4 LOAD PASS",
            flush=True
        )

        return verifier

    finally:

        if descriptor is None:

            delattr(cls, "from_pretrained")

        else:

            setattr(
                cls,
                "from_pretrained",
                descriptor
            )


g.load_loc_qwen = functools.lru_cache(
    maxsize=1
)(load_quantized)


def select_queries():

    sessions = sorted(
        s for s in BATCH.glob("FSCQ_*")
        if s.is_dir()
    )

    assert len(sessions) == 1301

    completed = []
    pending = []

    for s in sessions:

        base = g.read_stage(
            s, "baseline"
        )

        n = base["count"]

        if g.receipt_path(
            s, "acquire"
        ).exists():

            completed.append((s, n))

        else:

            pending.append(s)

    selected = []

    for lo, hi in [
        (1, 3),
        (4, 12),
        (13, float("inf"))
    ]:

        matches = [
            s for s, n in completed
            if lo <= n <= hi
            and s not in selected
        ]

        if matches:

            selected.append(matches[0])

    for s, _ in completed:

        if len(selected) >= 3:
            break

        if s not in selected:
            selected.append(s)

    assert len(selected) == 3
    assert pending

    print(
        "EXISTING ACQUISITION:",
        len(completed),
        flush=True
    )

    print(
        "PENDING ACQUISITION:",
        len(pending),
        flush=True
    )

    return selected + [pending[0]]


def save(path, obj):

    with path.open("x") as f:

        json.dump(
            obj,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )


def main():

    rt.check_sources()

    output = Path(
        tempfile.mkdtemp(
            prefix="E84_QWEN_NF4_PILOT_",
            dir=rt.E7
        )
    )

    print("OUTPUT:", output, flush=True)

    print(
        "TORCH:", torch.__version__,
        flush=True
    )

    print(
        "BITSANDBYTES:",
        bitsandbytes.__version__,
        flush=True
    )

    records = []

    with (BATCH / "batch.lock").open("a") as batch_lock:

        fcntl.flock(
            batch_lock.fileno(),
            fcntl.LOCK_EX |
            fcntl.LOCK_NB
        )

        sessions = select_queries()

        with (WORK / "native_smoke.lock").open("a") as gpu_lock:

            fcntl.flock(
                gpu_lock.fileno(),
                fcntl.LOCK_EX |
                fcntl.LOCK_NB
            )

            apply_cap()

            free_mib = (
                torch.cuda.mem_get_info()[0]
                / 2**20
            )

            print(
                "FREE GPU MiB:",
                round(free_mib, 1),
                flush=True
            )

            cap = int(
                os.environ["E84_CUDA_CAP_MIB"]
            )

            if free_mib < cap + 256:

                raise RuntimeError(
                    "Not enough GPU for NF4 trial. "
                    "No waiting and no automatic fallback."
                )

            started = time.monotonic()

            g.load_loc_qwen()

            load_seconds = (
                time.monotonic() - started
            )

            print(
                "ONE-TIME MODEL LOAD SECONDS:",
                round(load_seconds, 3),
                flush=True
            )

            for i, s in enumerate(sessions, 1):

                with (s / "run.lock").open("a") as lock:

                    fcntl.flock(
                        lock.fileno(),
                        fcntl.LOCK_EX |
                        fcntl.LOCK_NB
                    )

                    req = g.request(s)

                    print(
                        "\nPILOT:", i, "/", len(sessions),
                        "| QUERY:", req["query_text"],
                        "| ID:", req["query_id"],
                        flush=True
                    )

                    torch.cuda.reset_peak_memory_stats()

                    t = time.monotonic()

                    fresh = g.acquire_stage(
                        s, req
                    )

                    torch.cuda.synchronize()

                    seconds = (
                        time.monotonic() - t
                    )

                    ev = fresh[
                        "original_evidence"
                    ]

                    old_path = g.receipt_path(
                        s, "acquire"
                    )

                    parity = None
                    differences = []

                    if old_path.exists():

                        old = g.read_stage(
                            s, "acquire"
                        )["original_evidence"]

                        parity = old == ev

                        differences = sorted(
                            k for k in set(old) | set(ev)
                            if old.get(k) != ev.get(k)
                        )

                    result = {
                        "query_id": req["query_id"],
                        "query": req["query_text"],
                        "image_sha256": req["image_sha256"],
                        "baseline_receipt_sha256":
                            rt.sha(
                                g.receipt_path(s, "baseline")
                            ),
                        "profile": PROFILE,
                        "seconds": seconds,
                        "peak_allocated_gib":
                            torch.cuda.max_memory_allocated()/2**30,
                        "peak_reserved_gib":
                            torch.cuda.max_memory_reserved()/2**30,
                        "old_evidence_exists":
                            old_path.exists(),
                        "exact_evidence_parity": parity,
                        "different_fields": differences,
                        "decision": ev.get("decision"),
                        "target_evidence":
                            ev.get("target_evidence"),
                        "confounder":
                            ev.get("confounder"),
                        "fresh_acquisition": fresh,
                        "gt_used": False
                    }

                    assert fresh["gt_used"] is False

                    save(
                        output / (s.name + ".json"),
                        result
                    )

                    summary = {
                        k: v
                        for k, v in result.items()
                        if k != "fresh_acquisition"
                    }

                    records.append(summary)

                    print(
                        json.dumps(
                            summary, indent=2
                        ),
                        flush=True
                    )

                    torch.cuda.empty_cache()

    comparable = [
        r for r in records
        if r["old_evidence_exists"]
    ]

    report = {
        "profile": PROFILE,
        "queries": len(records),
        "model_load_seconds": load_seconds,
        "mean_warm_seconds":
            sum(r["seconds"] for r in records)
            / len(records),
        "peak_allocated_gib":
            max(r["peak_allocated_gib"] for r in records),
        "peak_reserved_gib":
            max(r["peak_reserved_gib"] for r in records),
        "exact_parity_matches":
            sum(
                r["exact_evidence_parity"] is True
                for r in comparable
            ),
        "parity_cases": len(comparable),
        "records": records,
        "full_benchmark_completed": False,
        "original_receipts_modified": False,
        "gt_used": False
    }

    save(
        output / "summary.json",
        report
    )

    print("\n=== NF4 PILOT COMPLETE ===")

    print(
        json.dumps(report, indent=2)
    )

    print("OUTPUT:", output)


if __name__ == "__main__":
    main()
