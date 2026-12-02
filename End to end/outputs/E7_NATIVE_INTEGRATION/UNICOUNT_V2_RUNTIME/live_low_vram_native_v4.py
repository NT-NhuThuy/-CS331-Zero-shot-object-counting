"""E8 native inference with CPU weight offloading."""

import os
import sys
import fcntl
import subprocess
import importlib.util

from pathlib import Path

import live_low_vram_native_v3 as v3

old = v3.old
rt = old.rt

SESSION = old.SESSION
WORK = old.WORK
E7 = rt.E7

original_prepare = v3.prepare_worker

CACHE_JOBS = [
    "action_gvxkc8os",
    "action_89pxpxch",
    "action_fy7d24_k"
]


OFFLOAD_LOADER = '''
    import inspect
    import textwrap

    free_mib = torch.cuda.mem_get_info()[0] // 2**20

    requested = int(
        os.environ.get("E8_GPU_WEIGHT_MIB", "4096")
    )

    budget = min(
        requested,
        free_mib - 2048
    )

    if budget < 1024:
        raise RuntimeError(
            "Insufficient VRAM even for CPU offloading"
        )

    cpu_budget = os.environ.get(
        "E8_CPU_WEIGHT_MEMORY", "10GiB"
    )

    print("=== CPU OFFLOAD LOADER ===", flush=True)
    print("FREE VRAM MiB:", free_mib, flush=True)
    print("GPU WEIGHT BUDGET MiB:", budget, flush=True)
    print("CPU WEIGHT BUDGET:", cpu_budget, flush=True)

    loader_source = textwrap.dedent(
        inspect.getsource(native.load_qwen)
    )

    needle = (
        'torch_dtype="auto", local_files_only=True, '
        'trust_remote_code=False).cuda().eval()'
    )

    replacement = (
        'torch_dtype="auto", local_files_only=True, '
        'trust_remote_code=False, '
        'device_map="auto", '
        'max_memory=E8_MEMORY_MAP).eval()'
    )

    if loader_source.count(needle) != 1:
        raise RuntimeError(
            "Original Qwen loader signature changed"
        )

    loader_source = loader_source.replace(
        needle,
        replacement,
        1
    )

    namespace = dict(native.__dict__)

    namespace["E8_MEMORY_MAP"] = {
        0: str(budget) + "MiB",
        "cpu": cpu_budget
    }

    exec(
        compile(
            loader_source,
            "e8_qwen_cpu_offload",
            "exec"
        ),
        namespace
    )

    model, processor = namespace["load_qwen"](lock)

    placement = {
        k: str(v)
        for k, v in model.hf_device_map.items()
    }

    print(
        "MODEL DEVICE MAP:",
        json.dumps(placement, indent=2),
        flush=True
    )

    if "disk" in placement.values():
        raise RuntimeError(
            "Disk offloading not allowed on shared server"
        )

    print(
        "VRAM ALLOCATED AFTER LOAD GiB:",
        torch.cuda.memory_allocated() / 2**30,
        flush=True
    )

    print("CPU OFFLOAD MODEL LOAD PASS", flush=True)
'''


def prepare_worker(worker):

    if worker != "native_action_worker.py":

        return original_prepare(worker)

    source = E7 / worker

    dest = E7 / "native_action_worker_e8_offload.py"

    text = source.read_text()

    guard = (
        'assert free_gib >= 12, "VRAM gate failed"'
    )

    loader = (
        "    model, processor = native.load_qwen(lock)"
    )

    assert text.count(guard) == 1
    assert text.count(loader) == 1

    text = text.replace(
        guard,
        'print("CPU OFFLOAD MODE: NO FIXED VRAM WAIT")',
        1
    )

    text = text.replace(
        loader,
        OFFLOAD_LOADER,
        1
    )

    save_point = (
        '    save_locked(\n'
        '        job / "result.json",'
    )

    assert text.count(save_point) == 1

    text = text.replace(
        save_point,
        (
            '    output["execution_profile"] = '
            '"E8_CPU_OFFLOAD_V4"\n'
            '    output["gpu_weight_budget_mib"] = budget\n'
            '    output["device_map"] = placement\n'
            '    output["generation_peak_reserved_gib"] = '
            'torch.cuda.max_memory_reserved() / 2**30\n\n'
        ) + save_point,
        1
    )

    compile(text, str(dest), "exec")

    if dest.exists():
        assert dest.read_text() == text
    else:
        with dest.open("x") as f:
            f.write(text)

    print(
        "OFFLOAD WORKER:",
        dest,
        flush=True
    )

    return dest


def resume_encode(request_path):

    expected = rt.sha(request_path)

    req = rt.load(request_path)

    assert req["uses_gt"] is False

    assert rt.sha(req["image_path"]) == (
        req["image_sha256"]
    )

    expected_ids = [
        r["candidate_id"]
        for r in req["regions"]
    ]

    target = request_path.parent / "encodings.json"

    if target.exists():
        raise RuntimeError("Unexpected encode output")

    matches = []

    for name in CACHE_JOBS:

        job = E7 / "native_action_runs" / name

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
        return False

    if any(
        item["encodings"] !=
        matches[0][1]["encodings"]
        for _, item in matches
    ):
        print("ENCODE CACHE CONFLICT", flush=True)
        return False

    source = matches[0][0]

    with target.open("xb") as f:
        f.write(source.read_bytes())

    assert rt.sha(source) == rt.sha(target)

    old.worker_records.append({
        "worker": "native_action_worker.py",
        "stage": "encode",
        "reused": True,
        "source": str(source),
        "wait_seconds": 0.0,
        "execution_seconds": 0.0,
        "return_code": 0
    })

    print("EXACT ENCODE RESUME PASS", flush=True)
    print("CACHE SOURCE:", source, flush=True)

    return True


def direct_run(args, *, check):

    worker = Path(args[2]).name

    if worker == "native_action_worker.py":

        stage = args[3]

        if stage == "encode":

            if resume_encode(
                Path(args[4]).resolve()
            ):

                return subprocess.CompletedProcess(
                    args,
                    0
                )

    return v3.direct_run(
        args,
        check=check
    )


if __name__ == "__main__":

    if importlib.util.find_spec("accelerate") is None:

        raise SystemExit(
            "Missing accelerate dependency"
        )

    with (SESSION / "native_queue.lock").open("a") as lock:

        try:

            fcntl.flock(
                lock.fileno(),
                fcntl.LOCK_EX |
                fcntl.LOCK_NB
            )

        except BlockingIOError:

            raise SystemExit(
                "Another native session is running"
            )

        rt.check_sources()

        v3.prepare_worker = prepare_worker

        old.gated_run = direct_run

        print(
            "=== E8 NATIVE V4 CPU OFFLOAD ===",
            flush=True
        )

        old.main()
