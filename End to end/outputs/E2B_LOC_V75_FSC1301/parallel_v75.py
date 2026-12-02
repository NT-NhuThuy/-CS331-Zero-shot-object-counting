import os
import sys
import json
import time
import shutil
import subprocess
from pathlib import Path

import pandas as pd

work = Path(os.environ["WORK"])
source = work / "run_v75.py"

inputs = Path(os.environ["ROOT"]) / (
    "outputs/E2A_LOC_V7_FSC1301/pilot_inputs.jsonl"
)

rows = [
    json.loads(s)
    for s in inputs.read_text().splitlines()
]

eligible = sorted(
    r["query_id"] for r in rows
    if r["baseline_count"] <= 3
)

assert len(eligible) == 30

def done(folder):
    p = folder / "v75rep_tiles.csv"

    if not p.exists():
        return set()

    df = pd.read_csv(p)

    ids = set(df.loc[df.status.eq("ok"), "group_id"])

    for qid in ids:
        assert (folder / "tiling_boxes" /
                (qid + ".json")).is_file()

    return ids

completed = done(work)

pending = sorted(set(eligible) - completed)

print("COMPLETED:", len(completed), flush=True)
print("REMAINING:", len(pending), flush=True)

if pending:

    parallel = work / "parallel_tiles"
    parallel.mkdir(exist_ok=True)

    plan = parallel / "shards.json"

    if plan.exists():
        shards = json.loads(plan.read_text())
    else:
        shards = [pending[::2], pending[1::2]]
        plan.write_text(json.dumps(shards))

    assert not (set(shards[0]) & set(shards[1]))
    assert set(pending) <= set(shards[0] + shards[1])

    code = source.read_text()

    replacements = [
        (
            "assert len(triggers) == 30",
            """assert len(triggers) == 30

shard_ids = set(json.loads(
    (work / "shard_ids.json").read_text()
))

triggers = [
    r for r in triggers
    if r["group_id"] in shard_ids
]

assert triggers
"""
        ),
        (
            'print("ALL 30 TILING QUERIES COMPLETE")',
            'print("WORKER TILING COMPLETE")\n'
            'raise SystemExit(0)'
        )
    ]

    for old, new in replacements:
        assert code.count(old) == 1, old
        code = code.replace(old, new, 1)

    script = parallel / "worker.py"

    compile(code, str(script), "exec")

    if script.exists():
        assert script.read_text() == code
    else:
        script.write_text(code)

    jobs = []

    for i, ids in enumerate(shards):

        if not ids:
            continue

        folder = parallel / f"worker_{i}"
        folder.mkdir(exist_ok=True)

        (folder / "shard_ids.json").write_text(
            json.dumps(ids)
        )

        cost = folder / "tile_cost.jsonl"

        if not cost.exists() and not cost.is_symlink():
            cost.symlink_to(work / "tile_cost.jsonl")

        if done(folder) != set(ids):
            jobs.append(folder)

    processes = []

    def launch(folder):

        env = dict(os.environ)
        env["WORK"] = str(folder)

        log = folder / "worker.log"

        with log.open("a") as f:
            proc = subprocess.Popen(
                [sys.executable, "-u", str(script)],
                env=env,
                stdout=f,
                stderr=subprocess.STDOUT
            )

        processes.append(proc)

        print(
            "STARTED:", folder.name,
            "PID:", proc.pid,
            flush=True
        )

        return proc

    def gpu_memory():
        raw = subprocess.check_output([
            "nvidia-smi", "-i", "0",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits"
        ], text=True)

        return int(raw.strip())

    def process_memory(pid):
        raw = subprocess.check_output([
            "nvidia-smi", "-i", "0",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits"
        ], text=True)

        for line in raw.splitlines():
            parts = line.split(",")

            if len(parts) == 2 and parts[0].strip() == str(pid):
                return int(parts[1].strip())

        return None

    def available_ram():
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024

        return 0

    try:
        if jobs:
            first = launch(jobs[0])

            if len(jobs) == 2:

                # Wait until the first worker has completed
                # at least one query, measuring actual GPU use.
                previous = len(done(jobs[0]))

                while first.poll() is None:

                    if len(done(jobs[0])) > previous:
                        break

                    time.sleep(5)

                if first.poll() not in (None, 0):
                    raise RuntimeError("Worker 0 failed")

                used = process_memory(first.pid)
                free = gpu_memory()
                ram = available_ram()

                print("GPU FREE MiB:", free, flush=True)
                print("WORKER GPU MiB:", used, flush=True)
                print("RAM AVAILABLE MiB:", ram, flush=True)

                if first.poll() is None and (
                    used is None
                    or free < used + 2048
                    or ram < 6144
                ):
                    print(
                        "INSUFFICIENT HEADROOM: SEQUENTIAL FALLBACK",
                        flush=True
                    )
                    assert first.wait() == 0

                launch(jobs[1])

        while processes:

            states = [p.poll() for p in processes]

            if any(s not in (0, None) for s in states):
                raise RuntimeError(f"Worker error: {states}")

            current = set(completed)

            for i in range(2):
                current |= done(parallel / f"worker_{i}")

            print(
                f"PARALLEL PROGRESS: {len(current)}/30",
                flush=True
            )

            if all(s == 0 for s in states):
                break

            time.sleep(15)

    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()

        for p in processes:
            p.wait()

    print("=== MERGE TILE CHECKPOINTS ===")

    target = work / "v75rep_tiles.csv"

    records = {}

    if target.exists():
        for r in pd.read_csv(target).to_dict("records"):
            records[r["group_id"]] = r

    for i, ids in enumerate(shards):

        if not ids:
            continue

        folder = parallel / f"worker_{i}"

        assert done(folder) == set(ids)

        df = pd.read_csv(folder / "v75rep_tiles.csv")

        for r in df.to_dict("records"):

            assert r["status"] == "ok"

            qid = r["group_id"]

            records[qid] = r

            shutil.copy2(
                folder / "tiling_boxes" / (qid + ".json"),
                work / "tiling_boxes" / (qid + ".json")
            )

    assert set(records) == set(eligible)

    assert all(
        r["status"] == "ok"
        for r in records.values()
    )

    tmp = target.with_suffix(".tmp")

    pd.DataFrame(list(records.values())).to_csv(
        tmp, index=False
    )

    tmp.replace(target)

assert done(work) == set(eligible)

print("ALL TILES COMPLETE: 30/30", flush=True)
print("START ORIGINAL QWEN GATE", flush=True)

subprocess.run(
    [sys.executable, "-u", str(source)],
    check=True
)
