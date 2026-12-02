import os
import sys
import json
import time
import math
import hashlib
import subprocess

from pathlib import Path

work = Path(os.environ["WORK"])

manifest = json.loads(
    (work / "benchmark_manifest.json").read_text()
)

source_path = work / "run_full_v7.py"
input_path = work / "pilot_inputs.jsonl"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

assert sha(source_path.read_bytes()) == (
    manifest["full_runner_sha256"]
)

assert sha(input_path.read_bytes()) == (
    manifest["inputs_sha256"]
)

rows = [
    json.loads(s)
    for s in input_path.read_text().splitlines()
    if s.strip()
]

assert len(rows) == 1301

evidence = work / "evidence"
evidence.mkdir(exist_ok=True)

def completed():
    return sum(
        (evidence / (r["query_id"] + ".json")).exists()
        for r in rows
    )

pending = [
    r for r in rows
    if not (
        evidence / (r["query_id"] + ".json")
    ).exists()
]

initial = completed()

print("ALREADY COMPLETED:", initial, flush=True)
print("REMAINING:", len(pending), flush=True)

if pending:

    parallel = work / (
        "parallel_" + time.strftime("%Y%m%d_%H%M%S")
    )

    parallel.mkdir()

    # Reuse original successful runner.
    # Change roster size and stop after Qwen phase.
    source = source_path.read_text()

    replacements = [
        (
            "assert len(rows) == 1301",
            "assert len(rows) > 0"
        ),
        (
            'print("QWEN EVIDENCE COMPLETE")',
            'print("QWEN EVIDENCE COMPLETE")\n'
            'raise SystemExit(0)'
        )
    ]

    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new, 1)

    compile(source, "qwen_worker.py", "exec")

    script = parallel / "qwen_worker.py"
    script.write_text(source)

    # Balance estimated contact-sheet workload.
    shards = [[], []]
    costs = [0, 0]

    def cost(row):
        return math.ceil(
            min(row["baseline_count"], 80) / 12
        ) + 2

    for row in sorted(
        pending, key=cost, reverse=True
    ):
        i = min(range(2), key=lambda j: costs[j])
        shards[i].append(row)
        costs[i] += cost(row)

    jobs = []

    for i, shard in enumerate(shards):

        if not shard:
            continue

        shard.sort(key=lambda r: r["query_id"])

        folder = parallel / f"worker_{i}"
        folder.mkdir()

        # Shared evidence, disjoint query IDs.
        (folder / "evidence").symlink_to(
            evidence.resolve(),
            target_is_directory=True
        )

        (folder / "pilot_inputs.jsonl").write_text(
            "".join(
                json.dumps(r) + "\n"
                for r in shard
            )
        )

        jobs.append((folder, shard))

        print(
            f"WORKER {i}:",
            len(shard), "queries",
            "| Estimated load:", costs[i],
            flush=True
        )

    processes = []
    t0 = time.monotonic()

    def launch(folder):

        env = dict(os.environ)
        env["WORK"] = str(folder)

        with (folder / "worker.log").open("w") as log:

            proc = subprocess.Popen(
                [sys.executable, "-u", str(script)],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT
            )

        processes.append(proc)

        print(
            "STARTED:", folder.name,
            "PID:", proc.pid,
            flush=True
        )

        return proc

    try:

        first = launch(jobs[0][0])

        if len(jobs) == 2:

            # Wait for first worker to finish loading.
            first_ids = {
                r["query_id"] for r in jobs[0][1]
            }

            while first.poll() is None:

                if any(
                    (evidence / (qid + ".json")).exists()
                    for qid in first_ids
                ):
                    break

                time.sleep(5)

            if first.poll() not in (None, 0):
                raise RuntimeError("Worker 0 failed")

            # Safety check before loading second model.
            free = int(
                subprocess.check_output([
                    "nvidia-smi",
                    "-i", "0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits"
                ], text=True).strip()
            )

            print("GPU FREE MiB:", free, flush=True)

            if first.poll() is None and free < 11500:

                print(
                    "Insufficient headroom. "
                    "Using sequential workers safely.",
                    flush=True
                )

                assert first.wait() == 0

            launch(jobs[1][0])

        while True:

            states = [p.poll() for p in processes]

            if any(s not in (None, 0) for s in states):
                raise RuntimeError(
                    f"Worker failure: {states}"
                )

            n = completed()

            elapsed = time.monotonic() - t0
            speed = (n-initial) / max(elapsed, 1)

            print(
                f"PARALLEL PROGRESS: {n}/1301"
                f" | {speed*60:.2f} queries/min",
                flush=True
            )

            if all(s == 0 for s in states):
                break

            time.sleep(20)

    finally:

        for p in processes:
            if p.poll() is None:
                p.terminate()

        for p in processes:
            if p.poll() is None:
                p.wait()

assert completed() == 1301

print("ALL QWEN EVIDENCE COMPLETE", flush=True)

# Original runner skips completed Qwen evidence
# and continues with native negative feedback.
print("START ORIGINAL NEGATIVE FEEDBACK", flush=True)

subprocess.run(
    [sys.executable, "-u", str(source_path)],
    env=dict(os.environ),
    check=True
)
