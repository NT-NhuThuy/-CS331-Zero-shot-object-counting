import os
import sys
import json
import math
import csv
import fcntl
import functools
import subprocess

from pathlib import Path

import run_feedback_ws165 as migration

g = migration.g
rt = g.rt

JOBROOT = Path(os.environ["JOBROOT"])
E7 = Path(os.environ["E7"])

OUTPUT = JOBROOT / "outputs/feedback_batch"

manifest = migration.load(
    JOBROOT / "outputs/handoff_1301.json"
)

OLD_IDS = manifest["completed_acquisition"]
NEW_IDS = manifest["pending_acquisition"]

IDS = sorted(OLD_IDS + NEW_IDS)
OLD_SET = set(OLD_IDS)

assert len(IDS) == len(set(IDS)) == 1301
assert not OLD_SET.intersection(NEW_IDS)
assert manifest["gt_used"] is False
assert manifest["profile"] == "QWEN_V7_NF4_GPU_V1"

STAGE = sys.argv[1]

assert STAGE in {
    "feedback",
    "gate",
    "thu",
    "native",
    "evaluate"
}


def sessions():

    for qid in IDS:

        session = OUTPUT / qid

        if qid in OLD_SET:
            session = migration.prepare(qid)

        assert session.is_dir(), session

        g.request(session)
        g.read_stage(session, "baseline")
        g.read_stage(session, "acquire")

        yield session


def execute(session, stage):

    receipt = g.receipt_path(session, stage)

    if receipt.exists():

        g.read_stage(session, stage)

        print(
            "RESUME SKIP:",
            stage,
            session.name,
            flush=True
        )

        return

    g.execute_stage(session, stage)
    g.read_stage(session, stage)


def early_exit(session):

    base = g.read_stage(
        session, "baseline"
    )

    loc = g.read_stage(
        session, "gate"
    )

    return loc["count"] != base["count"]


def finish(session):

    path = session / "final_result.json"

    if not path.exists():
        g.finish(session)

    result = migration.load(path)

    assert result["query_id"] == session.name
    assert result["gt_used"] is False
    assert result["full_pipeline_complete"] is True

    return result


def evaluate():

    rows = []

    # Validate and freeze all predictions
    # before accessing ground truth.

    for session in sessions():

        result = finish(session)

        rows.append(result)

    assert len(rows) == 1301

    assert len({
        d["query_id"] for d in rows
    }) == 1301

    pred_file = (
        JOBROOT /
        "outputs/full_live_predictions_1301.jsonl"
    )

    tmp = pred_file.with_suffix(".tmp")

    with tmp.open("w") as f:

        for d in rows:

            f.write(
                json.dumps(
                    d,
                    ensure_ascii=False,
                    allow_nan=False
                ) + "\n"
            )

    os.replace(tmp, pred_file)

    prediction_sha = migration.sha(
        pred_file
    )

    print(
        "PREDICTIONS FROZEN:",
        prediction_sha,
        flush=True
    )

    # Ground truth only for evaluation.

    reference = (
        E7 /
        "FULL_EVALUATION_1301/paired_results_1301.csv"
    )

    with reference.open() as f:

        ref = list(
            csv.DictReader(f)
        )

    gt = {
        r["query_id"]: int(float(r["gt"]))
        for r in ref
    }

    assert len(ref) == len(gt) == 1301
    assert set(gt) == set(IDS)

    def metrics(field):

        pairs = [
            (
                gt[d["query_id"]],
                int(d[field])
            )
            for d in rows
        ]

        errors = [
            abs(y - p)
            for y, p in pairs
        ]

        present = [
            (y, p)
            for y, p in pairs
            if y > 0
        ]

        absent = [
            (y, p)
            for y, p in pairs
            if y == 0
        ]

        n = len(pairs)

        return {
            "n": n,

            "MAE": sum(errors) / n,

            "RMSE": math.sqrt(
                sum(e * e for e in errors) / n
            ),

            "P_MAE": sum(
                abs(y - p)
                for y, p in present
            ) / len(present),

            "A_MAE": sum(
                abs(y - p)
                for y, p in absent
            ) / len(absent),

            "AZA": sum(
                p == 0
                for y, p in absent
            ) / len(absent),

            "FZR_positive": sum(
                p == 0
                for y, p in present
            ) / len(present),

            "Exact_Accuracy": sum(
                y == p
                for y, p in pairs
            ) / n
        }

    result = {
        "baseline": metrics("baseline"),

        "unicount_v2": metrics(
            "final_unicount_count"
        ),

        "predictions_sha256": prediction_sha,

        "ground_truth_source_sha256":
            migration.sha(reference),

        "inference_gt_used": False,

        "independent_benchmark": False,

        "profile": "WS165_NF4_RESUME"
    }

    migration.save(
        JOBROOT / "outputs/full_live_metrics.json",
        result
    )

    print(
        json.dumps(result, indent=2),
        flush=True
    )

    print(
        "FULL LIVE EVALUATION 1301 PASS",
        flush=True
    )


def main():

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    with (OUTPUT / "job.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        rt.check_sources()

        print(
            "SOURCE MANIFEST PASS",
            flush=True
        )

        print(
            "FULL PIPELINE STAGE:",
            STAGE,
            flush=True
        )

        if STAGE == "evaluate":

            evaluate()

            return

        if STAGE in {"feedback", "gate"}:

            import torch

            free, total = torch.cuda.mem_get_info()

            cap = (
                14 if STAGE == "feedback"
                else 6
            )

            torch.cuda.set_per_process_memory_fraction(
                min(1.0, cap * 2**30 / total),
                device=0
            )

            print(
                "GPU CAP GiB:",
                cap,
                flush=True
            )

        if STAGE == "feedback":

            rt.init_detector = functools.lru_cache(
                maxsize=1
            )(rt.init_detector)

        elif STAGE == "gate":

            import e84_qwen_4bit_pilot as nf4

            g.load_loc_qwen = functools.lru_cache(
                maxsize=1
            )(nf4.load_quantized)

        done = 0
        skipped = 0

        for session in sessions():

            print(
                "QUERY:",
                session.name,
                "| STAGE:",
                STAGE,
                flush=True
            )

            if STAGE == "feedback":

                execute(
                    session,
                    "feedback"
                )

            elif STAGE == "gate":

                execute(
                    session,
                    "gate"
                )

                if early_exit(session):

                    finish(session)

            elif STAGE == "thu":

                if early_exit(session):

                    skipped += 1

                else:

                    execute(
                        session,
                        "thu"
                    )

            elif STAGE == "native":

                if early_exit(session):

                    finish(session)

                    skipped += 1

                else:

                    g.read_stage(
                        session,
                        "thu"
                    )

                    receipt = g.receipt_path(
                        session,
                        "native"
                    )

                    if not receipt.exists():

                        subprocess.run(
                            [
                                sys.executable,
                                "-u",
                                str(JOBROOT / "scripts/ws165_runtime_fix.py"),
                                str(session),
                                "native"
                            ],
                            check=True
                        )

                    g.read_stage(
                        session,
                        "native"
                    )

                    finish(session)

            done += 1

            print(
                "FULL PROGRESS:",
                STAGE,
                done, "/ 1301",
                "| early exits:",
                skipped,
                flush=True
            )

        assert done == 1301

        print(
            "STAGE COMPLETE:",
            STAGE,
            flush=True
        )


if __name__ == "__main__":

    main()
