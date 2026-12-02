import os
import json
import shutil
import functools
import fcntl
from pathlib import Path

import torch
import run_feedback_ws165 as migration
import e84_qwen_4bit_pilot as nf4

g = migration.g
rt = g.rt

JOBROOT = Path(os.environ["JOBROOT"])
SOURCE = Path(os.environ["BATCH"])
OUTPUT = JOBROOT / "outputs/feedback_batch"

OUTPUT.mkdir(parents=True, exist_ok=True)

manifest = migration.load(
    JOBROOT / "outputs/handoff_1301.json"
)

assert manifest["total_queries"] == 1301
assert manifest["profile"] == "QWEN_V7_NF4_GPU_V1"
assert manifest["gt_used"] is False

IDS = manifest["pending_acquisition"]

assert len(IDS) == len(set(IDS))
assert len(IDS) + len(
    manifest["completed_acquisition"]
) == 1301

sha = migration.sha
save = migration.save
load = migration.load


def copy_verified(src, dst):

    expected = sha(src)

    if dst.exists():
        assert sha(dst) == expected, dst
        return

    tmp = dst.with_name(dst.name + ".tmp")

    shutil.copyfile(src, tmp)

    assert sha(tmp) == expected, src

    os.replace(tmp, dst)


def prepare_baseline(qid):

    src = SOURCE / qid
    dst = OUTPUT / qid

    # Detect unexpected writes from the old server.
    assert not (
        src / "acquire.receipt.json"
    ).exists(), f"Source changed after handoff: {qid}"

    req = load(src / "request.json")

    assert req["query_id"] == qid

    image = Path(
        req["image_path"].replace(
            migration.OLD,
            migration.NEW
        )
    ).resolve()

    assert image.is_relative_to(
        (src / "images").resolve()
    )

    assert sha(image) == req["image_sha256"]

    original_request = g.request

    def source_request(session):

        if Path(session).resolve() == src.resolve():
            return req.copy()

        return original_request(session)

    g.request = source_request

    try:
        base = g.read_stage(src, "baseline")
    finally:
        g.request = original_request

    assert base["gt_used"] is False

    dst.mkdir(exist_ok=True)
    (dst / "images").mkdir(exist_ok=True)
    (dst / "original_receipts").mkdir(exist_ok=True)

    for name in [
        "request.json",
        "baseline.receipt.json"
    ]:

        copy_verified(
            src / name,
            dst / "original_receipts" / name
        )

    copy_verified(
        src / "decoder_features.npz",
        dst / "decoder_features.npz"
    )

    local_image = dst / "images" / image.name

    copy_verified(image, local_image)

    req["image_path"] = str(local_image)

    request_file = dst / "request.json"

    if request_file.exists():
        assert load(request_file) == req
    else:
        save(request_file, req)

    g.request(dst)

    if not g.receipt_path(dst, "baseline").exists():

        g.save_stage(
            dst,
            "baseline",
            base,
            migration.seconds(
                src / "baseline.receipt.json"
            )
        )

    assert g.read_stage(dst, "baseline") == base

    return dst


def main():

    with (OUTPUT / "job.lock").open("a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        rt.check_sources()

        print("SOURCE MANIFEST PASS", flush=True)

        free, total = torch.cuda.mem_get_info()

        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 6 * 2**30 / total),
            device=0
        )

        print("GPU FREE GiB:", free / 2**30, flush=True)
        print("ACQUIRE ALLOCATOR CAP: 6 GiB", flush=True)

        # Reuse original NF4 profile.
        # Keep Qwen loaded across queries.
        g.load_loc_qwen = functools.lru_cache(
            maxsize=1
        )(nf4.load_quantized)

        print(
            "PENDING ACQUISITIONS:",
            len(IDS),
            flush=True
        )

        done = 0

        for i, qid in enumerate(IDS, 1):

            print(
                "ACQUIRE:", i, "/", len(IDS), qid,
                flush=True
            )

            session = prepare_baseline(qid)

            receipt = g.receipt_path(
                session, "acquire"
            )

            if receipt.exists():

                g.read_stage(session, "acquire")

            else:

                g.execute_stage(
                    session, "acquire"
                )

            result = g.read_stage(
                session, "acquire"
            )

            assert result["gt_used"] is False

            handoff = {
                "query_id": qid,
                "source": str(SOURCE / qid),
                "original_request_sha256": sha(
                    SOURCE / qid / "request.json"
                ),
                "original_baseline_sha256": sha(
                    SOURCE / qid / "baseline.receipt.json"
                ),
                "local_acquisition_sha256": sha(receipt),
                "decoder_features_sha256": sha(
                    session / "decoder_features.npz"
                ),
                "acquisition_origin": "LIVE_WS165",
                "profile": manifest["profile"],
                "gt_used": False
            }

            handoff_path = session / "handoff.json"

            if handoff_path.exists():
                assert load(handoff_path) == handoff
            else:
                save(handoff_path, handoff)

            done += 1

            print(
                "WS165 ACQUIRE PROGRESS:",
                done, "/", len(IDS),
                flush=True
            )

            print(
                "GLOBAL ACQUIRE PROGRESS:",
                len(manifest["completed_acquisition"]) + done,
                "/ 1301",
                flush=True
            )

        print(
            "ALL PENDING ACQUISITIONS COMPLETE",
            flush=True
        )


if __name__ == "__main__":
    main()
