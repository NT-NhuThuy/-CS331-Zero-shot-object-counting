import os
import sys
import json
import time
import shutil
import fcntl
import hashlib
import functools

from pathlib import Path

import torch
import live_unicount_generalized as g

rt = g.rt

SOURCE = Path(os.environ["BATCH"])
JOBROOT = Path(os.environ["JOBROOT"])

OUTPUT = JOBROOT / "outputs/feedback_batch"
OUTPUT.mkdir(parents=True, exist_ok=True)

ROSTER = OUTPUT / "roster.json"

OLD = "/mlcv1/WorkingSpace/Personal/core_baotg/"
NEW = "/data/work/core_baotg/mlcv1/"

def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False)
    )
    os.replace(tmp, p)

def ready(s):
    return all(
        os.access(s / name, os.R_OK)
        for name in [
            "request.json",
            "baseline.receipt.json",
            "decoder_features.npz",
            "acquire.receipt.json"
        ]
    )

def roster():
    if ROSTER.exists():
        return load(ROSTER)["query_ids"]

    ids = [
        s.name
        for s in sorted(SOURCE.glob("FSCQ_*"))
        if s.is_dir() and ready(s)
    ]

    assert ids, "No readable acquisitions"

    save(ROSTER, {
        "query_ids": ids,
        "count": len(ids),
        "profile": "WS165_FEEDBACK_NF4",
        "gt_used": False
    })

    return ids

def read_original(s):
    # Keep original receipt bytes unchanged.
    req = load(s / "request.json")

    mapped = Path(
        req["image_path"].replace(OLD, NEW)
    ).resolve()

    assert mapped.is_relative_to(
        (s / "images").resolve()
    )

    assert sha(mapped) == req["image_sha256"]

    original_request = g.request

    def source_request(session):
        if Path(session).resolve() == s.resolve():
            return req.copy()
        return original_request(session)

    # Relocate only request resolution while
    # retaining original receipt/hash validation.
    g.request = source_request

    try:
        base = g.read_stage(s, "baseline")
        acq = g.read_stage(s, "acquire")
    finally:
        g.request = original_request

    assert base["gt_used"] is False
    assert acq["gt_used"] is False

    return req, mapped, base, acq

def seconds(receipt):
    d = load(receipt)

    for key in (
        "seconds",
        "wall_seconds",
        "stage_seconds",
        "stage_wall_seconds"
    ):
        if isinstance(d.get(key), (int, float)):
            return float(d[key])

    raise RuntimeError(
        "Unknown timing field: " + str(list(d))
    )

def prepare(qid):
    src = SOURCE / qid
    dst = OUTPUT / qid

    if (dst / "handoff.json").is_file():
        g.read_stage(dst, "baseline")
        g.read_stage(dst, "acquire")
        return dst

    assert not dst.exists(), (
        f"Incomplete handoff exists: {dst}"
    )

    req, image, base, acq = read_original(src)

    dst.mkdir()
    (dst / "images").mkdir()
    (dst / "original_receipts").mkdir()

    for name in [
        "request.json",
        "baseline.receipt.json",
        "acquire.receipt.json"
    ]:
        shutil.copyfile(
            src / name,
            dst / "original_receipts" / name
        )

    local_image = dst / "images" / image.name

    shutil.copyfile(image, local_image)

    assert sha(local_image) == req["image_sha256"]

    shutil.copyfile(
        src / "decoder_features.npz",
        dst / "decoder_features.npz"
    )

    assert sha(dst / "decoder_features.npz") == sha(
        src / "decoder_features.npz"
    )

    req["image_path"] = str(local_image)

    save(dst / "request.json", req)

    g.request(dst)

    # Recreate receipt envelopes using the
    # original save function and unchanged evidence.
    g.save_stage(
        dst, "baseline", base,
        seconds(src / "baseline.receipt.json")
    )

    g.save_stage(
        dst, "acquire", acq,
        seconds(src / "acquire.receipt.json")
    )

    assert g.read_stage(dst, "baseline") == base
    assert g.read_stage(dst, "acquire") == acq

    save(dst / "handoff.json", {
        "query_id": qid,
        "source": str(src),
        "original_request_sha256": sha(
            src / "request.json"
        ),
        "original_baseline_sha256": sha(
            src / "baseline.receipt.json"
        ),
        "original_acquisition_sha256": sha(
            src / "acquire.receipt.json"
        ),
        "decoder_features_sha256": sha(
            dst / "decoder_features.npz"
        ),
        "image_sha256": req["image_sha256"],
        "relocated": True,
        "gt_used": False
    })

    return dst

def main():
    with (OUTPUT / "job.lock").open("a") as lock:
        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        rt.check_sources()

        print("SOURCE MANIFEST PASS", flush=True)

        ids = roster()

        print("ASSIGNED QUERIES:", len(ids), flush=True)

        free, total = torch.cuda.mem_get_info()

        # Leave headroom for the shared service.
        torch.cuda.set_per_process_memory_fraction(
            min(1.0, 14 * 2**30 / total),
            device=0
        )

        print("GPU FREE GiB:", free / 2**30, flush=True)
        print("ALLOCATOR CAP: 14 GiB", flush=True)

        rt.init_detector = functools.lru_cache(
            maxsize=1
        )(rt.init_detector)

        done = 0

        for i, qid in enumerate(ids, 1):
            print(
                "FEEDBACK:", i, "/", len(ids), qid,
                flush=True
            )

            s = prepare(qid)

            if g.receipt_path(s, "feedback").exists():
                g.read_stage(s, "feedback")
                done += 1
                continue

            g.execute_stage(s, "feedback")

            done += 1

            print(
                "WS165 PROGRESS:", done, "/", len(ids),
                flush=True
            )

        print("FEEDBACK BATCH COMPLETE:", done, flush=True)

if __name__ == "__main__":
    main()
