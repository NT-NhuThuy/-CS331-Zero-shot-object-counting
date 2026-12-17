import argparse
import hashlib
import json
import os
import runpy
import sys
import time
from pathlib import Path

NEW = Path(os.environ["NEW"]).resolve()
SRC = NEW / "sources/source"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(path, obj):
    with Path(path).open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def load(path):
    return json.loads(Path(path).read_text())


def run_c2(args, image, work):

    runpy.run_path(
        str(SRC / "c2_bert_compat_cli.py")
    )

    import c2_demo

    from c2_demo.service import (
        C2InferenceService,
        ServiceConfig
    )

    assert (SRC / "c2_p0").resolve() in (
        Path(c2_demo.__file__).resolve().parents
    )

    config = ServiceConfig(
        source_repo=NEW / "locked_notebooks",
        official_config=NEW / "configs/c2.gpu152.json",
        qwen_revision=(
            "ebb281ec70b05090aa6165b016eac8ec08e71b17"
        ),
        runs_root=work / "evidence",
        input_root=image.parent,
        policy="resident",
        strict_gpu_only=True,
        profiling_mode="full",
        cache_dir=Path(os.environ["HF_HUB_CACHE"]),
        offline=True,
        idle_timeout=300,
        request_timeout=1800
    )

    service = C2InferenceService(config)

    try:
        t = time.monotonic()

        startup = service.start()

        startup_seconds = time.monotonic() - t

        save(work / "startup.json", startup)

        assert startup["status"] == "READY", startup

        result = service.predict({
            "run_id": args.request_id,
            "image_path": str(image),
            "query": args.query,
            "query_id": "demo_" + args.request_id,
            "mode": "full-live"
        })

        save(work / "service_result.json", result)

        assert result["status"] == "COMPLETED_LIVE"
        assert result["gpu_only_verified"] is True
        assert result["effective_policy"] == "resident"

        evidence = load(
            Path(result["evidence_dir"]) /
            "prediction.json"
        )

        assert evidence["image_sha256"] == args.sha
        assert evidence["query"] == args.query
        assert evidence["gt_used_for_inference"] is False
        assert evidence["count"] == result["count"]

    finally:
        released = service.release()

        save(work / "release.json", released)

        assert released["status"] == "CLOSED"

    return {
        "count": result["count"],
        "startup_seconds": startup_seconds,
        "inference_seconds": result["elapsed_seconds"],
        "gpu_only_verified": True,
        "effective_policy": "resident",
        "boxes_xyxy_original": None,
        "evidence": result["evidence_dir"]
    }


def run_c3_v3(args, image, work):

    sys.path.insert(0, str(SRC))

    from c3_thuy_v3.session import PersistentFQIE

    with PersistentFQIE(
        NEW / "configs/c3.gpu152.json",
        work / "evidence",
        verifier_pythonpath=str(
            SRC / "c3_verifier_deps"
        ),
        batch_size=8
    ) as service:

        cold = service.start(
            NEW / "sources/reference/input.png",
            "keyboard keys"
        )

        save(work / "startup.json", {
            "startup_wall_seconds":
                cold["startup_wall_seconds"],
            "work_dir": cold["work_dir"]
        })

        result = service.predict(
            image,
            args.query
        )

        assert result["schema"] == "fqie-v3-live-v1"
        assert result["origin"] == "fresh-neural-inference"
        assert result["warmup"] is False
        assert result["query"] == args.query
        assert result["image_sha256"] == args.sha
        assert result["count"] == len(result["instances"])

    save(work / "service_result.json", result)

    return {
        "count": result["count"],
        "startup_seconds": cold["startup_wall_seconds"],
        "inference_seconds": result["request_wall_seconds"],
        "boxes_xyxy_original": None,
        "evidence": result["work_dir"]
    }


def run_c3(args, image, work):
    version = os.environ.get("THUY_METHOD_VERSION", "v3")
    if version == "v3":
        return dict(run_c3_v3(args, image, work), method_version="v3")
    if version != "rc3":
        raise ValueError("Unknown THUY_METHOD_VERSION: " + version)
    from thuy_rc3_adapter import run_rc3
    return run_rc3(args, image, work, NEW, SRC, save)

def main():

    p = argparse.ArgumentParser()

    p.add_argument("--method", choices=["loc", "thuy"],
                   required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--query", required=True)
    p.add_argument("--sha", required=True)
    p.add_argument("--request-id", required=True)
    p.add_argument("--work", required=True)

    args = p.parse_args()

    image = Path(args.image).resolve()
    work = Path(args.work).resolve()

    assert image.is_file()
    assert sha(image) == args.sha
    assert args.query.strip()
    assert len(args.query) <= 160
    assert not any(c in args.query for c in "\r\n")

    assert work.is_relative_to(
        NEW / "website_v22"
    )

    work.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()

    if args.method == "loc":
        result = run_c2(args, image, work)
    else:
        result = run_c3(args, image, work)

    assert type(result["count"]) is int
    assert result["count"] >= 0

    result.update({
        "status": "COMPLETE",
        "method": args.method,
        "request_id": args.request_id,
        "image_sha256": args.sha,
        "query": args.query,
        "runtime_seconds": time.monotonic() - started
    })

    save(work / "response.json", result)

    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
