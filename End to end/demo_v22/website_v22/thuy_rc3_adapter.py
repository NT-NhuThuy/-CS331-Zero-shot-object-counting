"""RC3 bridge; one session per existing GPU-locked member invocation."""
import hashlib
import json
import os
import sys
from pathlib import Path


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def run_rc3(args, image, work, new, src, save):
    root = src / "c3_thuy_rc3"
    manifest = json.loads((root / "runtime_manifest.json").read_text())
    for name, expected in manifest.items():
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected,
                "RC3_SOURCE_CHANGED " + name)
    sys.path.insert(0, str(root))
    from c3_thuy_final.session import verify_core
    from rc2_live import RC2
    from rc3_live import live_session
    verify_core()
    config = Path(os.environ.get("THUY_RC3_CONFIG", str(new / "configs/c3.rc3.gpu152.json")))
    deps = os.environ.get("THUY_RC3_DEPS")
    require(bool(deps), "Set THUY_RC3_DEPS to the validated RC3 verifier dependency directory")
    with live_session(), RC2(config, work / "evidence", verifier_pythonpath=deps, batch_size=8) as service:
        cold = service.start(new / "sources/reference/input.png", "keyboard keys")
        require((Path(cold["work_dir"]) / "rc3_p3b_receipt.json").is_file(), "RC3_WARMUP_ROUTE_MISSING")
        save(work / "startup.json", {"startup_wall_seconds": cold["startup_wall_seconds"], "work_dir": cold["work_dir"]})
        result = service.predict(image, args.query)
        g = result["global_before"]
        require(result["schema"] == "fqie-rc2-live-v1", "RC3_SCHEMA")
        require(g["origin"] == "fresh-neural-inference" and g["warmup"] is False, "RC3_ORIGIN")
        require(result["query"] == args.query and result["image_sha256"] == args.sha, "RC3_INPUT_MISMATCH")
        require(type(result["count"]) is int and result["count"] == len(result["instances"]), "RC3_COUNT")
        require(result["detector_forwards"] == 6, "RC3_DETECTOR_BUDGET")
        receipt = json.loads((Path(result["work_dir"]) / "rc3_p3b_receipt.json").read_text())
    save(work / "service_result.json", result)
    return {"count": result["count"], "startup_seconds": cold["startup_wall_seconds"],
            "inference_seconds": result["request_wall_seconds"], "boxes_xyxy_original": None,
            "evidence": result["work_dir"], "method_version": "rc3", "rc3_receipt": receipt}
