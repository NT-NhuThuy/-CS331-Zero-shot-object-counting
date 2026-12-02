import os
import json
import hashlib
import importlib.util

from pathlib import Path

work = Path(os.environ["WORK"])
probe = work / "native_probe"

zoc = Path(
    "/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC"
)

source = zoc / "external/CycleGRPO"

lock = json.loads(
    (probe / "runtime_lock.json").read_text()
)

manifest = json.loads(
    (probe / "native_source_manifest.json").read_text()
)

blockers = []
passed = []

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

def check(path, expected):

    path = Path(path)

    if not path.is_file():

        print("MISSING:", path)
        blockers.append(str(path))
        return

    if sha(path) != expected:

        print("HASH MISMATCH:", path)
        blockers.append(str(path))
        return

    print("HASH PASS:", path.name)
    passed.append(str(path))

print("=== 1. ORIGINAL ADAPTERS ===")

for name, expected in lock[
    "adapter_files_sha256"
].items():

    check(probe / name, expected)

print("\n=== 2. UPSTREAM CYCLEGRPO ===")

print("SOURCE DIRECTORY:", source)
print("EXISTS:", source.is_dir())

for name, expected in manifest[
    "source_files_sha256"
].items():

    check(source / name, expected)

vq_source = source / "projects/transformers/vq_sam2"

print("VQ SAM2 SOURCE EXISTS:", vq_source.is_dir())

if not vq_source.is_dir():
    blockers.append(str(vq_source))

print("\n=== 3. CYCLEGRPO MODEL ===")

model = Path(lock["model_dir"])

for name, expected in lock[
    "model_files_sha256"
].items():

    check(model / name, expected)

print("\n=== 4. SAMTOK AND SAM2 ===")

check(
    lock["vq_sam2_path"],
    lock["vq_sam2_sha256"]
)

check(
    lock["sam2_path"],
    lock["sam2_sha256"]
)

print("\n=== 5. PYTHON DEPENDENCIES ===")

for name in [
    "torch",
    "torchvision",
    "transformers",
    "hydra",
    "numpy",
    "PIL"
]:

    available = importlib.util.find_spec(name) is not None

    print(
        name,
        "FOUND" if available else "MISSING"
    )

    if not available:
        blockers.append("dependency:" + name)

print("\n=== 6. HISTORICAL SMOKE INPUTS ===")

smoke_missing = []

for name, key in [
    ("smoke_tasks.jsonl", "smoke_tasks_sha256"),
    ("cases_input.jsonl", "cases_input_sha256"),
    ("ownership_case_input.jsonl", "ownership_case_input_sha256"),
    ("smoke_budget.json", "smoke_budget_sha256")
]:

    p = probe / name

    if p.is_file() and sha(p) == lock[key]:

        print("HASH PASS:", name)

    else:

        print("MISSING OR MISMATCH:", name)
        smoke_missing.append(name)

report = {
    "status": (
        "HOLD_MISSING_NATIVE_RUNTIME"
        if blockers or smoke_missing
        else "FILE_PREFLIGHT_PASS"
    ),
    "verified_files": len(passed),
    "blockers": blockers,
    "historical_smoke_inputs_missing": smoke_missing,
    "historical_commit_verified": False,
    "native_inference_verified": False,
    "gpu_calls": 0,
    "downloads": 0
}

(work / "recovered_runtime_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n=== 7. FINAL REPORT ===")
print(json.dumps(report, indent=2))
print("\nRECOVERED RUNTIME PREFLIGHT COMPLETE")
