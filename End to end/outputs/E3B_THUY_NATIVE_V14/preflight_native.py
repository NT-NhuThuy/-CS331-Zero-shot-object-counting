import os
import json
import hashlib
from pathlib import Path

work = Path(os.environ["WORK"])

zoc = Path(
    "/mlcv1/WorkingSpace/Personal/core_baotg/thuy/ZOC"
)

cap = zoc / (
    "target_aware_counting/output/"
    "cyclegrpo_capability_probe_20261027_v1"
)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

lock_path = work / "historical_runtime_lock.json"

assert sha(lock_path) == (
    "58bf9637ec4ae733d52c42bf7fe6c36567"
    "ea0b1651e82379c47acec02e5ceab7"
)

lock = json.loads(lock_path.read_text())

blockers = []
verified = []

def check(path, expected=None):

    path = Path(path)

    if not path.is_file():

        print("MISSING:", path)
        blockers.append(str(path))
        return

    if expected is not None:

        actual = sha(path)

        if actual != expected:

            print("HASH MISMATCH:", path)
            blockers.append(str(path))
            return

    print(
        "PASS:", path.name,
        f"({path.stat().st_size / 1024**2:.2f} MiB)"
    )

    verified.append(str(path))

print("=== 1. NATIVE ADAPTER SOURCE ===")

print("CAP DIRECTORY:", cap)
print("CAP EXISTS:", cap.exists())

for name, expected in lock[
    "adapter_files_sha256"
].items():

    check(cap / name, expected)

check(cap / "runtime_gate.py")

check(
    cap / "runtime_lock.json",
    sha(lock_path)
)

print("\n=== 2. CYCLEGRPO MODEL ===")

model = Path(lock["model_dir"])

print("MODEL DIRECTORY:", model)

for name, expected in lock[
    "model_files_sha256"
].items():

    check(model / name, expected)

print("\n=== 3. SAMTOK AUXILIARY WEIGHTS ===")

check(
    lock["vq_sam2_path"],
    lock["vq_sam2_sha256"]
)

check(
    lock["sam2_path"],
    lock["sam2_sha256"]
)

print("\n=== 4. REPORT ===")

report = {
    "status": (
        "NATIVE_ASSETS_READY"
        if not blockers
        else "HOLD_MISSING_NATIVE_ASSETS"
    ),
    "verified_files": len(verified),
    "blockers": blockers,
    "model_repo": lock["model_repo"],
    "model_revision": lock["model_revision"],
    "new_gpu_calls": 0
}

(work / "native_preflight.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

if blockers:

    print("\nHOLD: DO NOT DOWNLOAD OR LOAD GPU YET")

else:

    print("\nNATIVE ASSETS READY")
