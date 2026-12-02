import os
import io
import sys
import ast
import json
import base64
import hashlib
import zipfile
from pathlib import Path

work = Path(os.environ["WORK"])
target = work / "native_probe"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

print("=== 1. DECODE HANDOFF IN RAM ===")

encoded = b"".join(sys.stdin.buffer.read().split())

raw = base64.b64decode(encoded, validate=True)

expected_zip = (
    "b56246703ce0ca5b22f292c052590521f"
    "38433a3765c26274d0c895635b2cf99"
)

assert sha(raw) == expected_zip, "ZIP SHA256 mismatch"

print("ZIP SHA256 PASS")

with zipfile.ZipFile(io.BytesIO(raw)) as z:

    assert z.testzip() is None

    print("ZIP CRC PASS")

    manifest = json.loads(
        z.read("HANDOFF_FILE_SHA256.json")
    )

    assert len(manifest["files"]) == 13

    restored = {}

    for name, meta in manifest["files"].items():

        assert Path(name).name == name

        content = z.read(name)

        assert len(content) == meta["bytes"]
        assert sha(content) == meta["sha256"]

        if name.endswith(".py"):
            ast.parse(content, filename=name)

        if name.endswith(".json"):
            json.loads(content)

        restored[name] = content

        print("SOURCE HASH PASS:", name)

    for name in [
        "HANDOFF_FILE_SHA256.json",
        "SOURCE_PROVENANCE_AUDIT.md"
    ]:
        restored[name] = z.read(name)

print("\n=== 2. VERIFY HISTORICAL V14B LOCK ===")

lock_raw = restored["runtime_lock.json"]

assert sha(lock_raw) == (
    "58bf9637ec4ae733d52c42bf7fe6c36567"
    "ea0b1651e82379c47acec02e5ceab7"
)

historical = work / "historical_runtime_lock.json"

if historical.exists():

    assert historical.read_bytes() == lock_raw

    print("PREVIOUS RUNTIME LOCK MATCH")

lock = json.loads(lock_raw)

assert len(lock["adapter_files_sha256"]) == 5

for name, expected in lock["adapter_files_sha256"].items():

    assert sha(restored[name]) == expected

    print("HISTORICAL ADAPTER PASS:", name)

assert sha(restored["smoke_budget.json"]) == (
    lock["smoke_budget_sha256"]
)

print("SMOKE BUDGET HASH PASS")

print("\n=== 3. RESTORE ORIGINAL FILES ===")

target.mkdir(exist_ok=True)

# Validate every existing file before writing anything.
for name, content in restored.items():

    path = target / name

    if path.exists():

        assert path.read_bytes() == content, (
            "Existing file conflict", str(path)
        )

for name, content in restored.items():

    path = target / name

    if not path.exists():

        with path.open("xb") as f:
            f.write(content)

    assert path.read_bytes() == content

    print("RESTORED:", name, len(content), "bytes")

report = {
    "status": "NATIVE_SOURCE_RESTORED",
    "source_zip_sha256": expected_zip,
    "historical_runtime_lock_sha256": sha(lock_raw),
    "manifest_files_verified": 13,
    "historical_adapters_verified": 5,
    "restored_files": len(restored),
    "restored_bytes": sum(
        len(b) for b in restored.values()
    ),
    "native_runtime_reproduced": False,
    "new_gpu_calls": 0,
    "model_downloads": 0,
    "zip_saved_to_disk": False
}

(work / "native_source_restore_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\n=== 4. RESTORE REPORT ===")

print(json.dumps(report, indent=2))

print("\nNATIVE SOURCE RESTORE PASS")
