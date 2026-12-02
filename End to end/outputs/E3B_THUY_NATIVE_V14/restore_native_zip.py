import os
import ast
import json
import hashlib
import zipfile

from pathlib import Path

work = Path(os.environ["WORK"])
archive = Path(os.environ["HANDOFF"])
target = work / "native_probe"

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

print("=== 1. VERIFY HANDOFF ZIP ===")

assert archive.is_file(), archive

assert sha(archive.read_bytes()) == (
    "b56246703ce0ca5b22f292c052590521f"
    "38433a3765c26274d0c895635b2cf99"
)

print("ZIP SHA256 PASS")

with zipfile.ZipFile(archive) as z:

    assert z.testzip() is None

    print("ZIP CRC PASS")

    manifest = json.loads(
        z.read("HANDOFF_FILE_SHA256.json")
    )

    assert len(manifest["files"]) == 13

    restored = {}

    for name, meta in manifest["files"].items():

        assert Path(name).name == name

        raw = z.read(name)

        assert len(raw) == meta["bytes"]
        assert sha(raw) == meta["sha256"]

        if name.endswith(".py"):
            ast.parse(raw, filename=name)

        elif name.endswith(".json"):
            json.loads(raw)

        restored[name] = raw

        print("SOURCE HASH PASS:", name)

    for name in [
        "HANDOFF_FILE_SHA256.json",
        "SOURCE_PROVENANCE_AUDIT.md"
    ]:
        restored[name] = z.read(name)

print("\n=== 2. VERIFY HISTORICAL LOCK ===")

lock_raw = restored["runtime_lock.json"]

assert sha(lock_raw) == (
    "58bf9637ec4ae733d52c42bf7fe6c36567"
    "ea0b1651e82379c47acec02e5ceab7"
)

historical = work / "historical_runtime_lock.json"

if historical.exists():
    assert historical.read_bytes() == lock_raw

lock = json.loads(lock_raw)

assert len(lock["adapter_files_sha256"]) == 5

for name, expected in lock["adapter_files_sha256"].items():

    assert sha(restored[name]) == expected

    print("HISTORICAL ADAPTER PASS:", name)

assert sha(restored["smoke_budget.json"]) == (
    lock["smoke_budget_sha256"]
)

print("SMOKE BUDGET HASH PASS")

print("\n=== 3. RESTORE ORIGINAL SOURCE ===")

target.mkdir(exist_ok=True)

for name, raw in restored.items():

    p = target / name

    if p.exists():
        assert p.read_bytes() == raw, (
            "Existing file conflict", str(p)
        )

for name, raw in restored.items():

    p = target / name

    if not p.exists():

        with p.open("xb") as f:
            f.write(raw)

    assert p.read_bytes() == raw

    print("RESTORED:", name, len(raw), "bytes")

report = {
    "status": "NATIVE_SOURCE_RESTORED",
    "manifest_files_verified": 13,
    "historical_adapters_verified": 5,
    "restored_files": len(restored),
    "restored_bytes": sum(
        len(v) for v in restored.values()
    ),
    "native_runtime_reproduced": False,
    "new_gpu_calls": 0,
    "downloads": 0
}

(work / "native_source_restore_report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("\nNATIVE SOURCE RESTORE PASS")
