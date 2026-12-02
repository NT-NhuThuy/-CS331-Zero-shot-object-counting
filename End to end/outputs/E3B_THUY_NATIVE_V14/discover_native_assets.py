import os
import json
import hashlib
import zipfile
from pathlib import Path

work = Path(os.environ["WORK"])
base = Path(os.environ["ROOT"]).parent.parent

thuy = base / "thuy"
zoc = thuy / "ZOC"

lock = json.loads(
    (work / "historical_runtime_lock.json").read_text()
)

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

print("=== 1. CHECK DISK ===")
os.system(f'df -h "{work}" "$HOME"')

print("\n=== 2. CHECK HUGGINGFACE CACHES ===")

caches = {
    Path.home() / ".cache/huggingface/hub",
    zoc / "checkpoints",
    thuy / ".cache/huggingface/hub",
    base / "thu/checkpoints",
    Path(os.environ.get(
        "HF_HOME", str(Path.home() / ".cache/huggingface")
    )) / "hub"
}

if os.environ.get("HF_HUB_CACHE"):
    caches.add(Path(os.environ["HF_HUB_CACHE"]))

model_dirs = set()

for folder in sorted(caches):

    print("CHECK:", folder)

    if not folder.exists():
        continue

    for pattern in [
        "*CycleGRPO*",
        "*cyclegrpo*",
        "*SAMTok*",
        "*samtok*"
    ]:

        for p in folder.glob(pattern):

            print("FOUND:", p)

            if p.is_dir():

                model_dirs.add(p)

                for s in p.glob("snapshots/*"):
                    if s.is_dir():
                        model_dirs.add(s)

                for s in p.iterdir():
                    if s.is_dir():
                        model_dirs.add(s)

print("\n=== 3. CHECK MODEL HASHES ===")

for folder in sorted(model_dirs):

    config = folder / "config.json"

    if not config.is_file():
        continue

    if sha(config) != lock["model_files_sha256"]["config.json"]:
        continue

    print("CANDIDATE MODEL:", folder)

    passed = 0

    for name, expected in lock["model_files_sha256"].items():

        p = folder / name

        if p.is_file() and sha(p) == expected:
            print("HASH PASS:", name)
            passed += 1
        else:
            print("MISSING OR MISMATCH:", name)

    print(
        "MODEL FILES VERIFIED:",
        passed, "/", len(lock["model_files_sha256"])
    )

print("\n=== 4. CHECK ORIGINAL ADAPTER SOURCE ===")

names = set(lock["adapter_files_sha256"])
names.update([
    "runtime_gate.py",
    "runtime_lock.json"
])

roots = [
    thuy / "tmp/handoff",
    zoc / "target_aware_counting/output",
    thuy / "UNICOUNT_V2_RUN/legacy/thuy"
]

prune = {
    ".git", ".venv", "__pycache__",
    "images", "tiles", "crops", "pool",
    "captures", "checkpoints", "data",
    "node_modules"
}

for folder in roots:

    if not folder.exists():
        continue

    print("SEARCH:", folder, flush=True)

    for current, dirs, files in os.walk(folder):

        dirs[:] = [
            d for d in dirs
            if d not in prune
        ]

        for name in set(files) & names:

            p = Path(current) / name

            expected = lock[
                "adapter_files_sha256"
            ].get(name)

            status = (
                "HASH PASS"
                if expected and sha(p) == expected
                else "FOUND_UNVERIFIED"
            )

            print(status, p, flush=True)

print("\n=== 5. CHECK EXISTING HANDOFF ARCHIVES ===")

handoff = thuy / "tmp/handoff"

if handoff.exists():

    for archive in sorted(handoff.glob("*.zip")):

        try:
            with zipfile.ZipFile(archive) as z:

                for member in z.namelist():

                    name = Path(member).name

                    if name not in names:
                        continue

                    expected = lock[
                        "adapter_files_sha256"
                    ].get(name)

                    if expected:

                        digest = hashlib.sha256(
                            z.read(member)
                        ).hexdigest()

                        status = (
                            "HASH PASS"
                            if digest == expected
                            else "HASH MISMATCH"
                        )
                    else:
                        status = "FOUND_UNVERIFIED"

                    print(
                        status,
                        archive.name,
                        member
                    )

        except zipfile.BadZipFile:
            print("BAD ZIP:", archive)

print("\nNEW GPU CALLS: 0")
print("DOWNLOADS: 0")
print("NATIVE ASSET DISCOVERY COMPLETE")
