import os
import json
import hashlib
import zipfile

from pathlib import Path
from collections import defaultdict

freeze = Path(os.environ["FREEZE"])

archive = Path(os.environ["FSC_ARCHIVE"])

assert archive.is_file(), archive

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

with zipfile.ZipFile(archive) as z:

    roster_raw = z.read(
        "provenance/roster.jsonl"
    )

    assert sha_bytes(roster_raw) == (
        "bc28d3bc06e5286d639579301d73891f4"
        "a8cff4825e7208aaa7af2e8cd3bc3da"
    )

    old_manifest = json.loads(z.read(
        "provenance/experiment_manifest.json"
    ))

    old = [
        json.loads(line)
        for line in z.read(
            "results/predictions.jsonl"
        ).decode().splitlines()
        if line.strip()
    ]

roster = [
    json.loads(line)
    for line in roster_raw.decode().splitlines()
    if line.strip()
]

assert len(roster) == 1301

allowed = {
    "image_id",
    "query_id",
    "query_text",
    "image_path",
    "source_group_id"
}

def key(row):
    return row["image_id"], row["query_id"]

assert len({key(r) for r in roster}) == 1301

assert all(set(r) <= allowed for r in roster)

old_by_key = {
    key(r): r
    for r in old
}

assert len(old_by_key) == 1301
assert all(r["status"] == "SUCCESS" for r in old)
assert set(old_by_key) == {key(r) for r in roster}

images = Path(os.environ["FSC_IMAGES"]).resolve()

assert images.is_dir()

checked = {}

for row in roster:

    name = row["image_path"]

    if name not in checked:

        path = (images / name).resolve()

        assert path.is_relative_to(images)
        assert path.is_file(), path

        actual = sha_file(path)

        assert actual == old_manifest[
            "image_sha256"
        ][name], name

        checked[name] = actual

print("FSC1301 EXACT IMAGE HASH PASS:", len(checked))

(freeze / "fsc1301_roster.jsonl").write_bytes(
    roster_raw
)

# Smoke test selected using old baseline counts only.
# GT and labels.jsonl are not read.
groups = defaultdict(list)

for row in roster:

    n = old_by_key[key(row)]["baseline_count"]

    if n == 0:
        group = "zero"
    elif n == 1:
        group = "one"
    elif n <= 10:
        group = "small"
    elif n <= 100:
        group = "medium"
    else:
        group = "dense"

    groups[group].append(row)

selected = []

for name in (
    "zero", "one", "small", "medium", "dense"
):

    candidates = sorted(
        groups[name],
        key=lambda row: sha_bytes(
            (
                "R5_FIXED_SMOKE_V1|"
                + row["image_id"]
                + "|"
                + row["query_id"]
            ).encode()
        )
    )

    for row in candidates[:2]:

        selected.append(row)

        print(
            "SMOKE:",
            name,
            row["query_id"],
            "baseline:",
            old_by_key[key(row)]["baseline_count"]
        )

assert selected

with (freeze / "fsc_smoke_roster.jsonl").open("x") as f:

    for row in selected:
        f.write(json.dumps(row) + "\n")

report = {
    "full_roster_count": len(roster),
    "smoke_count": len(selected),
    "unique_images_hash_checked": len(checked),
    "roster_sha256": sha_bytes(roster_raw),
    "labels_loaded": False,
    "dataset_status": "EXPOSED_REFERENCE",
    "source": str(archive)
}

(freeze / "dataset_readiness.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))

print("FSC1301 ROSTER READY")
