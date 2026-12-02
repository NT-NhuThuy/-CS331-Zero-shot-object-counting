import os
import json
import hashlib
import sys
import importlib.metadata

from pathlib import Path

root = Path(os.environ["ROOT"])
freeze = Path(os.environ["FREEZE"])

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()

preconditions = [
    (
        "R4D2",
        "r4d2_report.json",
        "PASS_LIVE_EXPERIMENTAL_FEATURE_ROUTING"
    ),
    (
        "R4E",
        "r4e_report.json",
        "PASS_TARGETED_MULTISCALE_RECOVERY"
    ),
    (
        "R4F",
        "r4f_report.json",
        "PASS_ENGINEERING_RECONCILIATION"
    )
]

paths = set()

for env, name, expected in preconditions:

    p = Path(os.environ[env]) / name

    report = json.loads(p.read_text())

    assert report["status"] == expected
    assert report["gt_used"] is False

    paths.add(p)

    print("PRECONDITION PASS:", env)

paths.update((root / "src").rglob("*.py"))

paths.update([
    root / "deploy/run_batch.py",
    Path(os.environ["CONFIG"]),
    Path(os.environ["LAUNCHER"])
])

stage_files = {
    "R34": [
        "source/thu_t08_original.py",
        "source/policy.json"
    ],
    "C3": [
        "c3_bridge.py",
        "original/safe_iic.py",
        "original/bidirectional_evidence_controller.py",
        "original/freeze_bidirectional_decisions.py"
    ],
    "R37": ["launch_c3_live.py"],
    "R4A": [
        "active_adapter.py",
        "launch_active.py"
    ],
    "R4B": [
        "c1_live.py",
        "launch_shared.py"
    ],
    "R4D": ["feature_policy.py"],
    "R4D2": ["launch_feature_routing.py"],
    "R4E": [
        "c1_live.py",
        "recovery_policy.py",
        "launch_r4e.py"
    ],
    "R4F": ["joint_reconciliation.py"]
}

for env, names in stage_files.items():

    for name in names:

        paths.add(
            Path(os.environ[env]) / name
        )

paths.update(freeze.glob("*.py"))

paths.update([
    freeze / "env.sh",
    freeze / "fsc1301_roster.jsonl",
    freeze / "fsc_smoke_roster.jsonl",
    freeze / "dataset_readiness.json"
])

files = {
    str(p): sha(p)
    for p in sorted(paths)
}

assert files[
    str(Path(os.environ["CONFIG"]))
] == (
    "7e8156097344ccbd2f1bb4593bb95dce"
    "bbf00817d6ca83f30907c81fdb1096e7"
)

packages = [
    "torch",
    "torchvision",
    "transformers",
    "timm",
    "numpy",
    "pandas",
    "pillow"
]

manifest = {
    "version": "UNICOUNT_ENGINEERING_V1",
    "files": files,
    "python": sys.version,
    "packages": {
        p: importlib.metadata.version(p)
        for p in packages
    },
    "qwen_revision": os.environ["QWEN_REVISION"],
    "budget": {
        "max_steps": 10,
        "qwen_action_slots": 4,
        "recovery_views": 2,
        "recovery_detector_forwards": 4
    },
    "outputs": [
        "baseline_count",
        "strict_count",
        "evaluation_fallback_count",
        "fqie_count",
        "engineering_count_experimental"
    ],
    "g0": "HOLD",
    "calibration_used": False,
    "research_final_certified": False,
    "full_v75_parity": False,
    "operational_count_correction_authorized": False,
    "evaluation_dataset": "FSC147_TEST_PLUS_ABSENT111",
    "evaluation_status": "EXPOSED_REFERENCE"
}

out = freeze / "freeze_manifest.json"

with out.open("x") as f:
    json.dump(manifest, f, indent=2)

print("FROZEN FILES:", len(files))
print("FREEZE SHA256:", sha(out))
print("UNICOUNT ENGINEERING V1 SOURCE FREEZE PASS")
