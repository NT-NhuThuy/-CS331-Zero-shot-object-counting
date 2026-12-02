#!/usr/bin/env python3
"""CPU-only lock validation; never downloads or loads model weights."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

from prepare_manifest import HERE

SOURCE = HERE.parents[2] / "external/CycleGRPO"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def valid_hash(value) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def inspect_lock(path: Path) -> dict:
    lock = json.loads(path.read_text())
    blockers = []
    for module in ("torch", "torchvision", "transformers", "hydra", "numpy", "PIL"):
        if importlib.util.find_spec(module) is None:
            blockers.append(f"runtime Python dependency missing: {module}")
    expected = {
        "smoke_tasks_sha256": HERE / "smoke_tasks.jsonl",
        "smoke_budget_sha256": HERE / "smoke_budget.json",
        "cases_input_sha256": HERE / "cases_input.jsonl",
        "ownership_case_input_sha256": HERE / "ownership_case_input.jsonl",
    }
    for key, artifact in expected.items():
        if not valid_hash(lock.get(key)) or digest(artifact) != lock[key]:
            blockers.append(f"locked artifact hash mismatch: {key}")
    for relative in ("capability_parser.py", "native_bridge.py", "run_native_smoke.py",
                     "freeze_smoke_outputs.py",
                     "capability_schema.json"):
        sha = lock.get("adapter_files_sha256", {}).get(relative)
        if not valid_hash(sha) or digest(HERE / relative) != sha:
            blockers.append(f"adapter/prompt hash mismatch: {relative}")
    if not SOURCE.is_dir():
        blockers.append("CycleGRPO source missing")
    else:
        commit = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        if commit != lock.get("cycle_source_commit"):
            blockers.append("CycleGRPO source commit mismatch")
        status = subprocess.run(["git", "-C", str(SOURCE), "status", "--porcelain", "--untracked-files=no"],
                                capture_output=True, text=True, check=True).stdout.strip()
        if status:
            blockers.append("CycleGRPO source checkout modified")
        source_manifest = json.loads((HERE / "native_source_manifest.json").read_text())
        for relative, sha in source_manifest["source_files_sha256"].items():
            target = SOURCE / relative
            if not target.is_file() or digest(target) != sha:
                blockers.append(f"CycleGRPO native source hash mismatch: {relative}")
    model_dir = Path(lock["model_dir"]) if isinstance(lock.get("model_dir"), str) else None
    if model_dir is None or not model_dir.is_absolute() or not model_dir.is_dir():
        blockers.append("local model_dir missing")
    elif not lock.get("model_revision"):
        blockers.append("model_revision missing")
    else:
        pinned = lock.get("model_files_sha256", {})
        safetensors = {p.relative_to(model_dir).as_posix() for p in model_dir.rglob("*.safetensors")}
        if not safetensors or not safetensors.issubset(pinned) or "config.json" not in pinned:
            blockers.append("model shard/config hashes incomplete")
        for relative, sha in pinned.items():
            target = model_dir / relative
            if not valid_hash(sha) or not target.is_file() or digest(target) != sha:
                blockers.append(f"model file hash mismatch: {relative}")
    for kind in ("vq_sam2", "sam2"):
        location = lock.get(kind + "_path")
        sha = lock.get(kind + "_sha256")
        target = Path(location) if isinstance(location, str) else None
        if target is None or not target.is_absolute() or not target.is_file() or not valid_hash(sha):
            blockers.append(f"{kind} local path/hash missing")
        elif digest(target) != sha:
            blockers.append(f"{kind} hash mismatch")
    return {"state": "ready_for_separately_authorized_runtime" if not blockers else "blocked_cpu_preflight",
            "blockers": blockers, "lock_file": str(path), "weights_loaded": False,
            "network_access": False, "gpu_used": False}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    report = inspect_lock(args.lock)
    print(json.dumps(report, indent=2))
    if args.strict and report["blockers"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
