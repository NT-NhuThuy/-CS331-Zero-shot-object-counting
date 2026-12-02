#!/usr/bin/env python3
"""Freeze the bounded, label-free smoke outputs before posthoc review."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from prepare_manifest import HERE, rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def freeze(run_dir: Path) -> dict:
    run_dir = run_dir.resolve()
    target = run_dir / "freeze_manifest.json"
    if target.exists():
        raise FileExistsError(f"refusing overwrite {target}")
    tasks = rows(HERE / "smoke_tasks.jsonl")
    budget = json.loads((HERE / "smoke_budget.json").read_text())
    if len(tasks) != budget["generation_calls_max"]:
        raise ValueError("locked task count and budget differ")
    task_ids = [task["task_id"] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("duplicate task ID")
    total_input = total_output = 0
    stage_costs = {}
    for case_id, calls in (("case_04", 11), ("ownership_01", 10)):
        case_dir = run_dir / case_id
        encoded = json.loads((case_dir / "encodings.json").read_text())
        roundtrip = rows(case_dir / "roundtrip_report" / "metrics.jsonl")
        summary = json.loads((case_dir / "generation_summary.json").read_text())
        decode = json.loads((case_dir / "grounding_decode_summary.json").read_text())
        if len(encoded["regions"]) != 3 or len(roundtrip) != 3 or summary["calls"] != calls:
            raise ValueError(f"wrong region/call count for {case_id}")
        for region in encoded["regions"]:
            for key in ("input_mask_path", "roundtrip_mask_path"):
                if not Path(region[key]).is_file():
                    raise FileNotFoundError(region[key])
        for item in roundtrip:
            if item["case_id"] != case_id or not Path(item["overlay_path"]).is_file():
                raise ValueError(f"roundtrip overlay missing or wrong case for {case_id}")
        if decode["grounding_calls"] != 2 or decode["native_decode_calls"] > 2:
            raise ValueError(f"wrong grounding decode budget for {case_id}")
        actual = sorted(p.stem for p in (case_dir / "generations").glob("*.json"))
        expected = sorted(task["task_id"] for task in tasks if task["case_id"] == case_id)
        if actual != expected:
            raise ValueError(f"missing or extra generation for {case_id}")
        case_input = case_output = 0
        for task in (task for task in tasks if task["case_id"] == case_id):
            record = json.loads((case_dir / "generations" / f"{task['task_id']}.json").read_text())
            if record["task_id"] != task["task_id"] or record["family"] != task["family"]:
                raise ValueError(f"task identity mismatch: {task['task_id']}")
            if not 0 <= record["output_tokens"] <= task["max_new_tokens"]:
                raise ValueError(f"output budget exceeded: {task['task_id']}")
            if not 0 <= record["input_tokens"] <= task["max_input_tokens"]:
                raise ValueError(f"input budget exceeded: {task['task_id']}")
            case_input += record["input_tokens"]
            case_output += record["output_tokens"]
        if case_input != summary["input_tokens"] or case_output != summary["output_tokens"]:
            raise ValueError(f"generation summary mismatch for {case_id}")
        total_input += case_input
        total_output += case_output
        stage_costs[case_id] = {
            "encode_wall_seconds": encoded["wall_seconds"],
            "generation_wall_seconds": summary["wall_seconds"],
            "model_generation_seconds": summary["generation_seconds"],
            "decode_wall_seconds": decode["wall_seconds"],
            "peak_vram_gib_by_stage": {
                "encode": encoded["peak_vram_gib"],
                "generate": summary["peak_vram_gib"],
                "decode": decode["peak_vram_gib"],
            },
        }
    if total_output > budget["output_tokens_max"] or total_input > budget["input_tokens_aggregate_cap"]:
        raise ValueError("aggregate token budget exceeded")
    files = sorted(p for p in run_dir.rglob("*") if p.is_file() and p != target)
    manifest = {
        "state": "frozen_before_labels",
        "labels_read": False,
        "case_ids": ["case_04", "ownership_01"],
        "generation_calls": len(tasks),
        "input_tokens": total_input,
        "output_tokens": total_output,
        "stage_costs": stage_costs,
        "smoke_tasks_sha256": sha256(HERE / "smoke_tasks.jsonl"),
        "smoke_budget_sha256": sha256(HERE / "smoke_budget.json"),
        "files_sha256": {p.relative_to(run_dir).as_posix(): sha256(p) for p in files},
    }
    with target.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = freeze(args.run_dir)
    print(json.dumps({key: result[key] for key in
                      ("state", "generation_calls", "input_tokens", "output_tokens")}, indent=2))
