"""Immutable batch replay after conversion from frozen candidate/evidence artifacts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import run_method
from .replay_io import policy_from_config, write_prediction


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a directory of GT-blind frozen candidate JSON files")
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--outputs", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--budget", type=int)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    policy = policy_from_config(config)
    files = sorted(args.inputs.glob("*.json"))
    if not files:
        raise ValueError("no JSON files in inputs")
    args.outputs.mkdir(parents=True, exist_ok=True)
    destinations = [args.outputs / path.name for path in files]
    if any(path.exists() for path in destinations):
        raise FileExistsError("output already exists; cannot overwrite frozen results")
    results = []
    ids = set()
    for file in files:
        data = json.loads(file.read_text(encoding="utf-8"))
        key = (str(data.get("image_id")), str(data.get("query_id")))
        if key in ids:
            raise ValueError(f"duplicate image-query pair: {key}")
        ids.add(key)
        results.append(run_method(data, budget=args.budget, policy=policy))
    for destination, result in zip(destinations, results):
        write_prediction(destination, result)

    summary = {
        "n_pairs": len(results),
        "n_abstained": sum(result["query_abstained"] for result in results),
        "n_partial": sum(result["count_status"] == "partial" for result in results),
        "method_policy_sha256": results[0]["method_policy_sha256"],
        "outputs": str(args.outputs),
    }
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
