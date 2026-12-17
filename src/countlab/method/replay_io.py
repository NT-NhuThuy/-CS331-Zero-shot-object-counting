"""On-disk policy and prediction formats shared by the two CPU replay commands."""

import json
from pathlib import Path


def policy_from_config(config: dict) -> dict:
    if config.get("method_id") != "UNICOUNT_V1_CPU_REPLAY":
        raise ValueError("unsupported method config/version")
    return config["policy"]


def write_prediction(path: Path, prediction: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(prediction, stream, indent=2, ensure_ascii=False, sort_keys=True)
        stream.write("\n")
