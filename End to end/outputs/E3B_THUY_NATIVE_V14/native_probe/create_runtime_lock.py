#!/usr/bin/env python3
"""Record SHA256 for the exact approved CycleGRPO smoke weights; no download."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from prepare_manifest import HERE

ROOT = HERE.parents[2]
WEIGHTS = ROOT / "checkpoints/cyclegrpo_smoke_20261027"
MODEL = WEIGHTS / "CycleGRPO-4B"
AUX = WEIGHTS / "SAMTok_aux"
MODEL_REVISION = "7fe0d9505bcd7b26733d9b792e85219aedca4c7c"
SAMTOK_REVISION = "84f397b40b518d32e7131e81751b7b4cfa679778"
EXPECTED_SIZES = {
    "model-00001-of-00002.safetensors": 4_998_820_976,
    "model-00002-of-00002.safetensors": 4_657_340_152,
    "mask_tokenizer_256x2.pth": 912_357_638,
    "sam2.1_hiera_large.pt": 898_083_611,
}
MODEL_FILES = (
    "added_tokens.json", "chat_template.jinja", "config.json",
    "generation_config.json", "merges.txt",
    "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
    "model.safetensors.index.json", "preprocessor_config.json",
    "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json",
    "video_preprocessor_config.json", "vocab.json",
)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    output = HERE / "runtime_lock.json"
    if output.exists():
        raise FileExistsError(f"refusing overwrite {output}")
    for name, size in EXPECTED_SIZES.items():
        path = (AUX if name.endswith(".pth") or name.endswith(".pt") else MODEL) / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"missing or wrong size: {path}, expected {size} bytes")
    for name in MODEL_FILES:
        if not (MODEL / name).is_file():
            raise FileNotFoundError(MODEL / name)
    lock = json.loads((HERE / "runtime_lock.example.json").read_text())
    lock.update({
        "model_dir": str(MODEL),
        "model_revision": MODEL_REVISION,
        "model_repo": "XinNUS/CycleGRPO-4B",
        "model_files_sha256": {name: digest(MODEL / name) for name in MODEL_FILES},
        "vq_sam2_path": str(AUX / "mask_tokenizer_256x2.pth"),
        "vq_sam2_sha256": digest(AUX / "mask_tokenizer_256x2.pth"),
        "sam2_path": str(AUX / "sam2.1_hiera_large.pt"),
        "sam2_sha256": digest(AUX / "sam2.1_hiera_large.pt"),
        "samtok_aux_repo": "zhouyik/Qwen3-VL-4B-SAMTok",
        "samtok_aux_revision": SAMTOK_REVISION,
    })
    with output.open("x", encoding="utf-8") as stream:
        json.dump(lock, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps({"state": "runtime_lock_created", "path": str(output),
                      "model_files": len(MODEL_FILES), "auxiliary_weights": 2}, indent=2))


if __name__ == "__main__":
    main()
