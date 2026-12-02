#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
import torch
import open_clip

import evaluate_joint_semantic_s0_clip_dev_v1 as s0

ROOT = Path(__file__).resolve().parents[1]

PAIRS = ROOT / (
    "generated/joint_semantic_counting_v1/"
    "lvis_semantic_test_pairs_v1.csv"
)

IMAGE_ROOT = ROOT / (
    "data/lvis_v1/images/semantic_v1/val"
)

OUT = ROOT / (
    "outputs/joint_semantic_counting_v1/"
    "s0_clip_test_v1"
)

EXPECTED_SHA = (
    "1dfe36ff4be07a69e0a38f6379406931"
    "a531b9c9dddca027f60a3da1f8b9fff1"
)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for x in iter(lambda: f.read(1024 * 1024), b""):
            h.update(x)
    return h.hexdigest()


def main():

    assert sha256(PAIRS) == EXPECTED_SHA
    assert s0.MODEL_NAME == "ViT-B-32-quickgelu"
    assert s0.PRETRAINED == "openai"

    df = pd.read_csv(PAIRS).reset_index().rename(
        columns={"index": "pair_index"}
    )

    assert len(df) == 2000
    assert df.image_id.nunique() == 1000
    assert df.file_name.nunique() == 1000

    assert df.label_present.value_counts().to_dict() == {
        0: 1000,
        1: 1000,
    }

    assert (
        df.groupby("image_id").size() == 2
    ).all()

    df["query_normalized"] = df["query"].map(
        s0.normalize_text
    )

    df["image_path"] = df["file_name"].map(
        lambda x: str(IMAGE_ROOT / str(x))
    )

    images = df[
        ["file_name", "image_path"]
    ].drop_duplicates("file_name").reset_index(drop=True)

    queries = df.query_normalized.drop_duplicates().tolist()

    missing = [
        p for p in images.image_path
        if not Path(p).is_file()
    ]
    assert not missing, f"Missing image: {missing[:3]}"

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 80)
    print("FROZEN CLIP SEMANTIC TEST")
    print("=" * 80)
    print("Pairs:", len(df))
    print("Unique images:", len(images))
    print("Unique queries:", len(queries))
    print("Model:", s0.MODEL_NAME)
    print("Pretrained:", s0.PRETRAINED)
    print("Device:", device)
    print("TEST pair SHA:", sha256(PAIRS))

    model, _, preprocess = open_clip.create_model_and_transforms(
        s0.MODEL_NAME,
        pretrained=s0.PRETRAINED,
    )
    model = model.to(device).eval()

    tokenizer = open_clip.get_tokenizer(s0.MODEL_NAME)

    print("\nEncoding images...")
    im_features = s0.encode_images(
        model, preprocess,
        images.image_path.tolist(),
        device,
    )

    print("\nEncoding queries...")
    txt_features = s0.encode_texts(
        model, tokenizer,
        queries,
        device,
    )

    im_map = dict(zip(
        images.file_name.astype(str),
        im_features,
    ))

    txt_map = dict(zip(
        queries,
        txt_features,
    ))

    scores = np.array([
        float(np.dot(
            im_map[str(row.file_name)],
            txt_map[str(row.query_normalized)]
        ))
        for row in df.itertuples(index=False)
    ], dtype=np.float32)

    assert scores.shape == (2000,)
    assert np.isfinite(scores).all()

    df["clip_cosine"] = scores

    OUT.mkdir(parents=True, exist_ok=True)

    pred = OUT / "clip_test_scores_v1.csv"
    summary = OUT / "clip_test_summary_v1.json"

    if pred.exists() or summary.exists():
        raise RuntimeError(
            "TEST CLIP output already exists. "
            "Do not overwrite frozen evaluation artifacts."
        )

    df.to_csv(pred, index=False)

    info = {
        "status": "CLIP_TEST_EXTRACTION_COMPLETE",
        "pairs": 2000,
        "images": 1000,
        "queries": len(queries),
        "model": s0.MODEL_NAME,
        "pretrained": s0.PRETRAINED,
        "prompt": "a photo of {query}",
        "test_pairs_sha256": EXPECTED_SHA,
        "scores_sha256": sha256(pred),
        "test_threshold_selected": False,
        "test_used_for_training": False,
    }

    summary.write_text(
        json.dumps(info, indent=2) + "\n"
    )

    print("\n" + "=" * 80)
    print("CLIP TEST EXTRACTION COMPLETE")
    print("=" * 80)
    print("Scores:", pred)
    print("SHA256:", sha256(pred))
    print("NO TEST THRESHOLD SELECTED")


if __name__ == "__main__":
    main()
