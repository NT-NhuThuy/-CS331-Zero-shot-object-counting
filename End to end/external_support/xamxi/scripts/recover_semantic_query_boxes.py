#!/usr/bin/env python3

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = os.path.abspath(".")
COUNTGD_ROOT = os.path.join(ROOT, "third_party", "CountGDPlusPlus")
IMAGE_ROOT = os.path.join(
    ROOT,
    "data/fscd147/FSC147_384_V2/images_384_VarV2",
)

sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, COUNTGD_ROOT)

import audit_decoder_query_embeddings as audit

countgd_app = audit.countgd_app

META_PATH = (
    "outputs/pecv_countgd_baseline/"
    "decoder_embedding_audit/text_only/"
    "decoder_embedding_metadata.csv"
)

OUT_DIR = Path("generated/query_semantic_v1")
OUT_CSV = OUT_DIR / "pecv_text_only_query_boxes.csv"

THRESHOLD = 0.23


def build_model():
    parser = countgd_app.get_args_parser()
    args = parser.parse_args([])

    device = countgd_app.get_device()

    old_cwd = os.getcwd()
    try:
        os.chdir(COUNTGD_ROOT)
        args.pretrain_model_path = "checkpoints/countgd_plusplus.pth"

        model, transform = (
            countgd_app.build_model_and_transforms(args)
        )
    finally:
        os.chdir(old_cwd)

    model = model.to(device)
    model.eval()

    return model, transform, device


def main():

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = pd.read_csv(META_PATH)

    print("=" * 90)
    print("QUERY SEMANTIC V1 — RECOVER BOXES")
    print("=" * 90)
    print("Metadata rows :", len(meta))
    print("Pairs         :", meta[["file_name", "query"]].drop_duplicates().shape[0])
    print("Threshold     :", THRESHOLD)
    print("Protocol      : text_only")
    print("TEST          : NOT ACCESSED")
    print()

    # ---------------------------------------------------------
    # Existing metadata sanity
    # ---------------------------------------------------------

    key_cols = [
        "file_name",
        "query",
        "query_index",
    ]

    if meta.duplicated(key_cols).any():
        dup = meta[
            meta.duplicated(
                key_cols,
                keep=False,
            )
        ]

        print(
            dup[
                key_cols
                + ["pos_official_score"]
            ]
            .head(20)
            .to_string(index=False)
        )

        raise RuntimeError(
            "Existing metadata has duplicate query keys."
        )

    # ---------------------------------------------------------
    # CountGD++
    # ---------------------------------------------------------

    model, transform, device = build_model()

    print("Device:", device)

    hook_handle = (
        model.class_embed[-1]
        .register_forward_pre_hook(
            audit.decoder_hook
        )
    )

    original_get_boxes = (
        countgd_app.get_boxes_from_prediction
    )

    countgd_app.get_boxes_from_prediction = (
        audit.capture_raw_prediction
    )

    recovered = []

    pairs = (
        meta[
            ["file_name", "query"]
        ]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    try:

        for pair_idx, row in pairs.iterrows():

            file_name = str(row["file_name"])
            query = str(row["query"])

            image_path = os.path.join(
                IMAGE_ROOT,
                file_name,
            )

            image = (
                Image.open(image_path)
                .convert("RGB")
            )

            positive_prompts = (
                audit.make_empty_prompts(image)
            )

            audit.RAW_CAPTURE.clear()
            audit.HS_CAPTURE.clear()

            with torch.no_grad():

                countgd_app.predict(
                    model,
                    transform,
                    image,
                    query,
                    positive_prompts,
                    [],
                    [],
                    device,
                )

            if not audit.RAW_CAPTURE:
                raise RuntimeError(
                    f"Raw capture failed: {file_name} / {query}"
                )

            input_ids = (
                audit.RAW_CAPTURE[
                    "input_ids"
                ]
                .numpy()
            )

            logits = (
                audit.RAW_CAPTURE[
                    "logits"
                ]
                .numpy()
            )

            boxes_norm = (
                audit.RAW_CAPTURE[
                    "boxes"
                ]
                .numpy()
            )

            # -------------------------------------------------
            # Same positive-region definition as old audit
            # -------------------------------------------------

            period_positions = np.where(
                input_ids == 1012
            )[0]

            if len(period_positions) == 0:
                raise RuntimeError(
                    f"No '.' token: {file_name} / {query}"
                )

            split_idx = int(
                period_positions[0]
            )

            pos_region = logits[
                :,
                : split_idx + 1,
            ]

            pos_score = (
                pos_region.max(axis=1)
            )

            if split_idx > 1:
                content_score = (
                    logits[
                        :,
                        1:split_idx,
                    ]
                    .max(axis=1)
                )
            else:
                content_score = (
                    pos_score.copy()
                )

            rest = logits[
                :,
                split_idx + 1:
            ]

            if rest.shape[1] > 0:
                rest_score = (
                    rest.max(axis=1)
                )
            else:
                rest_score = (
                    np.zeros_like(pos_score)
                )

            # Exact retained-query rule used by extractor.
            keep = (
                (pos_score > THRESHOLD)
                &
                (pos_score > rest_score)
            )

            kept = np.where(keep)[0]

            width, height = image.size

            boxes_xyxy = (
                audit.cxcywh_to_xyxy(
                    boxes_norm,
                    width,
                    height,
                )
            )

            for qi in kept:

                x0, y0, x1, y1 = (
                    boxes_xyxy[qi]
                    .astype(float)
                    .tolist()
                )

                recovered.append({
                    "file_name": file_name,
                    "query": query,
                    "query_index": int(qi),

                    "recovered_pos_official_score":
                        float(pos_score[qi]),

                    "recovered_pos_content_score":
                        float(content_score[qi]),

                    "recovered_rest_score":
                        float(rest_score[qi]),

                    "box_x0": x0,
                    "box_y0": y0,
                    "box_x1": x1,
                    "box_y1": y1,

                    "image_width": int(width),
                    "image_height": int(height),
                })

            expected = int(
                (
                    (meta["file_name"] == file_name)
                    &
                    (meta["query"] == query)
                ).sum()
            )

            print(
                f"[{pair_idx+1:03d}/{len(pairs):03d}] "
                f"{file_name:>9s} | "
                f"{query[:35]:<35s} | "
                f"expected={expected:4d} "
                f"recovered={len(kept):4d}"
            )

            if expected != len(kept):
                raise RuntimeError(
                    f"Count mismatch for "
                    f"{file_name}/{query}: "
                    f"expected={expected}, "
                    f"recovered={len(kept)}"
                )

    finally:

        hook_handle.remove()

        countgd_app.get_boxes_from_prediction = (
            original_get_boxes
        )

    rec = pd.DataFrame(recovered)

    print()
    print("Recovered rows:", len(rec))

    if rec.duplicated(key_cols).any():
        raise RuntimeError(
            "Recovered data has duplicate keys."
        )

    # ---------------------------------------------------------
    # Strict merge with existing HS metadata
    # ---------------------------------------------------------

    merged = meta.merge(
        rec,
        on=key_cols,
        how="left",
        validate="one_to_one",
    )

    missing = (
        merged["box_x0"]
        .isna()
        .sum()
    )

    print("Missing boxes:", missing)

    if missing != 0:
        bad = merged[
            merged["box_x0"].isna()
        ]

        print(
            bad[
                key_cols
                + ["pos_official_score"]
            ]
            .head(30)
            .to_string(index=False)
        )

        raise RuntimeError(
            "Some old metadata rows did not align "
            "with recovered raw queries."
        )

    # ---------------------------------------------------------
    # Verify old and new score alignment
    # ---------------------------------------------------------

    score_diff = np.abs(
        merged["pos_official_score"].to_numpy(float)
        -
        merged[
            "recovered_pos_official_score"
        ].to_numpy(float)
    )

    print(
        "Max score diff:",
        float(score_diff.max()),
    )

    print(
        "Mean score diff:",
        float(score_diff.mean()),
    )

    if score_diff.max() > 1e-5:
        raise RuntimeError(
            "Recovered inference does not exactly align "
            "with old decoder metadata."
        )

    # ---------------------------------------------------------
    # Semantic labels
    #
    # 1  = clean target-bearing retained query
    # 0  = retained query from target-absent pair
    # -1 = uncertain: positive image, zero GT point
    # ---------------------------------------------------------

    semantic_label = np.full(
        len(merged),
        -1,
        dtype=np.int8,
    )

    positive_clean = (
        (merged["gt_presence"].to_numpy(int) == 1)
        &
        (
            merged[
                "inside_gt_count"
            ].to_numpy(int)
            >= 1
        )
    )

    absent_false = (
        merged[
            "gt_presence"
        ].to_numpy(int)
        == 0
    )

    semantic_label[
        positive_clean
    ] = 1

    semantic_label[
        absent_false
    ] = 0

    merged[
        "semantic_label"
    ] = semantic_label

    merged[
        "semantic_status"
    ] = np.where(
        semantic_label == 1,
        "TARGET_BEARING",
        np.where(
            semantic_label == 0,
            "ABSENT_FALSE_QUERY",
            "UNCERTAIN_ZERO_POINT",
        ),
    )

    # Clip boxes to legal image extent.
    merged["box_x0"] = np.maximum(
        merged["box_x0"],
        0,
    )

    merged["box_y0"] = np.maximum(
        merged["box_y0"],
        0,
    )

    merged["box_x1"] = np.minimum(
        merged["box_x1"],
        merged["image_width"],
    )

    merged["box_y1"] = np.minimum(
        merged["box_y1"],
        merged["image_height"],
    )

    merged.to_csv(
        OUT_CSV,
        index=False,
    )

    print()
    print("=" * 90)
    print("FINAL")
    print("=" * 90)

    print(
        merged[
            "semantic_status"
        ]
        .value_counts()
        .to_string()
    )

    print()
    print("Rows:", len(merged))

    print(
        "Clean supervised rows:",
        int(
            (
                merged[
                    "semantic_label"
                ] >= 0
            ).sum()
        ),
    )

    print(
        "Images:",
        merged["file_name"].nunique(),
    )

    print(
        "Queries/text targets:",
        merged["query"].nunique(),
    )

    print(
        "Saved:",
        OUT_CSV,
    )

    print()
    print("TEST split was NOT accessed.")


if __name__ == "__main__":
    main()
