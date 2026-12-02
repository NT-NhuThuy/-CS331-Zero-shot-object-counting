#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import train_s1_semantic_verifier_v1 as base
import train_s1_semantic_verifier_a3_clip_v1 as a3


A1_CKPT = (
    ROOT
    / "outputs/joint_semantic_counting_v1/"
      "s1_verifier_v1/s1_a1_seed42/best.pt"
)

A3_CKPT = (
    ROOT
    / "outputs/joint_semantic_counting_v1/"
      "s1_verifier_a3_clip_v1/s1_a3_seed42/best.pt"
)

DEV_DIR = (
    ROOT
    / "generated/joint_semantic_counting_v1/"
      "s1_proposal_dev_v2"
)


@torch.no_grad()
def score_a1(device):

    ckpt = torch.load(
        A1_CKPT,
        map_location="cpu",
        weights_only=False,
    )

    model = base.SemanticVerifier(
        "A1"
    ).to(device)

    model.load_state_dict(
        ckpt["model_state"]
    )

    model.eval()

    scores = []
    pair_ids = []
    pair_labels = []
    semantic_labels = []

    files = base.metadata_files(
        DEV_DIR
    )

    for n, meta_path in enumerate(files):

        meta = pd.read_csv(
            meta_path
        )

        hs = np.load(
            base.hs_path_from_meta(
                meta_path
            ),
            mmap_mode="r",
        )

        shard = []

        for st in range(
            0,
            len(meta),
            4096,
        ):

            en = min(
                st + 4096,
                len(meta),
            )

            h = torch.from_numpy(
                np.asarray(
                    hs[st:en],
                    dtype=np.float32,
                )
            ).to(device)

            logits = model(
                h,
                None,
            )

            shard.append(
                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        scores.append(
            np.concatenate(shard)
        )

        pair_ids.append(
            meta["pair_index"]
            .to_numpy(np.int32)
        )

        pair_labels.append(
            meta["pair_label_present"]
            .to_numpy(np.int8)
        )

        semantic_labels.append(
            meta["semantic_label"]
            .to_numpy(np.int8)
        )

        if (n + 1) % 10 == 0:
            print(
                f"[A1 {n+1}/{len(files)}]"
            )

    return tuple(
        np.concatenate(x)
        for x in [
            scores,
            pair_ids,
            pair_labels,
            semantic_labels,
        ]
    )


@torch.no_grad()
def score_a3(device):

    ckpt = torch.load(
        A3_CKPT,
        map_location="cpu",
        weights_only=False,
    )

    model = a3.A3SemanticVerifier().to(
        device
    )

    model.load_state_dict(
        ckpt["model_state"]
    )

    model.eval()

    (
        _,
        _,
        _,
        dev_clip_z,
        _,
        _,
    ) = a3.load_clip_contract()

    scores = []
    pair_ids = []
    pair_labels = []
    semantic_labels = []

    files = a3.metadata_files(
        DEV_DIR
    )

    for n, meta_path in enumerate(files):

        meta = pd.read_csv(
            meta_path
        )

        hs = np.load(
            a3.hs_path_from_meta(
                meta_path
            ),
            mmap_mode="r",
        )

        pid = (
            meta["pair_index"]
            .to_numpy(np.int64)
        )

        clip = dev_clip_z[
            pid
        ]

        shard = []

        for st in range(
            0,
            len(meta),
            4096,
        ):

            en = min(
                st + 4096,
                len(meta),
            )

            h = torch.from_numpy(
                np.asarray(
                    hs[st:en],
                    dtype=np.float32,
                )
            ).to(device)

            c = torch.from_numpy(
                clip[st:en]
            ).to(device)

            logits = model(
                h,
                c,
            )

            shard.append(
                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .astype(np.float32)
            )

        scores.append(
            np.concatenate(shard)
        )

        pair_ids.append(
            pid.astype(np.int32)
        )

        pair_labels.append(
            meta["pair_label_present"]
            .to_numpy(np.int8)
        )

        semantic_labels.append(
            meta["semantic_label"]
            .to_numpy(np.int8)
        )

        if (n + 1) % 10 == 0:
            print(
                f"[A3 {n+1}/{len(files)}]"
            )

    return tuple(
        np.concatenate(x)
        for x in [
            scores,
            pair_ids,
            pair_labels,
            semantic_labels,
        ]
    )


def pair_arrays(
    scores,
    pair_ids,
    pair_label_rows,
):

    n = int(
        pair_ids.max() + 1
    )

    pair_score = np.full(
        n,
        -np.inf,
        dtype=np.float32,
    )

    np.maximum.at(
        pair_score,
        pair_ids,
        scores,
    )

    pair_y = np.zeros(
        n,
        dtype=np.int8,
    )

    _, first = np.unique(
        pair_ids,
        return_index=True,
    )

    pair_y[
        pair_ids[first]
    ] = pair_label_rows[first]

    return pair_score, pair_y


def threshold_for_rejection(
    pair_score,
    pair_y,
    target_rejection,
):

    absent = np.sort(
        pair_score[
            pair_y == 0
        ]
    )

    candidates = np.unique(
        absent
    )

    best = None

    for t in candidates:

        rejection = float(
            (
                absent < t
            ).mean()
        )

        if rejection >= target_rejection:

            best = float(t)
            break

    if best is None:

        best = float(
            np.nextafter(
                absent.max(),
                np.inf,
            )
        )

    return best


def report(
    name,
    scores,
    pair_ids,
    pair_label_rows,
    semantic_labels,
):

    pair_score, pair_y = (
        pair_arrays(
            scores,
            pair_ids,
            pair_label_rows,
        )
    )

    print()
    print("=" * 100)
    print(name)
    print("=" * 100)

    print(
        "Pair AUROC:",
        roc_auc_score(
            pair_y,
            pair_score,
        )
    )

    print(
        "Pair AP:",
        average_precision_score(
            pair_y,
            pair_score,
        )
    )

    positive_rows = (
        semantic_labels == 1
    )

    pos_available = np.zeros(
        len(pair_y),
        dtype=bool,
    )

    np.logical_or.at(
        pos_available,
        pair_ids[
            positive_rows
        ],
        True,
    )

    targets = [
        0.90,
        0.912,
        0.95,
        0.97,
    ]

    print()
    print(
        "target_rej  threshold  "
        "present_recall  actual_rej  "
        "balanced_acc  clean_pos_recovery  "
        "absent_mean_selected"
    )

    for target in targets:

        t = threshold_for_rejection(
            pair_score,
            pair_y,
            target,
        )

        pair_pred = (
            pair_score >= t
        )

        present = (
            pair_y == 1
        )

        absent = (
            pair_y == 0
        )

        recall = float(
            pair_pred[
                present
            ].mean()
        )

        rejection = float(
            (
                ~pair_pred[
                    absent
                ]
            ).mean()
        )

        ba = (
            recall
            +
            rejection
        ) / 2.0

        selected = (
            scores >= t
        )

        selected_count = np.bincount(
            pair_ids,
            weights=selected.astype(
                np.int32
            ),
            minlength=len(pair_y),
        )

        recovered = np.zeros(
            len(pair_y),
            dtype=bool,
        )

        np.logical_or.at(
            recovered,
            pair_ids[
                positive_rows
            ],
            selected[
                positive_rows
            ],
        )

        avail_present = np.where(
            (pair_y == 1)
            &
            pos_available
        )[0]

        recovery = float(
            recovered[
                avail_present
            ].mean()
        )

        absent_mean = float(
            selected_count[
                absent
            ].mean()
        )

        print(
            f"{target:10.3f}  "
            f"{t:9.6f}  "
            f"{recall:14.3f}  "
            f"{rejection:10.3f}  "
            f"{ba:12.3f}  "
            f"{recovery:18.3f}  "
            f"{absent_mean:20.3f}"
        )


def main():

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(
        "Device:",
        device,
    )

    print(
        "Semantic TEST accessed: NO"
    )

    a1_data = score_a1(
        device
    )

    a3_data = score_a3(
        device
    )

    # Ensure exact same DEV row universe.
    assert np.array_equal(
        a1_data[1],
        a3_data[1],
    )

    assert np.array_equal(
        a1_data[2],
        a3_data[2],
    )

    assert np.array_equal(
        a1_data[3],
        a3_data[3],
    )

    report(
        "A1 — DECODER HS",
        *a1_data,
    )

    report(
        "A3 — DECODER HS + GLOBAL CLIP",
        *a3_data,
    )

    print()
    print(
        "SEMANTIC TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
