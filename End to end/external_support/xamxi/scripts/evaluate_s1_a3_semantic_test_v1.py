#!/usr/bin/env python3

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import roc_auc_score, average_precision_score
from train_s1_semantic_verifier_a3_clip_v1 import A3SemanticVerifier


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "generated/joint_semantic_counting_v1"
OUTPUTS = ROOT / "outputs/joint_semantic_counting_v1"

PAIRS = DATA / "lvis_semantic_test_pairs_v1.csv"
PROPOSALS = DATA / "s1_proposal_test_v2"
CLIP = OUTPUTS / "s0_clip_test_v1/clip_test_scores_v1.csv"
TRAIN_CLIP = DATA / "clip_train_scores_v1.csv"

CKPT = OUTPUTS / (
    "s1_verifier_a3_clip_v1/s1_a3_seed42/best.pt"
)

FROZEN = ROOT / (
    "Experiment/research/JOINT_SEMANTIC_COUNTING_V1/"
    "S1_FINAL_SEMANTIC_V1.json"
)

OUT = OUTPUTS / "s1_a3_official_semantic_test_v1"

EXPECTED_PAIR_SHA = (
    "1dfe36ff4be07a69e0a38f6379406931"
    "a531b9c9dddca027f60a3da1f8b9fff1"
)

EXPECTED_CLIP_SHA = (
    "ac0ab94a4809671e953714f58df1e3b8e"
    "1735355ca5dea59a8adcaed460116c5"
)

EXPECTED_CKPT_SHA = (
    "683e6009a0dad1f1f5bf9d1d1bb1b613"
    "65d82b1e0d844bf47de2e9ca17b62dc5"
)

EXPECTED_FROZEN_SHA = (
    "f2e3c8de419a8900c999e5d12f930b10"
    "cfc99ccdc89d4addb2e7acdd7f1e2035"
)

THRESHOLD = 0.9910586476325989


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_hash(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise RuntimeError(
            f"SHA mismatch: {path}\n"
            f"Expected: {expected}\nActual: {actual}"
        )


def preflight():
    check_hash(PAIRS, EXPECTED_PAIR_SHA)
    check_hash(CLIP, EXPECTED_CLIP_SHA)
    check_hash(CKPT, EXPECTED_CKPT_SHA)
    check_hash(FROZEN, EXPECTED_FROZEN_SHA)

    frozen = json.loads(FROZEN.read_text())

    assert float(
        frozen["primary_operating_point"]["threshold_full_precision"]
    ) == THRESHOLD

    pairs = pd.read_csv(PAIRS).reset_index(drop=True)
    clip = pd.read_csv(CLIP).reset_index(drop=True)

    assert len(pairs) == len(clip) == 2000
    assert pairs.image_id.nunique() == 1000

    assert pairs.label_present.value_counts().to_dict() == {
        0: 1000, 1: 1000
    }

    assert np.array_equal(
        clip["pair_index"].to_numpy(dtype=int),
        np.arange(2000)
    )

    keys = [
        "pair_group_id",
        "image_id",
        "file_name",
        "label_present",
        "category_id",
        "query",
    ]

    for key in keys:
        assert np.array_equal(
            pairs[key].astype(str).to_numpy(),
            clip[key].astype(str).to_numpy(),
        ), f"Pair/CLIP identity mismatch: {key}"

    clip_raw = clip["clip_cosine"].to_numpy(dtype=np.float32)
    assert np.isfinite(clip_raw).all()

    train_raw = pd.read_csv(TRAIN_CLIP)[
        "clip_cosine"
    ].to_numpy(dtype=np.float32)

    assert len(train_raw) == 20000
    assert np.isfinite(train_raw).all()

    ckpt = torch.load(
        CKPT,
        map_location="cpu",
        weights_only=False,
    )

    assert ckpt["mode"] == "A3"
    assert int(ckpt["seed"]) == 42
    assert int(ckpt["epoch"]) == 10

    mean = float(train_raw.mean())
    std = float(train_raw.std())

    assert np.isclose(
        mean, float(ckpt["clip_train_mean"]), atol=1e-7
    )

    assert np.isclose(
        std, float(ckpt["clip_train_std"]), atol=1e-7
    )

    print("=" * 90)
    print("FROZEN SEMANTIC TEST PREFLIGHT PASSED")
    print("=" * 90)
    print("Pairs:", len(pairs))
    print("Images:", pairs.image_id.nunique())
    print("Checkpoint: A3 / seed42 / epoch10")
    print("CLIP TRAIN mean:", mean)
    print("CLIP TRAIN std:", std)
    print("Frozen threshold:", THRESHOLD)
    print("No TEST threshold selection")

    return pairs, clip_raw, ckpt, mean, std


@torch.no_grad()
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args()

    pairs, clip_raw, ckpt, mean, std = preflight()

    if args.preflight:
        print("Preflight only — no TEST inference performed.")
        return

    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")

    OUT.mkdir(parents=True, exist_ok=True)

    report_path = OUT / "official_test_metrics.json"
    pair_path = OUT / "official_test_pair_predictions.csv"
    score_path = OUT / "official_test_proposal_scores.npz"

    if any(
        p.exists()
        for p in [report_path, pair_path, score_path]
    ):
        raise RuntimeError(
            "Official TEST evaluation artifact already exists. "
            "Refusing to overwrite."
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = A3SemanticVerifier().to(device)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()

    clip_z = ((clip_raw - mean) / std).astype(np.float32)

    all_scores = []
    all_ids = []
    all_labels = []
    all_native = []

    print()
    print("=" * 90)
    print("OFFICIAL SEMANTIC TEST — FROZEN A3 INFERENCE")
    print("=" * 90)

    for start in range(0, 2000, 50):

        end = start + 49
        stem = f"shard_{start:04d}_{end:04d}"

        meta = pd.read_csv(
            PROPOSALS / f"{stem}_metadata.csv"
        )

        hs = np.load(
            PROPOSALS / f"{stem}_hs.npy",
            mmap_mode="r",
        )

        assert len(meta) == 45000
        assert hs.shape == (45000, 256)
        assert hs.dtype == np.float16

        ids = meta["pair_index"].to_numpy(dtype=np.int32)
        labels = meta["semantic_label"].to_numpy(dtype=np.int8)

        assert np.array_equal(
            np.unique(ids),
            np.arange(start, start + 50),
        )

        assert np.all(
            np.bincount(ids - start, minlength=50) == 900
        )

        assert np.isin(labels, [-1, 0, 1]).all()

        presence = meta["pair_label_present"].to_numpy(
            dtype=np.int8
        )

        assert np.array_equal(
            presence,
            pairs["label_present"].to_numpy(dtype=np.int8)[ids],
        )

        native = (
            meta["native_pass_final"]
            .astype(str).str.lower()
            .isin(["true", "1"])
            .to_numpy(dtype=bool)
        )

        shard_scores = []

        for st in range(0, len(meta), args.batch_size):
            en = min(st + args.batch_size, len(meta))

            # Inference uses only HS and CLIP.
            # Ground-truth labels are NOT model inputs.
            h = torch.from_numpy(
                np.asarray(hs[st:en], dtype=np.float32)
            ).to(device)

            c = torch.from_numpy(
                clip_z[ids[st:en]]
            ).to(device)

            s = torch.sigmoid(model(h, c))

            shard_scores.append(
                s.cpu().numpy().astype(np.float32)
            )

        all_scores.append(np.concatenate(shard_scores))
        all_ids.append(ids)
        all_labels.append(labels)
        all_native.append(native)

        print(f"[TEST {start // 50 + 1:02d}/40] {stem}")

    scores = np.concatenate(all_scores)
    ids = np.concatenate(all_ids)
    labels = np.concatenate(all_labels)
    native = np.concatenate(all_native)

    assert len(scores) == 1800000
    assert np.isfinite(scores).all()
    assert np.isin(labels, [-1, 0, 1]).all()

    assert int((labels == 1).sum()) == 53601
    assert int((labels == 0).sum()) == 1557512
    assert int((labels == -1).sum()) == 188887

    pair_y = pairs["label_present"].to_numpy(dtype=np.int8)

    # Pair-level score = maximum proposal probability.
    pair_score = np.full(2000, -np.inf, dtype=np.float32)
    np.maximum.at(pair_score, ids, scores)

    assert np.isfinite(pair_score).all()

    # EXACT FROZEN DEV THRESHOLD.
    # No roc_curve threshold optimization on TEST.
    selected = scores >= THRESHOLD
    pair_selected = np.bincount(
        ids,
        weights=selected.astype(np.int32),
        minlength=2000,
    ).astype(np.int32)

    pair_pred = pair_score >= THRESHOLD
    assert np.array_equal(pair_pred, pair_selected > 0)

    native_selected = np.bincount(
        ids,
        weights=native.astype(np.int32),
        minlength=2000,
    ).astype(np.int32)

    present = pair_y == 1
    absent = pair_y == 0
    clean = labels >= 0

    # Threshold-free metrics.
    proposal_auc = float(
        roc_auc_score(labels[clean], scores[clean])
    )
    proposal_ap = float(
        average_precision_score(labels[clean], scores[clean])
    )

    pair_auc = float(roc_auc_score(pair_y, pair_score))
    pair_ap = float(average_precision_score(pair_y, pair_score))

    clip_auc = float(roc_auc_score(pair_y, clip_raw))
    clip_ap = float(average_precision_score(pair_y, clip_raw))

    # Frozen operating-point metrics.
    recall = float(pair_pred[present].mean())
    rejection = float((~pair_pred[absent]).mean())
    ba = (recall + rejection) / 2

    absent_mean = float(pair_selected[absent].mean())

    # Clean-positive proposal recovery.
    positive = labels == 1

    available = np.zeros(2000, dtype=bool)
    recovered = np.zeros(2000, dtype=bool)
    native_recovered = np.zeros(2000, dtype=bool)

    np.logical_or.at(available, ids[positive], True)
    np.logical_or.at(
        recovered, ids[positive], selected[positive]
    )
    np.logical_or.at(
        native_recovered, ids[positive], native[positive]
    )

    valid_recovery = present & available

    recovery = float(recovered[valid_recovery].mean())
    native_recovery = float(
        native_recovered[valid_recovery].mean()
    )

    rescued_pairs = int(
        np.sum(
            valid_recovery
            & recovered
            & ~native_recovered
        )
    )

    native_recall = float(
        (native_selected[present] > 0).mean()
    )

    native_rejection = float(
        (native_selected[absent] == 0).mean()
    )

    metrics = {
        "status": "OFFICIAL_FROZEN_SEMANTIC_TEST",
        "architecture": "S1-A3: decoder HS256 + global CLIP cosine",
        "checkpoint_seed": 42,
        "checkpoint_epoch": 10,
        "threshold_source": "FROZEN_DEV_SPEC97",
        "threshold": THRESHOLD,
        "test_threshold_selected": False,
        "test_used_for_training": False,
        "num_pairs": 2000,
        "num_proposals": 1800000,
        "proposal_metrics": {
            "auroc": proposal_auc,
            "average_precision": proposal_ap,
            "clean_positive": 53601,
            "clean_negative": 1557512,
            "ignored": 188887,
        },
        "pair_metrics": {
            "auroc": pair_auc,
            "average_precision": pair_ap,
            "present_recall": recall,
            "absent_rejection": rejection,
            "balanced_accuracy": ba,
            "present_detected_pairs": int(pair_pred[present].sum()),
            "absent_rejected_pairs": int((~pair_pred[absent]).sum()),
        },
        "proposal_recovery": {
            "available_present_pairs": int(valid_recovery.sum()),
            "a3_recovery": recovery,
            "native_recovery": native_recovery,
            "rescued_vs_native_pairs": rescued_pairs,
        },
        "absent_mean_selected_proposals": absent_mean,
        "native_countgd_reference": {
            "present_recall": native_recall,
            "absent_rejection": native_rejection,
        },
        "global_clip_threshold_free_reference": {
            "pair_auroc": clip_auc,
            "pair_average_precision": clip_ap,
        },
        "files_sha256": {
            "test_pairs": sha256(PAIRS),
            "test_clip": sha256(CLIP),
            "checkpoint": sha256(CKPT),
            "frozen_manifest": sha256(FROZEN),
        },
        "note": (
            "These are semantic/proposal metrics, "
            "NOT end-to-end counting MAE or RMSE."
        ),
    }

    prediction = pairs.copy()
    prediction["a3_pair_score"] = pair_score
    prediction["a3_selected_proposals"] = pair_selected
    prediction["a3_pred_present"] = pair_pred.astype(int)
    prediction["native_selected_proposals"] = native_selected
    prediction["clip_cosine"] = clip_raw
    prediction["has_clean_positive"] = available
    prediction["a3_clean_positive_recovered"] = recovered
    prediction["native_clean_positive_recovered"] = native_recovered

    prediction.to_csv(pair_path, index=False)

    np.savez_compressed(
        score_path,
        pair_index=ids,
        semantic_label=labels,
        a3_score=scores,
        native_pass=native,
    )

    report_path.write_text(
        json.dumps(metrics, indent=2) + "\n"
    )

    print()
    print("=" * 90)
    print("OFFICIAL SEMANTIC TEST RESULTS — A3 SEED42")
    print("=" * 90)

    print(f"Proposal AUROC          : {proposal_auc:.6f}")
    print(f"Proposal AP             : {proposal_ap:.6f}")
    print(f"Pair AUROC              : {pair_auc:.6f}")
    print(f"Pair AP                 : {pair_ap:.6f}")

    print()
    print(f"Frozen SPEC97 threshold: {THRESHOLD:.16f}")
    print(f"Present recall          : {recall:.6f}")
    print(f"Absent rejection        : {rejection:.6f}")
    print(f"Balanced accuracy       : {ba:.6f}")
    print(f"Clean-positive recovery : {recovery:.6f}")
    print(f"Absent mean selected    : {absent_mean:.6f}")

    print()
    print(f"Native present recall   : {native_recall:.6f}")
    print(f"Native absent rejection : {native_rejection:.6f}")
    print(f"Rescued vs native pairs : {rescued_pairs}")

    print()
    print("Report:", report_path)
    print("Pair predictions:", pair_path)
    print("Proposal scores:", score_path)
    print("SEMANTIC TEST EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
