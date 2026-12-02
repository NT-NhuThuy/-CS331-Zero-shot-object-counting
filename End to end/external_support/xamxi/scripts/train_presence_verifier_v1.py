#!/usr/bin/env python3

from pathlib import Path
import copy
import json
import random

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

from torch import nn
from torch.utils.data import (
    DataLoader,
    TensorDataset,
)


ROOT = Path(".").resolve()

EMB_ROOT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_embeddings_v1"
)

BASELINE_SUMMARY = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "clip_baseline_v1/summary.json"
)

OUT_ROOT = (
    ROOT /
    "outputs/fsc147_presence_v4/"
    "presence_verifier_v1"
)


SEEDS = [
    42,
    13,
    101,
    202,
]


EPOCHS = 30

BATCH_SIZE = 256

LR = 1e-3

WEIGHT_DECAY = 1e-4

DROPOUT = 0.20

TARGET_TRAIN_RECALL = 0.99


def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(
            seed
        )

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def safe_auc(y, s):

    y = np.asarray(y)
    s = np.asarray(s)

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(
        roc_auc_score(
            y,
            s,
        )
    )


def safe_ap(y, s):

    y = np.asarray(y)
    s = np.asarray(s)

    if len(np.unique(y)) < 2:
        return float("nan")

    return float(
        average_precision_score(
            y,
            s,
        )
    )


def load_split(split):

    pairs = pd.read_csv(
        EMB_ROOT /
        f"{split}_pairs.csv"
    )

    image_emb = np.load(
        EMB_ROOT /
        f"{split}_image_embeddings.npy"
    ).astype(
        np.float32
    )

    text_emb = np.load(
        EMB_ROOT /
        f"{split}_text_embeddings.npy"
    ).astype(
        np.float32
    )

    indices = np.load(
        EMB_ROOT /
        f"{split}_pair_indices.npz"
    )

    image_idx = (
        indices[
            "image_index"
        ]
        .astype(
            np.int64
        )
    )

    text_idx = (
        indices[
            "text_index"
        ]
        .astype(
            np.int64
        )
    )

    if len(pairs) != len(
        image_idx
    ):
        raise RuntimeError(
            f"{split}: pair/image-index mismatch"
        )

    if len(pairs) != len(
        text_idx
    ):
        raise RuntimeError(
            f"{split}: pair/text-index mismatch"
        )

    if image_emb.shape[1] != 512:
        raise RuntimeError(
            f"{split}: expected image dim 512, "
            f"got {image_emb.shape}"
        )

    if text_emb.shape[1] != 512:
        raise RuntimeError(
            f"{split}: expected text dim 512, "
            f"got {text_emb.shape}"
        )

    img = image_emb[
        image_idx
    ]

    txt = text_emb[
        text_idx
    ]

    prod = (
        img *
        txt
    )

    diff = np.abs(
        img -
        txt
    )

    cosine = (
        img *
        txt
    ).sum(
        axis=1,
        keepdims=True,
    )

    X = np.concatenate(
        [
            img,
            txt,
            prod,
            diff,
            cosine,
        ],
        axis=1,
    ).astype(
        np.float32
    )

    y = (
        pairs[
            "presence_label"
        ]
        .astype(
            np.float32
        )
        .to_numpy()
    )

    if X.shape[1] != 2049:
        raise RuntimeError(
            f"{split}: expected feature dim 2049, "
            f"got {X.shape}"
        )

    return {
        "pairs":
            pairs,

        "X":
            X,

        "y":
            y,

        "cosine":
            cosine[:, 0],
    }


class PresenceMLP(
    nn.Module
):

    def __init__(
        self,
        input_dim=2049,
    ):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(
                input_dim,
                256,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                256,
                64,
            ),

            nn.ReLU(),

            nn.Dropout(
                DROPOUT
            ),

            nn.Linear(
                64,
                1,
            ),
        )

    def forward(self, x):

        return (
            self.net(x)
            .squeeze(-1)
        )


def compute_metrics(
    pairs,
    scores,
):

    y = (
        pairs[
            "presence_label"
        ]
        .astype(int)
        .to_numpy()
    )

    pos_mask = (
        pairs[
            "pair_type"
        ]
        .eq(
            "POSITIVE"
        )
        .to_numpy()
    )

    hard_mask = (
        pairs[
            "pair_type"
        ]
        .eq(
            "PROXY_HARD_ABSENT"
        )
        .to_numpy()
    )

    easy_mask = (
        pairs[
            "pair_type"
        ]
        .eq(
            "PROXY_EASY_ABSENT"
        )
        .to_numpy()
    )

    ph = (
        pos_mask
        |
        hard_mask
    )

    pe = (
        pos_mask
        |
        easy_mask
    )

    return {
        "all_auc":
            safe_auc(
                y,
                scores,
            ),

        "all_ap":
            safe_ap(
                y,
                scores,
            ),

        "positive_vs_hard_auc":
            safe_auc(
                y[ph],
                scores[ph],
            ),

        "positive_vs_hard_ap":
            safe_ap(
                y[ph],
                scores[ph],
            ),

        "positive_vs_easy_auc":
            safe_auc(
                y[pe],
                scores[pe],
            ),

        "positive_vs_easy_ap":
            safe_ap(
                y[pe],
                scores[pe],
            ),
    }


def predict_scores(
    model,
    X,
    device,
):

    model.eval()

    scores = []

    with torch.no_grad():

        for start in range(
            0,
            len(X),
            1024,
        ):

            xb = torch.from_numpy(
                X[
                    start:
                    start + 1024
                ]
            ).to(device)

            logits = model(
                xb
            )

            prob = torch.sigmoid(
                logits
            )

            scores.append(
                prob.cpu().numpy()
            )

    return np.concatenate(
        scores
    )


def choose_train_threshold(
    pairs,
    scores,
):

    pos = scores[
        pairs[
            "presence_label"
        ]
        .eq(1)
        .to_numpy()
    ]

    threshold = float(
        np.quantile(
            pos,
            1.0
            -
            TARGET_TRAIN_RECALL,
        )
    )

    return threshold


def threshold_metrics(
    pairs,
    scores,
    threshold,
):

    pos = (
        pairs[
            "pair_type"
        ]
        .eq(
            "POSITIVE"
        )
        .to_numpy()
    )

    hard = (
        pairs[
            "pair_type"
        ]
        .eq(
            "PROXY_HARD_ABSENT"
        )
        .to_numpy()
    )

    easy = (
        pairs[
            "pair_type"
        ]
        .eq(
            "PROXY_EASY_ABSENT"
        )
        .to_numpy()
    )

    return {
        "positive_recall":
            float(
                np.mean(
                    scores[pos]
                    >=
                    threshold
                )
            ),

        "hard_negative_rejection":
            float(
                np.mean(
                    scores[hard]
                    <
                    threshold
                )
            ),

        "easy_negative_rejection":
            float(
                np.mean(
                    scores[easy]
                    <
                    threshold
                )
            ),
    }


def main():

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if
        torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device
    )

    # ========================================================
    # Load TRAIN + VAL only.
    # No TEST path exists in this script.
    # ========================================================

    train = load_split(
        "train"
    )

    val = load_split(
        "val"
    )

    print(
        "TRAIN:",
        train["X"].shape,
    )

    print(
        "VAL  :",
        val["X"].shape,
    )

    # ========================================================
    # TRAIN-only feature normalization
    # ========================================================

    feature_mean = (
        train["X"]
        .mean(
            axis=0,
            dtype=np.float64,
        )
        .astype(
            np.float32
        )
    )

    feature_std = (
        train["X"]
        .std(
            axis=0,
            dtype=np.float64,
        )
        .astype(
            np.float32
        )
    )

    feature_std[
        feature_std
        <
        1e-6
    ] = 1.0

    X_train = (
        (
            train["X"]
            -
            feature_mean
        )
        /
        feature_std
    ).astype(
        np.float32
    )

    X_val = (
        (
            val["X"]
            -
            feature_mean
        )
        /
        feature_std
    ).astype(
        np.float32
    )

    y_train = (
        train["y"]
        .astype(
            np.float32
        )
    )

    # Positive fraction = ~1/3,
    # so pos_weight ~= negatives / positives = 2.
    n_pos = float(
        np.sum(
            y_train
            ==
            1
        )
    )

    n_neg = float(
        np.sum(
            y_train
            ==
            0
        )
    )

    pos_weight_value = (
        n_neg
        /
        n_pos
    )

    print(
        "TRAIN positive:",
        int(n_pos),
    )

    print(
        "TRAIN negative:",
        int(n_neg),
    )

    print(
        "pos_weight:",
        pos_weight_value,
    )

    all_rows = []

    for seed in SEEDS:

        print()
        print("=" * 100)
        print(
            f"SEED {seed}"
        )
        print("=" * 100)

        set_seed(
            seed
        )

        model = PresenceMLP(
            input_dim=
                X_train.shape[1]
        ).to(
            device
        )

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR,
            weight_decay=
                WEIGHT_DECAY,
        )

        criterion = (
            nn.BCEWithLogitsLoss(
                pos_weight=
                    torch.tensor(
                        [
                            pos_weight_value
                        ],
                        dtype=torch.float32,
                        device=device,
                    )
            )
        )

        dataset = TensorDataset(
            torch.from_numpy(
                X_train
            ),
            torch.from_numpy(
                y_train
            ),
        )

        generator = (
            torch.Generator()
        )

        generator.manual_seed(
            seed
        )

        loader = DataLoader(
            dataset,
            batch_size=
                BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=
                generator,
        )

        best = None

        for epoch in range(
            1,
            EPOCHS + 1,
        ):

            model.train()

            losses = []

            for xb, yb in loader:

                xb = xb.to(
                    device
                )

                yb = yb.to(
                    device
                )

                optimizer.zero_grad(
                    set_to_none=True
                )

                logits = model(
                    xb
                )

                loss = criterion(
                    logits,
                    yb,
                )

                loss.backward()

                optimizer.step()

                losses.append(
                    float(
                        loss.item()
                    )
                )

            val_scores = (
                predict_scores(
                    model,
                    X_val,
                    device,
                )
            )

            val_metrics = (
                compute_metrics(
                    val["pairs"],
                    val_scores,
                )
            )

            current = (
                val_metrics[
                    "positive_vs_hard_auc"
                ]
            )

            if (
                best is None
                or
                current
                >
                best[
                    "hard_auc"
                ]
            ):

                best = {
                    "epoch":
                        epoch,

                    "hard_auc":
                        current,

                    "metrics":
                        copy.deepcopy(
                            val_metrics
                        ),

                    "state":
                        copy.deepcopy(
                            model.state_dict()
                        ),

                    "train_loss":
                        float(
                            np.mean(
                                losses
                            )
                        ),
                }

                print(
                    f"epoch={epoch:02d} "
                    f"loss={best['train_loss']:.6f} "
                    f"VAL hardAUC="
                    f"{current:.6f} "
                    f"allAUC="
                    f"{val_metrics['all_auc']:.6f}"
                )

        # ====================================================
        # Restore best VAL hard-AUC checkpoint
        # ====================================================

        model.load_state_dict(
            best["state"]
        )

        train_scores = (
            predict_scores(
                model,
                X_train,
                device,
            )
        )

        val_scores = (
            predict_scores(
                model,
                X_val,
                device,
            )
        )

        train_metrics = (
            compute_metrics(
                train["pairs"],
                train_scores,
            )
        )

        val_metrics = (
            compute_metrics(
                val["pairs"],
                val_scores,
            )
        )

        threshold = (
            choose_train_threshold(
                train["pairs"],
                train_scores,
            )
        )

        train_threshold = (
            threshold_metrics(
                train["pairs"],
                train_scores,
                threshold,
            )
        )

        val_threshold = (
            threshold_metrics(
                val["pairs"],
                val_scores,
                threshold,
            )
        )

        # ====================================================
        # Save predictions
        # ====================================================

        train_pred = (
            train["pairs"]
            .copy()
        )

        train_pred[
            "presence_score_v1"
        ] = train_scores

        val_pred = (
            val["pairs"]
            .copy()
        )

        val_pred[
            "presence_score_v1"
        ] = val_scores

        train_pred.to_csv(
            OUT_ROOT /
            f"seed{seed}_train_predictions.csv",
            index=False,
        )

        val_pred.to_csv(
            OUT_ROOT /
            f"seed{seed}_val_predictions.csv",
            index=False,
        )

        ckpt = {
            "seed":
                seed,

            "epoch":
                best[
                    "epoch"
                ],

            "model_state_dict":
                model.state_dict(),

            "feature_mean":
                torch.from_numpy(
                    feature_mean
                ),

            "feature_std":
                torch.from_numpy(
                    feature_std
                ),

            "input_dim":
                int(
                    X_train.shape[1]
                ),

            "threshold":
                threshold,

            "train_metrics":
                train_metrics,

            "val_metrics":
                val_metrics,

            "train_threshold_metrics":
                train_threshold,

            "val_threshold_metrics":
                val_threshold,

            "config": {
                "hidden":
                    [
                        256,
                        64,
                    ],

                "dropout":
                    DROPOUT,

                "lr":
                    LR,

                "weight_decay":
                    WEIGHT_DECAY,

                "epochs":
                    EPOCHS,

                "batch_size":
                    BATCH_SIZE,

                "selection":
                    "max VAL positive_vs_hard_auc",

                "threshold":
                    (
                        "TRAIN positive "
                        "1st percentile"
                    ),

                "test_used":
                    False,
            },
        }

        torch.save(
            ckpt,
            OUT_ROOT /
            f"seed{seed}_best.pt",
        )

        row = {
            "seed":
                seed,

            "epoch":
                best[
                    "epoch"
                ],

            "train_all_auc":
                train_metrics[
                    "all_auc"
                ],

            "train_hard_auc":
                train_metrics[
                    "positive_vs_hard_auc"
                ],

            "val_all_auc":
                val_metrics[
                    "all_auc"
                ],

            "val_all_ap":
                val_metrics[
                    "all_ap"
                ],

            "val_hard_auc":
                val_metrics[
                    "positive_vs_hard_auc"
                ],

            "val_hard_ap":
                val_metrics[
                    "positive_vs_hard_ap"
                ],

            "val_easy_auc":
                val_metrics[
                    "positive_vs_easy_auc"
                ],

            "threshold":
                threshold,

            "val_positive_recall":
                val_threshold[
                    "positive_recall"
                ],

            "val_hard_rejection":
                val_threshold[
                    "hard_negative_rejection"
                ],

            "val_easy_rejection":
                val_threshold[
                    "easy_negative_rejection"
                ],
        }

        all_rows.append(
            row
        )

        print()
        print(
            "BEST epoch:",
            row["epoch"]
        )

        print(
            "VAL hard AUC:",
            f"{row['val_hard_auc']:.6f}"
        )

        print(
            "VAL positive recall:",
            f"{100*row['val_positive_recall']:.3f}%"
        )

        print(
            "VAL hard rejection:",
            f"{100*row['val_hard_rejection']:.3f}%"
        )

        print(
            "VAL easy rejection:",
            f"{100*row['val_easy_rejection']:.3f}%"
        )

        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ========================================================
    # MULTI-SEED SUMMARY
    # ========================================================

    result = pd.DataFrame(
        all_rows
    )

    result.to_csv(
        OUT_ROOT /
        "per_seed.csv",
        index=False,
    )

    def mean_std(col):

        x = (
            result[col]
            .to_numpy(
                dtype=float
            )
        )

        return {
            "mean":
                float(
                    x.mean()
                ),

            "std_sample":
                float(
                    x.std(
                        ddof=1
                    )
                ),
        }

    baseline = {}

    if BASELINE_SUMMARY.exists():

        baseline = json.loads(
            BASELINE_SUMMARY
            .read_text()
        )

    summary = {
        "architecture":
            (
                "[image,text,image*text,"
                "abs(image-text),cosine]"
                " -> MLP(256,64) -> presence"
            ),

        "seeds":
            SEEDS,

        "selection":
            "best VAL positive_vs_hard_auc",

        "threshold":
            (
                "per-seed TRAIN positive "
                "1st percentile"
            ),

        "val_hard_auc":
            mean_std(
                "val_hard_auc"
            ),

        "val_all_auc":
            mean_std(
                "val_all_auc"
            ),

        "val_positive_recall":
            mean_std(
                "val_positive_recall"
            ),

        "val_hard_rejection":
            mean_std(
                "val_hard_rejection"
            ),

        "val_easy_rejection":
            mean_std(
                "val_easy_rejection"
            ),

        "corrected_clip_baseline":
            baseline.get(
                "val",
                {}
            ),

        "clip_threshold_metrics":
            baseline.get(
                "val_threshold_metrics",
                {}
            ),

        "test_used":
            False,
    }

    (
        OUT_ROOT /
        "summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("=" * 100)
    print(
        "PRESENCE VERIFIER V1 — MULTI-SEED"
    )
    print("=" * 100)

    print(
        result.to_string(
            index=False,
            float_format=
                lambda x:
                    f"{x:.6f}",
        )
    )

    print()

    for col in [
        "val_hard_auc",
        "val_all_auc",
        "val_positive_recall",
        "val_hard_rejection",
        "val_easy_rejection",
    ]:

        s = mean_std(
            col
        )

        print(
            f"{col:24s}: "
            f"{s['mean']:.6f} "
            f"± "
            f"{s['std_sample']:.6f}"
        )

    print()
    print(
        "TEST ACCESSED: NO"
    )


if __name__ == "__main__":
    main()
