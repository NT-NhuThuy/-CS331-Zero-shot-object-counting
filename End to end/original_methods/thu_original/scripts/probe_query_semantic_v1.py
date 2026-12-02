#!/usr/bin/env python3

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

CSV_PATH = (
    "generated/query_semantic_v1/"
    "pecv_text_only_query_clip.csv"
)

HS_PATH = (
    "outputs/pecv_countgd_baseline/"
    "decoder_embedding_audit/text_only/"
    "decoder_embeddings.npy"
)

OUT_PATH = (
    "generated/query_semantic_v1/"
    "semantic_probe_results.csv"
)


def best_threshold(y, score):

    values = np.unique(score)

    if len(values) > 400:
        thresholds = np.quantile(
            values,
            np.linspace(
                0.01,
                0.99,
                300,
            ),
        )
    else:
        thresholds = values

    best_t = 0.5
    best_bacc = -1.0

    for t in thresholds:

        pred = (
            score >= t
        ).astype(int)

        bacc = (
            balanced_accuracy_score(
                y,
                pred,
            )
        )

        if bacc > best_bacc:
            best_bacc = bacc
            best_t = float(t)

    return best_t


def evaluate(
    name,
    X,
    y,
    groups,
):

    splitter = GroupKFold(
        n_splits=5
    )

    oof_score = np.zeros(
        len(y),
        dtype=np.float64,
    )

    oof_pred = np.zeros(
        len(y),
        dtype=np.int64,
    )

    fold_thresholds = []

    for fold, (
        tr,
        va,
    ) in enumerate(
        splitter.split(
            X,
            y,
            groups,
        ),
        start=1,
    ):

        model = Pipeline([
            (
                "scale",
                StandardScaler(),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    C=1.0,
                    solver="liblinear",
                ),
            ),
        ])

        model.fit(
            X[tr],
            y[tr],
        )

        train_score = (
            model.predict_proba(
                X[tr]
            )[:, 1]
        )

        threshold = (
            best_threshold(
                y[tr],
                train_score,
            )
        )

        val_score = (
            model.predict_proba(
                X[va]
            )[:, 1]
        )

        val_pred = (
            val_score >= threshold
        ).astype(int)

        oof_score[va] = val_score
        oof_pred[va] = val_pred

        fold_thresholds.append(
            threshold
        )

        print(
            f"{name:24s} "
            f"fold={fold} "
            f"n_train={len(tr):4d} "
            f"n_val={len(va):4d} "
            f"threshold={threshold:.4f}"
        )

    neg = (
        y == 0
    )

    specificity = float(
        (
            oof_pred[neg] == 0
        ).mean()
    )

    result = {
        "feature_set": name,

        "roc_auc":
            roc_auc_score(
                y,
                oof_score,
            ),

        "average_precision":
            average_precision_score(
                y,
                oof_score,
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y,
                oof_pred,
            ),

        "precision":
            precision_score(
                y,
                oof_pred,
                zero_division=0,
            ),

        "recall_target":
            recall_score(
                y,
                oof_pred,
                zero_division=0,
            ),

        "absent_rejection":
            specificity,

        "f1":
            f1_score(
                y,
                oof_pred,
                zero_division=0,
            ),

        "mean_threshold":
            float(
                np.mean(
                    fold_thresholds
                )
            ),
    }

    return result


def main():

    df = pd.read_csv(
        CSV_PATH
    )

    hs_all = np.load(
        HS_PATH
    ).astype(np.float32)

    # ---------------------------------------------------------
    # Clean supervision only
    # ---------------------------------------------------------

    clean = (
        df["semantic_label"]
        .to_numpy(int)
        >= 0
    )

    sdf = (
        df.loc[clean]
        .copy()
        .reset_index(drop=True)
    )

    embedding_indices = (
        sdf[
            "embedding_index"
        ]
        .to_numpy(int)
    )

    hs = (
        hs_all[
            embedding_indices
        ]
    )

    y = (
        sdf[
            "semantic_label"
        ]
        .to_numpy(int)
    )

    score = (
        sdf[
            "pos_official_score"
        ]
        .to_numpy(
            np.float32
        )
        [:, None]
    )

    clip = (
        sdf[
            "clip_target_similarity"
        ]
        .to_numpy(
            np.float32
        )
        [:, None]
    )

    # CRITICAL:
    # Same image never appears in both train/val folds.
    groups = (
        sdf[
            "file_name"
        ]
        .astype(str)
        .to_numpy()
    )

    print("=" * 100)
    print("QUERY SEMANTIC V1 — IMAGE-GROUPED OOF")
    print("=" * 100)

    print(
        "Rows:",
        len(sdf),
    )

    print(
        "Positive:",
        int((y == 1).sum()),
    )

    print(
        "Negative:",
        int((y == 0).sum()),
    )

    print(
        "Images:",
        len(
            np.unique(groups)
        ),
    )

    print(
        "HS:",
        hs.shape,
    )

    print()
    print("TEST split was NOT accessed.")
    print()

    feature_sets = {
        "SCORE":
            score,

        "CLIP_CROP_TEXT":
            clip,

        "HS":
            hs,

        "SCORE+CLIP":
            np.concatenate(
                [
                    score,
                    clip,
                ],
                axis=1,
            ),

        "HS+SCORE":
            np.concatenate(
                [
                    hs,
                    score,
                ],
                axis=1,
            ),

        "HS+SCORE+CLIP":
            np.concatenate(
                [
                    hs,
                    score,
                    clip,
                ],
                axis=1,
            ),
    }

    results = []

    for name, X in (
        feature_sets.items()
    ):

        print()
        print("-" * 100)

        result = evaluate(
            name,
            X,
            y,
            groups,
        )

        results.append(
            result
        )

    out = pd.DataFrame(
        results
    )

    out = out.sort_values(
        "roc_auc",
        ascending=False,
    )

    print()
    print("=" * 100)
    print("FINAL RESULTS")
    print("=" * 100)

    print(
        out.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}",
        )
    )

    out.to_csv(
        OUT_PATH,
        index=False,
    )

    print()
    print(
        "Saved:",
        OUT_PATH,
    )

    print()
    print(
        "IMPORTANT: this is a PECV diagnostic, "
        "not the final class-disjoint semantic verifier."
    )

    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
