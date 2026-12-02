#!/usr/bin/env python3

import os
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import balanced_accuracy_score


QUERY_CSV = (
    "generated/query_semantic_v1/"
    "pecv_text_only_query_clip.csv"
)

HS_PATH = (
    "outputs/pecv_countgd_baseline/"
    "decoder_embedding_audit/text_only/"
    "decoder_embeddings.npy"
)

GT_PATH = (
    "generated/presence/"
    "pecv_count_ground_truth.csv"
)

OUT_DIR = Path(
    "generated/query_semantic_v1"
)

OUT_SUMMARY = (
    OUT_DIR /
    "semantic_soft_count_results.csv"
)

OUT_QUERY = (
    OUT_DIR /
    "semantic_soft_query_oof.csv"
)


def rmse(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return float(
        np.sqrt(
            np.mean((y - p) ** 2)
        )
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

    best_t = None
    best_bacc = -1.0

    for t in thresholds:

        pred = (
            score >= t
        ).astype(int)

        bacc = balanced_accuracy_score(
            y,
            pred,
        )

        if bacc > best_bacc:
            best_bacc = bacc
            best_t = float(t)

    return best_t


def oof_semantic(
    X,
    df,
):

    labels = (
        df["semantic_label"]
        .to_numpy(int)
    )

    clean_idx = np.where(
        labels >= 0
    )[0]

    groups = (
        df["file_name"]
        .astype(str)
        .to_numpy()
    )

    clean_groups = (
        groups[clean_idx]
    )

    splitter = GroupKFold(
        n_splits=5
    )

    prob = np.full(
        len(df),
        np.nan,
        dtype=np.float64,
    )

    threshold_per_row = np.full(
        len(df),
        np.nan,
        dtype=np.float64,
    )

    for fold, (
        tr_rel,
        va_rel,
    ) in enumerate(
        splitter.split(
            X[clean_idx],
            labels[clean_idx],
            clean_groups,
        ),
        start=1,
    ):

        tr = clean_idx[tr_rel]

        val_images = np.unique(
            clean_groups[va_rel]
        )

        va = np.where(
            np.isin(
                groups,
                val_images,
            )
        )[0]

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
            labels[tr],
        )

        train_prob = (
            model.predict_proba(
                X[tr]
            )[:, 1]
        )

        t = best_threshold(
            labels[tr],
            train_prob,
        )

        val_prob = (
            model.predict_proba(
                X[va]
            )[:, 1]
        )

        prob[va] = val_prob
        threshold_per_row[va] = t

        print(
            f"fold={fold} "
            f"train={len(tr):4d} "
            f"val_all={len(va):4d} "
            f"threshold={t:.4f}"
        )

    if np.isnan(prob).any():
        raise RuntimeError(
            "Missing OOF probabilities."
        )

    return (
        prob,
        threshold_per_row,
    )


def metrics(
    pairs,
    col,
):

    gt = (
        pairs["gt_count"]
        .to_numpy(float)
    )

    pred = (
        pairs[col]
        .to_numpy(float)
    )

    pos = (
        pairs["gt_presence"]
        .to_numpy(int)
        == 1
    )

    neg = ~pos

    ae = np.abs(
        pred - gt
    )

    return {
        "method": col,

        "overall_mae":
            float(ae.mean()),

        "overall_rmse":
            rmse(gt, pred),

        "positive_mae":
            float(
                ae[pos].mean()
            ),

        "positive_rmse":
            rmse(
                gt[pos],
                pred[pos],
            ),

        "positive_signed_error":
            float(
                (
                    pred[pos]
                    -
                    gt[pos]
                ).mean()
            ),

        "absent_mean_false_count":
            float(
                pred[neg].mean()
            ),

        "absent_zero_accuracy":
            float(
                (
                    pred[neg]
                    == 0
                ).mean()
            ),
    }


def main():

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = pd.read_csv(
        QUERY_CSV
    )

    hs_all = np.load(
        HS_PATH
    ).astype(np.float32)

    hs = hs_all[
        df["embedding_index"]
        .to_numpy(int)
    ]

    score = (
        df["pos_official_score"]
        .to_numpy(np.float32)
        [:, None]
    )

    clip = (
        df["clip_target_similarity"]
        .to_numpy(np.float32)
        [:, None]
    )

    feature_sets = {
        "SCORE_CLIP":
            np.concatenate(
                [score, clip],
                axis=1,
            ),

        "HS_SCORE_CLIP":
            np.concatenate(
                [hs, score, clip],
                axis=1,
            ),
    }

    gt = (
        pd.read_csv(GT_PATH)[
            [
                "file_name",
                "query",
                "gt_presence",
                "gt_count",
            ]
        ]
        .drop_duplicates(
            [
                "file_name",
                "query",
            ]
        )
        .reset_index(drop=True)
    )

    raw = (
        df.groupby(
            ["file_name", "query"]
        )
        .size()
        .rename("RAW")
        .reset_index()
    )

    pairs = gt.merge(
        raw,
        on=[
            "file_name",
            "query",
        ],
        how="left",
    )

    pairs["RAW"] = (
        pairs["RAW"]
        .fillna(0)
        .astype(float)
    )

    results = [
        metrics(
            pairs,
            "RAW",
        )
    ]

    for name, X in feature_sets.items():

        print()
        print("=" * 90)
        print(name)
        print("=" * 90)

        prob, threshold = (
            oof_semantic(
                X,
                df,
            )
        )

        # HARD
        hard = (
            prob >= threshold
        ).astype(np.float32)

        # SOFT:
        # Above threshold -> untouched.
        # Below threshold -> attenuated,
        # never abruptly deleted.
        soft = np.minimum(
            1.0,
            prob
            /
            np.maximum(
                threshold,
                1e-6,
            ),
        ).astype(np.float32)

        df[
            f"{name}_prob"
        ] = prob

        df[
            f"{name}_threshold"
        ] = threshold

        df[
            f"{name}_hard"
        ] = hard

        df[
            f"{name}_soft"
        ] = soft

        hard_pair = (
            df.groupby(
                [
                    "file_name",
                    "query",
                ]
            )[
                f"{name}_hard"
            ]
            .sum()
            .rename(
                f"{name}_HARD"
            )
            .reset_index()
        )

        soft_pair = (
            df.groupby(
                [
                    "file_name",
                    "query",
                ]
            )[
                f"{name}_soft"
            ]
            .sum()
            .rename(
                f"{name}_SOFT"
            )
            .reset_index()
        )

        pairs = pairs.merge(
            hard_pair,
            on=[
                "file_name",
                "query",
            ],
            how="left",
        )

        pairs = pairs.merge(
            soft_pair,
            on=[
                "file_name",
                "query",
            ],
            how="left",
        )

        pairs[
            f"{name}_HARD"
        ] = (
            pairs[
                f"{name}_HARD"
            ]
            .fillna(0)
        )

        pairs[
            f"{name}_SOFT"
        ] = (
            pairs[
                f"{name}_SOFT"
            ]
            .fillna(0)
        )

        results.append(
            metrics(
                pairs,
                f"{name}_HARD",
            )
        )

        results.append(
            metrics(
                pairs,
                f"{name}_SOFT",
            )
        )

    out = pd.DataFrame(
        results
    )

    print()
    print("=" * 110)
    print("SOFT SEMANTIC COUNT RESULTS")
    print("=" * 110)

    print(
        out.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}",
        )
    )

    out.to_csv(
        OUT_SUMMARY,
        index=False,
    )

    df.to_csv(
        OUT_QUERY,
        index=False,
    )

    print()
    print(
        "Saved:",
        OUT_SUMMARY,
    )

    print(
        "Saved:",
        OUT_QUERY,
    )

    print()
    print(
        "PECV diagnostic only."
    )

    print(
        "V4 instance resolver is NOT "
        "combined yet."
    )

    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
