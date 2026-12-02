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

GT_CANDIDATES = [
    "generated/presence/pecv_count_ground_truth.csv",
    "generated/presence/pecv_val154_count_gt.csv",
]

OUT_DIR = Path(
    "generated/query_semantic_v1"
)

SUMMARY_OUT = (
    OUT_DIR /
    "semantic_count_impact_results.csv"
)

PAIR_OUT = (
    OUT_DIR /
    "semantic_count_impact_per_pair.csv"
)


def rmse(y_true, y_pred):

    y_true = np.asarray(
        y_true,
        dtype=float,
    )

    y_pred = np.asarray(
        y_pred,
        dtype=float,
    )

    return float(
        np.sqrt(
            np.mean(
                (
                    y_true
                    -
                    y_pred
                ) ** 2
            )
        )
    )


def best_threshold(
    y,
    score,
):

    y = np.asarray(
        y,
        dtype=int,
    )

    score = np.asarray(
        score,
        dtype=float,
    )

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


def load_gt():

    for path in GT_CANDIDATES:

        if os.path.exists(path):

            print(
                "Using GT:",
                path,
            )

            gt = pd.read_csv(path)

            required = [
                "file_name",
                "query",
                "gt_presence",
                "gt_count",
            ]

            missing = [
                c
                for c in required
                if c not in gt.columns
            ]

            if missing:

                raise RuntimeError(
                    f"{path} missing columns: "
                    f"{missing}"
                )

            gt = (
                gt[required]
                .drop_duplicates()
                .copy()
            )

            # Verify no conflicting labels
            conflict = (
                gt.groupby(
                    ["file_name", "query"]
                )
                .agg({
                    "gt_presence":
                        "nunique",
                    "gt_count":
                        "nunique",
                })
            )

            if (
                (conflict > 1)
                .any(axis=None)
            ):

                raise RuntimeError(
                    "Conflicting pair GT found."
                )

            gt = (
                gt.drop_duplicates(
                    ["file_name", "query"]
                )
                .reset_index(drop=True)
            )

            return gt

    raise FileNotFoundError(
        "No PECV count GT file found."
    )


def build_oof_predictions(
    name,
    X_all,
    df,
):

    labels = (
        df[
            "semantic_label"
        ]
        .to_numpy(int)
    )

    clean_mask = (
        labels >= 0
    )

    clean_idx = np.where(
        clean_mask
    )[0]

    y_clean = (
        labels[
            clean_idx
        ]
    )

    groups_all = (
        df[
            "file_name"
        ]
        .astype(str)
        .to_numpy()
    )

    groups_clean = (
        groups_all[
            clean_idx
        ]
    )

    X_clean = (
        X_all[
            clean_idx
        ]
    )

    splitter = GroupKFold(
        n_splits=5
    )

    oof_score = np.full(
        len(df),
        np.nan,
        dtype=np.float64,
    )

    oof_keep = np.full(
        len(df),
        -1,
        dtype=np.int8,
    )

    fold_thresholds = []

    for fold, (
        tr_rel,
        va_rel,
    ) in enumerate(
        splitter.split(
            X_clean,
            y_clean,
            groups_clean,
        ),
        start=1,
    ):

        train_global = (
            clean_idx[
                tr_rel
            ]
        )

        val_groups = np.unique(
            groups_clean[
                va_rel
            ]
        )

        val_all = np.where(
            np.isin(
                groups_all,
                val_groups,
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
            X_all[
                train_global
            ],
            labels[
                train_global
            ],
        )

        train_score = (
            model.predict_proba(
                X_all[
                    train_global
                ]
            )[:, 1]
        )

        threshold = (
            best_threshold(
                labels[
                    train_global
                ],
                train_score,
            )
        )

        val_score = (
            model.predict_proba(
                X_all[
                    val_all
                ]
            )[:, 1]
        )

        val_keep = (
            val_score
            >=
            threshold
        ).astype(np.int8)

        oof_score[
            val_all
        ] = val_score

        oof_keep[
            val_all
        ] = val_keep

        fold_thresholds.append(
            threshold
        )

        print(
            f"{name:20s} "
            f"fold={fold} "
            f"train_clean={len(train_global):4d} "
            f"val_all={len(val_all):4d} "
            f"threshold={threshold:.4f}"
        )

    if np.isnan(
        oof_score
    ).any():

        bad = np.where(
            np.isnan(
                oof_score
            )
        )[0]

        raise RuntimeError(
            f"{name}: missing OOF scores "
            f"for {len(bad)} rows"
        )

    return (
        oof_score,
        oof_keep,
        float(
            np.mean(
                fold_thresholds
            )
        ),
    )


def pair_metrics(
    df_pair,
    pred_col,
):

    gt = (
        df_pair[
            "gt_count"
        ]
        .to_numpy(float)
    )

    pred = (
        df_pair[
            pred_col
        ]
        .to_numpy(float)
    )

    present = (
        df_pair[
            "gt_presence"
        ]
        .to_numpy(int)
        == 1
    )

    absent = ~present

    abs_err = np.abs(
        pred - gt
    )

    result = {
        "overall_mae":
            float(
                abs_err.mean()
            ),

        "overall_rmse":
            rmse(
                gt,
                pred,
            ),

        "positive_mae":
            float(
                abs_err[
                    present
                ].mean()
            ),

        "positive_rmse":
            rmse(
                gt[
                    present
                ],
                pred[
                    present
                ],
            ),

        "positive_mean_signed_error":
            float(
                (
                    pred[
                        present
                    ]
                    -
                    gt[
                        present
                    ]
                ).mean()
            ),

        "absent_mean_false_count":
            float(
                pred[
                    absent
                ].mean()
            ),

        "absent_zero_count_accuracy":
            float(
                (
                    pred[
                        absent
                    ]
                    == 0
                ).mean()
            ),

        "absent_nonzero_rate":
            float(
                (
                    pred[
                        absent
                    ]
                    > 0
                ).mean()
            ),
    }

    return result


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
    ).astype(
        np.float32
    )

    if len(df) != len(hs_all):

        raise RuntimeError(
            f"CSV/HS mismatch: "
            f"{len(df)} vs {len(hs_all)}"
        )

    # Preserve exact embedding mapping.
    emb_idx = (
        df[
            "embedding_index"
        ]
        .to_numpy(int)
    )

    hs = (
        hs_all[
            emb_idx
        ]
    )

    score = (
        df[
            "pos_official_score"
        ]
        .to_numpy(
            np.float32
        )
        [:, None]
    )

    clip = (
        df[
            "clip_target_similarity"
        ]
        .to_numpy(
            np.float32
        )
        [:, None]
    )

    feature_sets = {
        "SCORE":
            score,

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

    gt_pairs = load_gt()

    print()
    print("=" * 100)
    print(
        "QUERY SEMANTIC V1 — COUNT IMPACT"
    )
    print("=" * 100)

    print(
        "Query rows:",
        len(df),
    )

    print(
        "GT pairs:",
        len(gt_pairs),
    )

    print(
        "Images:",
        gt_pairs[
            "file_name"
        ].nunique(),
    )

    print(
        "Present pairs:",
        int(
            (
                gt_pairs[
                    "gt_presence"
                ]
                == 1
            ).sum()
        ),
    )

    print(
        "Absent pairs:",
        int(
            (
                gt_pairs[
                    "gt_presence"
                ]
                == 0
            ).sum()
        ),
    )

    print()
    print(
        "TEST split was NOT accessed."
    )

    # ---------------------------------------------------------
    # Raw CountGD retained-query count
    # ---------------------------------------------------------

    raw_count = (
        df.groupby(
            [
                "file_name",
                "query",
            ]
        )
        .size()
        .rename(
            "RAW"
        )
        .reset_index()
    )

    pair_table = (
        gt_pairs.merge(
            raw_count,
            on=[
                "file_name",
                "query",
            ],
            how="left",
        )
    )

    pair_table[
        "RAW"
    ] = (
        pair_table[
            "RAW"
        ]
        .fillna(0)
        .astype(int)
    )

    results = []

    raw_metrics = (
        pair_metrics(
            pair_table,
            "RAW",
        )
    )

    raw_metrics[
        "method"
    ] = "RAW_COUNTGD"

    raw_metrics[
        "mean_threshold"
    ] = np.nan

    results.append(
        raw_metrics
    )

    # ---------------------------------------------------------
    # Semantic filtering
    # ---------------------------------------------------------

    for name, X in (
        feature_sets.items()
    ):

        print()
        print("-" * 100)

        (
            oof_score,
            oof_keep,
            mean_threshold,
        ) = build_oof_predictions(
            name,
            X,
            df,
        )

        df[
            f"{name}_prob"
        ] = oof_score

        df[
            f"{name}_keep"
        ] = oof_keep

        filtered = (
            df.groupby(
                [
                    "file_name",
                    "query",
                ]
            )[
                f"{name}_keep"
            ]
            .sum()
            .rename(name)
            .reset_index()
        )

        pair_table = (
            pair_table.merge(
                filtered,
                on=[
                    "file_name",
                    "query",
                ],
                how="left",
            )
        )

        pair_table[
            name
        ] = (
            pair_table[
                name
            ]
            .fillna(0)
            .astype(int)
        )

        metrics = (
            pair_metrics(
                pair_table,
                name,
            )
        )

        metrics[
            "method"
        ] = name

        metrics[
            "mean_threshold"
        ] = mean_threshold

        results.append(
            metrics
        )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------

    result_df = pd.DataFrame(
        results
    )

    cols = [
        "method",
        "overall_mae",
        "overall_rmse",
        "positive_mae",
        "positive_rmse",
        "positive_mean_signed_error",
        "absent_mean_false_count",
        "absent_zero_count_accuracy",
        "absent_nonzero_rate",
        "mean_threshold",
    ]

    result_df = (
        result_df[
            cols
        ]
    )

    print()
    print("=" * 100)
    print("COUNT IMPACT RESULTS")
    print("=" * 100)

    print(
        result_df.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.6f}",
        )
    )

    result_df.to_csv(
        SUMMARY_OUT,
        index=False,
    )

    pair_table.to_csv(
        PAIR_OUT,
        index=False,
    )

    print()
    print(
        "Saved:",
        SUMMARY_OUT,
    )

    print(
        "Saved:",
        PAIR_OUT,
    )

    print()
    print(
        "IMPORTANT:"
    )

    print(
        "This evaluates HARD query rejection "
        "only as a PECV diagnostic."
    )

    print(
        "It does NOT yet include the V4 "
        "REDUCE/EXPAND instance resolver."
    )

    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
