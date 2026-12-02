#!/usr/bin/env python3

import ast
import os
import numpy as np
import pandas as pd

from scipy.optimize import linear_sum_assignment

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

import evaluate_hs_relation_oof as base


OUT_DIR = (
    "outputs/pecv_countgd_baseline/"
    "pairwise_duplicate_oof"
)


# ============================================================
# UTILS
# ============================================================

def get_single_gt_id(value):

    if pd.isna(value):
        return None

    if isinstance(
        value,
        (int, np.integer),
    ):
        return int(value)

    if isinstance(
        value,
        (float, np.floating),
    ):
        if np.isnan(value):
            return None
        return int(value)

    s = str(value).strip()

    try:
        obj = ast.literal_eval(s)
    except Exception:
        obj = s

    if isinstance(
        obj,
        (list, tuple, set),
    ):

        obj = list(obj)

        if len(obj) != 1:
            return None

        return int(obj[0])

    try:
        return int(
            float(obj)
        )
    except Exception:
        return None


def pair_iou(a, b):

    xx0 = max(
        a["x0"],
        b["x0"],
    )

    yy0 = max(
        a["y0"],
        b["y0"],
    )

    xx1 = min(
        a["x1"],
        b["x1"],
    )

    yy1 = min(
        a["y1"],
        b["y1"],
    )

    iw = max(
        0.0,
        xx1 - xx0,
    )

    ih = max(
        0.0,
        yy1 - yy0,
    )

    inter = iw * ih

    area_a = max(
        1e-8,
        (
            a["x1"] - a["x0"]
        )
        *
        (
            a["y1"] - a["y0"]
        ),
    )

    area_b = max(
        1e-8,
        (
            b["x1"] - b["x0"]
        )
        *
        (
            b["y1"] - b["y0"]
        ),
    )

    union = (
        area_a
        +
        area_b
        -
        inter
    )

    return (
        inter
        /
        max(
            union,
            1e-8,
        )
    )


def cosine_similarity(x, y):

    nx = np.linalg.norm(x)
    ny = np.linalg.norm(y)

    if nx < 1e-8 or ny < 1e-8:
        return 0.0

    return float(
        np.dot(x, y)
        /
        (nx * ny)
    )


def build_pairs(
    df,
    embeddings,
):

    rows = []

    # Clean atomic proposals only.
    #
    # MATCH + DUPLICATE_BOX with exactly one GT point.
    clean = df[
        (
            df["inside_gt_count"] == 1
        )
        &
        (
            df["status"].isin(
                [
                    "MATCH",
                    "DUPLICATE_BOX",
                ]
            )
        )
    ].copy()

    clean["gt_id"] = (
        clean["inside_gt_indices"]
        .apply(
            get_single_gt_id
        )
    )

    clean = clean[
        clean["gt_id"].notna()
    ].copy()

    clean["gt_id"] = (
        clean["gt_id"]
        .astype(int)
    )

    for (
        file_name,
        query,
    ), group in clean.groupby(
        [
            "file_name",
            "query",
        ],
        sort=False,
    ):

        group = (
            group
            .reset_index(
                drop=True
            )
        )

        n = len(group)

        if n < 2:
            continue

        for i in range(n):

            ri = group.iloc[i]

            hi = embeddings[
                int(
                    ri[
                        "embedding_index"
                    ]
                )
            ]

            for j in range(
                i + 1,
                n,
            ):

                rj = group.iloc[j]

                hj = embeddings[
                    int(
                        rj[
                            "embedding_index"
                        ]
                    )
                ]

                iou = pair_iou(
                    ri,
                    rj,
                )

                cxi = (
                    ri["x0"]
                    +
                    ri["x1"]
                ) / 2.0

                cyi = (
                    ri["y0"]
                    +
                    ri["y1"]
                ) / 2.0

                cxj = (
                    rj["x0"]
                    +
                    rj["x1"]
                ) / 2.0

                cyj = (
                    rj["y0"]
                    +
                    rj["y1"]
                ) / 2.0

                center_dist = float(
                    np.hypot(
                        cxi - cxj,
                        cyi - cyj,
                    )
                )

                wi = max(
                    1e-8,
                    ri["x1"]
                    -
                    ri["x0"],
                )

                hi_box = max(
                    1e-8,
                    ri["y1"]
                    -
                    ri["y0"],
                )

                wj = max(
                    1e-8,
                    rj["x1"]
                    -
                    rj["x0"],
                )

                hj_box = max(
                    1e-8,
                    rj["y1"]
                    -
                    rj["y0"],
                )

                diag_i = np.hypot(
                    wi,
                    hi_box,
                )

                diag_j = np.hypot(
                    wj,
                    hj_box,
                )

                center_dist_norm = (
                    center_dist
                    /
                    (
                        (
                            diag_i
                            +
                            diag_j
                        )
                        / 2.0
                        +
                        1e-8
                    )
                )

                area_i = (
                    wi
                    *
                    hi_box
                )

                area_j = (
                    wj
                    *
                    hj_box
                )

                area_ratio = (
                    min(
                        area_i,
                        area_j,
                    )
                    /
                    max(
                        area_i,
                        area_j,
                        1e-8,
                    )
                )

                width_ratio = (
                    min(
                        wi,
                        wj,
                    )
                    /
                    max(
                        wi,
                        wj,
                    )
                )

                height_ratio = (
                    min(
                        hi_box,
                        hj_box,
                    )
                    /
                    max(
                        hi_box,
                        hj_box,
                    )
                )

                # ------------------------------------------------
                # Candidate pruning
                #
                # Keep overlapping OR spatially close pairs.
                #
                # This prevents huge O(N^2) datasets and focuses
                # on plausible duplicate relationships.
                # ------------------------------------------------

                if (
                    iou < 0.01
                    and
                    center_dist_norm > 1.5
                ):
                    continue

                same_instance = int(
                    int(
                        ri["gt_id"]
                    )
                    ==
                    int(
                        rj["gt_id"]
                    )
                )

                cos = (
                    cosine_similarity(
                        hi,
                        hj,
                    )
                )

                l2 = float(
                    np.linalg.norm(
                        hi - hj
                    )
                )

                abs_diff = np.abs(
                    hi - hj
                )

                rows.append(
                    {
                        "file_name":
                            file_name,

                        "query":
                            query,

                        "gt_i":
                            int(
                                ri["gt_id"]
                            ),

                        "gt_j":
                            int(
                                rj["gt_id"]
                            ),

                        "same_instance":
                            same_instance,

                        # ------------------------------
                        # Geometry
                        # ------------------------------

                        "iou":
                            iou,

                        "center_dist_norm":
                            center_dist_norm,

                        "area_ratio":
                            area_ratio,

                        "width_ratio":
                            width_ratio,

                        "height_ratio":
                            height_ratio,

                        "score_diff":
                            abs(
                                float(
                                    ri["score"]
                                )
                                -
                                float(
                                    rj["score"]
                                )
                            ),

                        "score_min":
                            min(
                                float(
                                    ri["score"]
                                ),
                                float(
                                    rj["score"]
                                ),
                            ),

                        "score_max":
                            max(
                                float(
                                    ri["score"]
                                ),
                                float(
                                    rj["score"]
                                ),
                            ),

                        # ------------------------------
                        # Decoder latent relation
                        # ------------------------------

                        "hs_cosine":
                            cos,

                        "hs_l2":
                            l2,

                        "hs_absdiff_mean":
                            float(
                                abs_diff.mean()
                            ),

                        "hs_absdiff_max":
                            float(
                                abs_diff.max()
                            ),

                        "hs_norm_ratio":
                            float(
                                min(
                                    np.linalg.norm(
                                        hi
                                    ),
                                    np.linalg.norm(
                                        hj
                                    ),
                                )
                                /
                                (
                                    max(
                                        np.linalg.norm(
                                            hi
                                        ),
                                        np.linalg.norm(
                                            hj
                                        ),
                                    )
                                    +
                                    1e-8
                                )
                            ),
                    }
                )

    return pd.DataFrame(
        rows
    )


def make_rf():

    return RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def evaluate(
    X,
    y,
    groups,
):

    splitter = (
        StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42,
        )
    )

    prob = np.zeros(
        len(y),
        dtype=float,
    )

    for train_idx, test_idx in (
        splitter.split(
            X,
            y,
            groups,
        )
    ):

        model = make_rf()

        model.fit(
            X[train_idx],
            y[train_idx],
        )

        prob[test_idx] = (
            model.predict_proba(
                X[test_idx]
            )[:, 1]
        )

    return (
        roc_auc_score(
            y,
            prob,
        ),
        average_precision_score(
            y,
            prob,
        ),
        prob,
    )


def main():

    os.makedirs(
        OUT_DIR,
        exist_ok=True,
    )

    print("=" * 100)
    print(
        "COUNTGD++ PAIRWISE DUPLICATE RELATION AUDIT"
    )
    print("=" * 100)

    meta = pd.read_csv(
        base.META_PATH
    )

    graph = pd.read_csv(
        base.GRAPH_PATH
    )

    embeddings = np.load(
        base.EMB_PATH
    )

    mapped = (
        base.match_decoder_to_graph(
            meta,
            graph,
        )
    )

    pairs = build_pairs(
        mapped,
        embeddings,
    )

    print(
        "Candidate pairs:",
        len(pairs),
    )

    print(
        "Same-instance:",
        int(
            pairs[
                "same_instance"
            ].sum()
        ),
    )

    print(
        "Different-instance:",
        int(
            (
                pairs[
                    "same_instance"
                ]
                == 0
            ).sum()
        ),
    )

    print(
        "Images:",
        pairs[
            "file_name"
        ].nunique(),
    )

    geometry = [
        "iou",
        "center_dist_norm",
        "area_ratio",
        "width_ratio",
        "height_ratio",
        "score_diff",
        "score_min",
        "score_max",
    ]

    latent = [
        "hs_cosine",
        "hs_l2",
        "hs_absdiff_mean",
        "hs_absdiff_max",
        "hs_norm_ratio",
    ]

    feature_sets = {
        "GEOMETRY":
            geometry,

        "LATENT_RELATION":
            latent,

        "GEOMETRY+LATENT":
            geometry + latent,
    }

    y = (
        pairs[
            "same_instance"
        ]
        .to_numpy(int)
    )

    groups = (
        pairs[
            "file_name"
        ]
        .to_numpy()
    )

    results = []

    for name, cols in (
        feature_sets.items()
    ):

        X = (
            pairs[
                cols
            ]
            .replace(
                [np.inf, -np.inf],
                np.nan,
            )
            .fillna(0.0)
            .to_numpy(
                np.float32
            )
        )

        auc, ap, prob = evaluate(
            X,
            y,
            groups,
        )

        pairs[
            "prob_"
            +
            name.lower()
            .replace("+", "_")
        ] = prob

        results.append(
            {
                "features":
                    name,

                "ROC_AUC":
                    auc,

                "AP":
                    ap,
            }
        )

    results = (
        pd.DataFrame(
            results
        )
        .sort_values(
            "ROC_AUC",
            ascending=False,
        )
    )

    print()
    print("=" * 100)
    print("PAIRWISE SAME-INSTANCE RESULTS")
    print("=" * 100)

    print(
        results.to_string(
            index=False
        )
    )

    print()
    print("=" * 100)
    print("INDIVIDUAL LATENT FEATURES")
    print("=" * 100)

    for feat in latent:

        values = (
            pairs[feat]
            .to_numpy(float)
        )

        auc = roc_auc_score(
            y,
            values,
        )

        if auc < 0.5:
            auc = 1.0 - auc

        print(
            f"{feat:25s} "
            f"| directional AUC = "
            f"{auc:.6f}"
        )

    pairs.to_csv(
        os.path.join(
            OUT_DIR,
            "pairwise_duplicate_pairs.csv",
        ),
        index=False,
    )

    results.to_csv(
        os.path.join(
            OUT_DIR,
            "pairwise_feature_comparison.csv",
        ),
        index=False,
    )

    print()
    print("DONE")


if __name__ == "__main__":
    main()
