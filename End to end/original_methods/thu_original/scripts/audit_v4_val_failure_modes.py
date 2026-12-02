#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

SUP = (
    ROOT /
    "generated/fsc147_instance_set_supervision/val"
)

OUT = (
    ROOT /
    "outputs/v5_audit_v4_val"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


SEEDS = {
    42:
        ROOT /
        "outputs/instance_relation_encoder_v4/"
        "best_count_val_predictions.csv",

    13:
        ROOT /
        "outputs/instance_relation_encoder_v4_seed13/"
        "best_count_val_predictions.csv",

    101:
        ROOT /
        "outputs/instance_relation_encoder_v4_seed101/"
        "best_count_val_predictions.csv",

    202:
        ROOT /
        "outputs/instance_relation_encoder_v4_seed202/"
        "best_count_val_predictions.csv",
}


EDGE_NAMES = [
    "iou",
    "intersection_over_min",
    "center_distance_norm",
    "abs_log_area_ratio",
    "abs_log_w_ratio",
    "abs_log_h_ratio",
    "containment_count",
]


def require(cond, msg):
    if not cond:
        raise RuntimeError(msg)


def metric(gt, pred):

    gt = np.asarray(
        gt,
        dtype=np.float64,
    )

    pred = np.asarray(
        pred,
        dtype=np.float64,
    )

    err = pred - gt

    return {
        "mae":
            float(
                np.abs(err).mean()
            ),

        "rmse":
            float(
                np.sqrt(
                    np.mean(
                        err ** 2
                    )
                )
            ),

        "signed_error":
            float(
                err.mean()
            ),
    }


def error_mode(e):

    e = float(e)

    if abs(e) < 0.5:
        return "EXACT"

    if e >= 10:
        return "OVER_LARGE"

    if e >= 3:
        return "OVER_MED"

    if e >= 0.5:
        return "OVER_SMALL"

    if e <= -10:
        return "UNDER_LARGE"

    if e <= -3:
        return "UNDER_MED"

    return "UNDER_SMALL"


def gt_bucket(x):

    x = float(x)

    if x <= 10:
        return "LOW_0_10"

    if x <= 50:
        return "MID_11_50"

    if x <= 100:
        return "HIGH_51_100"

    return "EXTREME_GT100"


def under_failure_source(row):

    e = float(
        row["baseline_error"]
    )

    d = float(
        row["structural_delta_target"]
    )

    unreachable = int(
        row["unreachable_gt_count"]
    )

    if e >= -0.5:
        return "NOT_UNDERCOUNT"

    if d > 0.5 and unreachable > 0:
        return "MIXED_EXPAND_AND_UNREACHABLE"

    if d > 0.5:
        return "RECOVERABLE_EXPAND"

    if unreachable > 0:
        return "UNREACHABLE_PROPOSAL_RECALL"

    return "UNDERCOUNT_OTHER"


def aggregate_report(
    df,
    group_col,
):

    rows = []

    for key, g in (
        df.groupby(
            group_col,
            observed=False,
            sort=False,
        )
    ):

        gt = g[
            "gt_count"
        ].to_numpy(
            dtype=float
        )

        baseline = g[
            "baseline_count"
        ].to_numpy(
            dtype=float
        )

        v4 = g[
            "v4_mean"
        ].to_numpy(
            dtype=float
        )

        safe = g[
            "safe_structural_target"
        ].to_numpy(
            dtype=float
        )

        rows.append(
            {
                group_col:
                    str(key),

                "n":
                    int(len(g)),

                "baseline_mae":
                    metric(
                        gt,
                        baseline,
                    )["mae"],

                "v4_mae":
                    metric(
                        gt,
                        v4,
                    )["mae"],

                "safe_oracle_mae":
                    metric(
                        gt,
                        safe,
                    )["mae"],

                "mae_improvement":
                    float(
                        np.abs(
                            baseline - gt
                        ).mean()
                        -
                        np.abs(
                            v4 - gt
                        ).mean()
                    ),

                "mean_baseline_error":
                    float(
                        (
                            baseline
                            -
                            gt
                        ).mean()
                    ),

                "mean_v4_error":
                    float(
                        (
                            v4
                            -
                            gt
                        ).mean()
                    ),

                "mean_true_structural_delta":
                    float(
                        g[
                            "structural_delta_target"
                        ].mean()
                    ),

                "mean_predicted_delta":
                    float(
                        g[
                            "v4_predicted_delta"
                        ].mean()
                    ),

                "mean_unreachable_gt":
                    float(
                        g[
                            "unreachable_gt_count"
                        ].mean()
                    ),

                "help_rate":
                    float(
                        (
                            g[
                                "v4_improvement"
                            ]
                            >
                            0
                        ).mean()
                    ),

                "hurt_rate":
                    float(
                        (
                            g[
                                "v4_improvement"
                            ]
                            <
                            0
                        ).mean()
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def corr_table(
    df,
    features,
    target,
):

    rows = []

    y = pd.to_numeric(
        df[target],
        errors="coerce",
    )

    for c in features:

        if c not in df.columns:
            continue

        x = pd.to_numeric(
            df[c],
            errors="coerce",
        )

        valid = (
            x.notna()
            &
            y.notna()
            &
            np.isfinite(x)
            &
            np.isfinite(y)
        )

        if valid.sum() < 5:
            continue

        xv = x[valid]
        yv = y[valid]

        if (
            xv.nunique() < 2
            or
            yv.nunique() < 2
        ):
            continue

        pearson = float(
            np.corrcoef(
                xv,
                yv,
            )[0, 1]
        )

        xr = xv.rank(
            method="average"
        )

        yr = yv.rank(
            method="average"
        )

        spearman = float(
            np.corrcoef(
                xr,
                yr,
            )[0, 1]
        )

        rows.append(
            {
                "feature":
                    c,

                "n":
                    int(valid.sum()),

                "pearson":
                    pearson,

                "spearman":
                    spearman,

                "abs_spearman":
                    abs(spearman),
            }
        )

    return (
        pd.DataFrame(rows)
        .sort_values(
            "abs_spearman",
            ascending=False,
        )
        .reset_index(
            drop=True
        )
    )


# ============================================================
# 1. LOAD FOUR FROZEN V4 VAL PREDICTIONS
# ============================================================

print("=" * 120)
print("V4 VAL FAILURE-MODE AUDIT")
print("=" * 120)
print("VAL ONLY — OFFICIAL TEST IS NOT ACCESSED")

base = None

for seed, path in SEEDS.items():

    df = pd.read_csv(
        path
    )

    require(
        len(df) == 1286,
        f"Seed {seed}: expected 1286 rows"
    )

    require(
        df["file_name"].nunique()
        ==
        1286,
        f"Seed {seed}: duplicate file_name"
    )

    if base is None:

        base = (
            df[
                [
                    "file_name",
                    "gt_count",
                    "baseline_count",
                    "safe_structural_target",
                    "true_structural_delta",
                ]
            ]
            .copy()
        )

    else:

        chk = base.merge(
            df[
                [
                    "file_name",
                    "gt_count",
                    "baseline_count",
                ]
            ],

            on="file_name",

            suffixes=(
                "_ref",
                "_cur",
            ),

            validate="one_to_one",
        )

        require(
            np.allclose(
                chk[
                    "gt_count_ref"
                ],
                chk[
                    "gt_count_cur"
                ],
            ),
            f"Seed {seed}: GT mismatch"
        )

        require(
            np.allclose(
                chk[
                    "baseline_count_ref"
                ],
                chk[
                    "baseline_count_cur"
                ],
            ),
            f"Seed {seed}: baseline mismatch"
        )

    base = base.merge(
        df[
            [
                "file_name",
                "prediction",
                "predicted_delta",
            ]
        ].rename(
            columns={
                "prediction":
                    f"v4_seed{seed}",

                "predicted_delta":
                    f"delta_seed{seed}",
            }
        ),

        on="file_name",

        validate="one_to_one",
    )


seed_cols = [
    f"v4_seed{s}"
    for s in SEEDS
]

delta_cols = [
    f"delta_seed{s}"
    for s in SEEDS
]


base[
    "v4_mean"
] = (
    base[
        seed_cols
    ]
    .mean(
        axis=1
    )
)

base[
    "v4_median"
] = (
    base[
        seed_cols
    ]
    .median(
        axis=1
    )
)

base[
    "v4_seed_std"
] = (
    base[
        seed_cols
    ]
    .std(
        axis=1,
        ddof=1,
    )
)

base[
    "v4_predicted_delta"
] = (
    base[
        delta_cols
    ]
    .mean(
        axis=1
    )
)


# ============================================================
# 2. GRAPH / IMAGE METADATA
# ============================================================

graph = pd.read_csv(
    SUP /
    "relation_graph_images.csv"
)

images = pd.read_csv(
    SUP /
    "images.csv"
)

require(
    len(graph) == 1286,
    "Bad graph row count"
)

require(
    graph[
        "file_name"
    ].nunique()
    ==
    1286,
    "Graph file_name not unique"
)

require(
    images[
        "file_name"
    ].nunique()
    ==
    1286,
    "Images file_name not unique"
)

df = base.merge(
    graph[
        [
            "graph_id",
            "file_name",
            "query",
            "num_nodes",
            "covered_gt_count",
            "uncertain_nodes",
            "structural_target_keep_uncertain",
            "structural_delta_target",
            "unreachable_gt_count",
        ]
    ],

    on="file_name",

    suffixes=(
        "",
        "_graph",
    ),

    validate="one_to_one",
)

# graph value is authoritative.
df[
    "structural_delta_target"
] = (
    df[
        "structural_delta_target"
    ]
    .astype(float)
)

df = df.merge(
    images[
        [
            "file_name",
            "coverage_recall",
            "positive_shared_pairs",
            "possible_query_pairs",
            "mean_gt_query_multiplicity",
            "max_gt_query_multiplicity",
        ]
    ],

    on="file_name",

    validate="one_to_one",
)


# ============================================================
# 3. NODE-LEVEL INFERENCE FEATURES
# ============================================================

nodes = pd.read_csv(
    SUP /
    "nodes.csv"
)

require(
    len(nodes) == 84250,
    f"Expected 84250 nodes, got {len(nodes)}"
)

nodes = nodes.merge(
    graph[
        [
            "file_name",
            "graph_id",
        ]
    ],

    on="file_name",

    validate="many_to_one",
)

eps = 1e-8

nodes[
    "area_norm"
] = (
    nodes[
        "w_norm"
    ]
    *
    nodes[
        "h_norm"
    ]
)

nodes[
    "abs_log_aspect"
] = np.abs(
    np.log(
        (
            nodes[
                "w_norm"
            ]
            +
            eps
        )
        /
        (
            nodes[
                "h_norm"
            ]
            +
            eps
        )
    )
)

nodes[
    "is_card0"
] = (
    nodes[
        "point_cardinality"
    ]
    ==
    0
).astype(float)

nodes[
    "is_card1"
] = (
    nodes[
        "point_cardinality"
    ]
    ==
    1
).astype(float)

nodes[
    "is_card2plus"
] = (
    nodes[
        "point_cardinality"
    ]
    >=
    2
).astype(float)

node_agg = (
    nodes
    .groupby(
        "graph_id"
    )
    .agg(
        node_score_mean=
            ("score", "mean"),

        node_score_min=
            ("score", "min"),

        node_score_std=
            ("score", "std"),

        node_content_mean=
            ("content_score", "mean"),

        node_content_min=
            ("content_score", "min"),

        node_rest_mean=
            ("rest_score", "mean"),

        node_rest_max=
            ("rest_score", "max"),

        node_area_mean=
            ("area_norm", "mean"),

        node_area_median=
            ("area_norm", "median"),

        node_area_max=
            ("area_norm", "max"),

        node_aspect_mean=
            ("abs_log_aspect", "mean"),

        card0_frac=
            ("is_card0", "mean"),

        card1_frac=
            ("is_card1", "mean"),

        card2plus_frac=
            ("is_card2plus", "mean"),

        cardinality_supervised_frac=
            ("cardinality_supervised", "mean"),
    )
    .reset_index()
)

df = df.merge(
    node_agg,
    on="graph_id",
    validate="one_to_one",
)


# ============================================================
# 4. EDGE / DEGREE FEATURES
# ============================================================

z = np.load(
    SUP /
    "relation_graph_iou_gt0.npz"
)

required = {
    "edge_index",
    "edge_features",
    "edge_graph_id",
    "node_graph_id",
}

require(
    required.issubset(
        set(z.files)
    ),
    f"Graph NPZ missing keys: {z.files}"
)

edge_index = z[
    "edge_index"
].astype(
    np.int64
)

edge_features = z[
    "edge_features"
].astype(
    np.float64
)

edge_gid = z[
    "edge_graph_id"
].astype(
    np.int64
)

node_gid = z[
    "node_graph_id"
].astype(
    np.int64
)

require(
    edge_features.shape[1]
    ==
    7,
    "Expected 7 edge features"
)

require(
    len(node_gid)
    ==
    len(nodes),
    "node_graph_id length mismatch"
)

require(
    np.all(
        node_gid[
            edge_index[0]
        ]
        ==
        node_gid[
            edge_index[1]
        ]
    ),
    "Cross-graph edge found"
)

require(
    np.all(
        edge_gid
        ==
        node_gid[
            edge_index[0]
        ]
    ),
    "edge_graph_id mismatch"
)

n_graphs = 1286

edge_count = np.bincount(
    edge_gid,
    minlength=n_graphs,
).astype(
    np.int64
)

edge_table = pd.DataFrame(
    {
        "graph_id":
            np.arange(
                n_graphs
            ),

        "num_edges":
            edge_count,
    }
)

for j, name in enumerate(
    EDGE_NAMES
):

    vals = edge_features[
        :,
        j
    ]

    sums = np.bincount(
        edge_gid,
        weights=vals,
        minlength=n_graphs,
    )

    means = np.divide(
        sums,
        edge_count,
        out=np.full(
            n_graphs,
            np.nan,
            dtype=float,
        ),
        where=
            edge_count > 0,
    )

    maxima = np.full(
        n_graphs,
        -np.inf,
        dtype=float,
    )

    np.maximum.at(
        maxima,
        edge_gid,
        vals,
    )

    maxima[
        ~np.isfinite(
            maxima
        )
    ] = np.nan

    edge_table[
        f"edge_{name}_mean"
    ] = means

    edge_table[
        f"edge_{name}_max"
    ] = maxima


# degree
deg = np.bincount(
    edge_index.reshape(-1),
    minlength=len(node_gid),
)

degree_df = pd.DataFrame(
    {
        "graph_id":
            node_gid,

        "degree":
            deg,
    }
)

degree_agg = (
    degree_df
    .groupby(
        "graph_id"
    )
    .agg(
        degree_mean=
            ("degree", "mean"),

        degree_max=
            ("degree", "max"),

        degree_p95=(
            "degree",
            lambda x:
                float(
                    np.quantile(
                        x,
                        0.95,
                    )
                )
        ),
    )
    .reset_index()
)

edge_table = edge_table.merge(
    degree_agg,
    on="graph_id",
    how="left",
    validate="one_to_one",
)

df = df.merge(
    edge_table,
    on="graph_id",
    validate="one_to_one",
)

df[
    "edges_per_node"
] = np.divide(
    df[
        "num_edges"
    ],
    df[
        "num_nodes"
    ],
)

possible = (
    df[
        "num_nodes"
    ]
    *
    (
        df[
            "num_nodes"
        ]
        -
        1
    )
    /
    2.0
)

df[
    "graph_density"
] = np.divide(
    df[
        "num_edges"
    ],
    possible,
    out=np.zeros(
        len(df),
        dtype=float,
    ),
    where=
        possible > 0,
)


# ============================================================
# 5. ERROR DECOMPOSITION
# ============================================================

df[
    "baseline_error"
] = (
    df[
        "baseline_count"
    ]
    -
    df[
        "gt_count"
    ]
)

df[
    "v4_error"
] = (
    df[
        "v4_mean"
    ]
    -
    df[
        "gt_count"
    ]
)

df[
    "baseline_abs_error"
] = np.abs(
    df[
        "baseline_error"
    ]
)

df[
    "v4_abs_error"
] = np.abs(
    df[
        "v4_error"
    ]
)

df[
    "v4_improvement"
] = (
    df[
        "baseline_abs_error"
    ]
    -
    df[
        "v4_abs_error"
    ]
)

df[
    "safe_oracle_abs_error"
] = np.abs(
    df[
        "safe_structural_target"
    ]
    -
    df[
        "gt_count"
    ]
)

df[
    "structural_headroom"
] = (
    df[
        "baseline_abs_error"
    ]
    -
    df[
        "safe_oracle_abs_error"
    ]
)

df[
    "headroom_recovered"
] = np.where(
    df[
        "structural_headroom"
    ]
    >
    1e-8,

    df[
        "v4_improvement"
    ]
    /
    df[
        "structural_headroom"
    ],

    np.nan,
)

df[
    "baseline_mode"
] = (
    df[
        "baseline_error"
    ]
    .map(
        error_mode
    )
)

df[
    "v4_mode"
] = (
    df[
        "v4_error"
    ]
    .map(
        error_mode
    )
)

df[
    "gt_bucket"
] = (
    df[
        "gt_count"
    ]
    .map(
        gt_bucket
    )
)

df[
    "under_failure_source"
] = df.apply(
    under_failure_source,
    axis=1,
)

df[
    "true_delta_sign"
] = np.sign(
    df[
        "structural_delta_target"
    ]
)

df[
    "pred_delta_sign"
] = np.sign(
    df[
        "v4_predicted_delta"
    ]
)

nonzero_delta = (
    np.abs(
        df[
            "structural_delta_target"
        ]
    )
    >
    0.5
)

df[
    "delta_sign_correct"
] = np.where(
    nonzero_delta,

    (
        df[
            "true_delta_sign"
        ]
        ==
        df[
            "pred_delta_sign"
        ]
    ).astype(float),

    np.nan,
)


# ============================================================
# 6. OVERALL METRICS + ENSEMBLE CHECK
# ============================================================

gt = df[
    "gt_count"
].to_numpy(
    dtype=float
)

metric_rows = []

metric_rows.append(
    {
        "method":
            "CountGD++",

        **metric(
            gt,
            df[
                "baseline_count"
            ],
        ),
    }
)

metric_rows.append(
    {
        "method":
            "Safe structural oracle",

        **metric(
            gt,
            df[
                "safe_structural_target"
            ],
        ),
    }
)

for seed in SEEDS:

    metric_rows.append(
        {
            "method":
                f"V4 seed {seed}",

            **metric(
                gt,
                df[
                    f"v4_seed{seed}"
                ],
            ),
        }
    )

metric_rows.append(
    {
        "method":
            "V4 4-seed MEAN ensemble",

        **metric(
            gt,
            df[
                "v4_mean"
            ],
        ),
    }
)

metric_rows.append(
    {
        "method":
            "V4 4-seed MEDIAN ensemble",

        **metric(
            gt,
            df[
                "v4_median"
            ],
        ),
    }
)

overall = pd.DataFrame(
    metric_rows
)


# ============================================================
# 7. GROUP REPORTS
# ============================================================

by_gt = aggregate_report(
    df,
    "gt_bucket",
)

by_baseline_mode = aggregate_report(
    df,
    "baseline_mode",
)

by_under_source = aggregate_report(
    df,
    "under_failure_source",
)


# structural target sign
df[
    "structural_case"
] = np.select(
    [
        df[
            "structural_delta_target"
        ]
        <
        -0.5,

        df[
            "structural_delta_target"
        ]
        >
        0.5,
    ],
    [
        "REDUCE_TARGET",
        "EXPAND_TARGET",
    ],
    default=
        "KEEP_TARGET",
)

by_structural_case = (
    aggregate_report(
        df,
        "structural_case",
    )
)


# ============================================================
# 8. FEATURE CORRELATION WITH V4 SUCCESS / FAILURE
# ============================================================

inference_features = [
    "num_nodes",
    "num_edges",
    "edges_per_node",
    "graph_density",
    "degree_mean",
    "degree_max",
    "degree_p95",
    "node_score_mean",
    "node_score_min",
    "node_score_std",
    "node_content_mean",
    "node_content_min",
    "node_rest_mean",
    "node_rest_max",
    "node_area_mean",
    "node_area_median",
    "node_area_max",
    "node_aspect_mean",
]

inference_features += [
    f"edge_{n}_{agg}"
    for n in EDGE_NAMES
    for agg in [
        "mean",
        "max",
    ]
]

oracle_features = [
    "gt_count",
    "covered_gt_count",
    "unreachable_gt_count",
    "coverage_recall",
    "uncertain_nodes",
    "structural_delta_target",
    "positive_shared_pairs",
    "possible_query_pairs",
    "mean_gt_query_multiplicity",
    "max_gt_query_multiplicity",
    "structural_headroom",
]

corr_inference = corr_table(
    df,
    inference_features,
    "v4_improvement",
)

corr_oracle = corr_table(
    df,
    oracle_features,
    "v4_improvement",
)


# ============================================================
# 9. TOP HELP / HURT CASES
# ============================================================

case_cols = [
    "file_name",
    "query",
    "gt_count",
    "baseline_count",
    "v4_mean",
    "baseline_error",
    "v4_error",
    "v4_improvement",
    "safe_structural_target",
    "structural_delta_target",
    "v4_predicted_delta",
    "unreachable_gt_count",
    "coverage_recall",
    "num_nodes",
    "num_edges",
    "edges_per_node",
    "graph_density",
    "node_score_mean",
    "card0_frac",
    "card1_frac",
    "card2plus_frac",
    "degree_mean",
    "degree_max",
]

top_help = (
    df
    .sort_values(
        "v4_improvement",
        ascending=False,
    )
    [case_cols]
    .head(30)
)

top_hurt = (
    df
    .sort_values(
        "v4_improvement",
        ascending=True,
    )
    [case_cols]
    .head(30)
)


# ============================================================
# 10. SAVE
# ============================================================

df.to_csv(
    OUT /
    "v4_val_per_image_audit.csv",
    index=False,
)

overall.to_csv(
    OUT /
    "overall_metrics.csv",
    index=False,
)

by_gt.to_csv(
    OUT /
    "by_gt_bucket.csv",
    index=False,
)

by_baseline_mode.to_csv(
    OUT /
    "by_baseline_error_mode.csv",
    index=False,
)

by_under_source.to_csv(
    OUT /
    "by_under_failure_source.csv",
    index=False,
)

by_structural_case.to_csv(
    OUT /
    "by_structural_case.csv",
    index=False,
)

corr_inference.to_csv(
    OUT /
    "inference_feature_correlations.csv",
    index=False,
)

corr_oracle.to_csv(
    OUT /
    "oracle_diagnostic_correlations.csv",
    index=False,
)

top_help.to_csv(
    OUT /
    "top30_v4_help.csv",
    index=False,
)

top_hurt.to_csv(
    OUT /
    "top30_v4_hurt.csv",
    index=False,
)


# ============================================================
# PRINT KEY RESULTS
# ============================================================

baseline_mae = float(
    overall.loc[
        overall["method"]
        ==
        "CountGD++",
        "mae",
    ].iloc[0]
)

safe_mae = float(
    overall.loc[
        overall["method"]
        ==
        "Safe structural oracle",
        "mae",
    ].iloc[0]
)

ensemble_mae = float(
    overall.loc[
        overall["method"]
        ==
        "V4 4-seed MEAN ensemble",
        "mae",
    ].iloc[0]
)

available_headroom = (
    baseline_mae
    -
    safe_mae
)

recovered = (
    baseline_mae
    -
    ensemble_mae
)

recovery_pct = (
    100.0
    *
    recovered
    /
    available_headroom
    if
    available_headroom > 0
    else
    float("nan")
)


print()
print("=" * 120)
print("OVERALL")
print("=" * 120)

print(
    overall.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)

print()
print(
    "Available structural MAE headroom :",
    f"{available_headroom:.6f}",
)

print(
    "4-seed ensemble recovered         :",
    f"{recovered:.6f}",
)

print(
    "Structural headroom recovered     :",
    f"{recovery_pct:.3f}%",
)


print()
print("=" * 120)
print("BY STRUCTURAL CASE")
print("=" * 120)

print(
    by_structural_case.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


print()
print("=" * 120)
print("UNDERCOUNT FAILURE SOURCE")
print("=" * 120)

print(
    by_under_source.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


print()
print("=" * 120)
print("BY GT COUNT BUCKET")
print("=" * 120)

print(
    by_gt.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


print()
print("=" * 120)
print("TOP INFERENCE-TIME CORRELATES OF V4 IMPROVEMENT")
print("=" * 120)

print(
    corr_inference
    .head(15)
    .to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


print()
print("=" * 120)
print("TOP 10 V4 HURT CASES")
print("=" * 120)

print(
    top_hurt
    .head(10)
    .to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.4f}",
    )
)


print()
print("=" * 120)
print("TOP 10 V4 HELP CASES")
print("=" * 120)

print(
    top_help
    .head(10)
    .to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.4f}",
    )
)


summary = {
    "split":
        "FSC147 VAL only",

    "official_test_accessed":
        False,

    "num_graphs":
        int(len(df)),

    "num_nodes":
        int(len(nodes)),

    "baseline_mae":
        baseline_mae,

    "safe_structural_oracle_mae":
        safe_mae,

    "four_seed_mean_ensemble_mae":
        ensemble_mae,

    "available_structural_headroom":
        available_headroom,

    "ensemble_recovered_mae":
        recovered,

    "structural_headroom_recovered_percent":
        recovery_pct,

    "meaning":
        (
            "Diagnostic only. Used to identify V5 "
            "failure modes. No official TEST data "
            "is accessed."
        ),
}

(
    OUT /
    "summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
    )
)

print()
print("=" * 120)
print("SAVED")
print("=" * 120)

for p in sorted(
    OUT.glob("*")
):
    print(p)

print()
print(
    "V4 VAL FAILURE-MODE AUDIT: COMPLETE"
)

