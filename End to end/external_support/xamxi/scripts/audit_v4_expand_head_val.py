#!/usr/bin/env python3

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader


ROOT = Path(".").resolve()
SCRIPTS = ROOT / "scripts"

sys.path.insert(
    0,
    str(SCRIPTS),
)


from train_instance_relation_encoder_v3 import (
    GraphBundle,
    attach_targets,
    GraphDatasetV3,
    collate_v3,
    move_batch,
    graph_sum,
)

from train_instance_relation_encoder_v4 import (
    InstanceRelationEncoderV4,
)

from evaluate_frozen_v4_official_test import (
    CHECKPOINTS,
    MANIFEST,
    EXPECTED_MANIFEST_SHA,
    sha256,
)


OUT = (
    ROOT /
    "outputs/v5_expand_head_audit"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LABEL DISTRIBUTION
# ============================================================

def audit_label_distribution(split):

    p = (
        ROOT /
        "generated/fsc147_instance_set_supervision" /
        split /
        "node_instance_contribution_targets.csv"
    )

    df = pd.read_csv(p)

    supervised = df[
        df[
            "contribution_supervised"
        ]
        ==
        1
    ].copy()

    print()
    print("=" * 120)
    print(
        f"{split.upper()} CONTRIBUTION LABELS"
    )
    print("=" * 120)

    print(
        "Total nodes     :",
        len(df)
    )

    print(
        "Supervised nodes:",
        len(supervised)
    )

    print()

    print(
        supervised[
            "contribution_action"
        ]
        .value_counts(
            dropna=False
        )
        .to_string()
    )

    print()

    print("Percent:")

    print(
        (
            100.0
            *
            supervised[
                "contribution_action"
            ]
            .value_counts(
                normalize=True,
                dropna=False,
            )
        )
        .to_string()
    )

    # action × cardinality
    ct = pd.crosstab(
        supervised[
            "contribution_action"
        ],
        supervised[
            "cardinality_bucket"
        ],
        margins=True,
    )

    print()
    print(
        "ACTION x CARDINALITY"
    )

    print(
        ct.to_string()
    )

    # contribution targets
    stats = (
        supervised
        .groupby(
            "contribution_action"
        )[
            "instance_contribution_target"
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "std",
                "min",
                "max",
            ]
        )
    )

    print()
    print(
        "CONTRIBUTION TARGET STATS"
    )

    print(
        stats.to_string()
    )

    return {
        "all":
            df,

        "supervised":
            supervised,
    }


# ============================================================
# FROZEN V4 NODE-HEAD AUDIT
# ============================================================

@torch.no_grad()
def run_seed(
    model,
    loader,
    device,
    seed,
):

    model.eval()

    node_rows = []
    graph_rows = []

    node_offset = 0

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        output = model(
            batch["hs"],
            batch["edge_features"],
            batch["edge_index"],
        )

        n_graphs = (
            batch[
                "safe_target"
            ].shape[0]
        )

        contribution = (
            output[
                "contribution"
            ]
        )

        pred_count = graph_sum(
            contribution,
            batch[
                "batch_index"
            ],
            n_graphs,
        )

        baseline = (
            batch[
                "baseline_count"
            ]
        )

        pred_delta = (
            pred_count
            -
            baseline
        )

        safe = (
            batch[
                "safe_target"
            ]
        )

        true_delta = (
            safe
            -
            baseline
        )

        # --------------------------------------------
        # Graph level
        # --------------------------------------------

        for j in range(
            n_graphs
        ):

            graph_rows.append(
                {
                    "seed":
                        seed,

                    "file_name":
                        batch[
                            "file_names"
                        ][j],

                    "baseline_count":
                        float(
                            baseline[j]
                            .cpu()
                        ),

                    "gt_count":
                        float(
                            batch[
                                "gt_count"
                            ][j]
                            .cpu()
                        ),

                    "safe_target":
                        float(
                            safe[j]
                            .cpu()
                        ),

                    "true_delta":
                        float(
                            true_delta[j]
                            .cpu()
                        ),

                    "pred_delta":
                        float(
                            pred_delta[j]
                            .cpu()
                        ),

                    "prediction":
                        float(
                            pred_count[j]
                            .cpu()
                        ),
                }
            )

        # --------------------------------------------
        # Node level
        # --------------------------------------------

        supervised = (
            batch[
                "contrib_supervised"
            ]
            .detach()
            .cpu()
            .numpy()
            .astype(bool)
        )

        action = (
            batch[
                "action_target"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        target = (
            batch[
                "contrib_target"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        graph_index = (
            batch[
                "batch_index"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        p_reduce = (
            output[
                "p_reduce"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        p_expand = (
            output[
                "p_expand"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        reduce_mag = (
            output[
                "reduce_mag"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        expand_mag = (
            output[
                "expand_mag"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        contrib = (
            contribution
            .detach()
            .cpu()
            .numpy()
        )

        reduce_effect = (
            p_reduce
            *
            reduce_mag
        )

        expand_effect = (
            p_expand
            *
            expand_mag
        )

        net_effect = (
            expand_effect
            -
            reduce_effect
        )

        for i in np.flatnonzero(
            supervised
        ):

            a = int(
                action[i]
            )

            if a == 0:
                action_name = "REDUCE"

            elif a == 1:
                action_name = "KEEP"

            elif a == 2:
                action_name = "EXPAND"

            else:
                action_name = (
                    f"UNKNOWN_{a}"
                )

            gi = int(
                graph_index[i]
            )

            node_rows.append(
                {
                    "seed":
                        seed,

                    "batch_node_id":
                        node_offset + int(i),

                    "file_name":
                        batch[
                            "file_names"
                        ][gi],

                    "action":
                        action_name,

                    "action_id":
                        a,

                    "target_contribution":
                        float(
                            target[i]
                        ),

                    "p_reduce":
                        float(
                            p_reduce[i]
                        ),

                    "p_expand":
                        float(
                            p_expand[i]
                        ),

                    "reduce_mag":
                        float(
                            reduce_mag[i]
                        ),

                    "expand_mag":
                        float(
                            expand_mag[i]
                        ),

                    "reduce_effect":
                        float(
                            reduce_effect[i]
                        ),

                    "expand_effect":
                        float(
                            expand_effect[i]
                        ),

                    "net_effect":
                        float(
                            net_effect[i]
                        ),

                    "pred_contribution":
                        float(
                            contrib[i]
                        ),

                    "pred_direction":
                        (
                            "EXPAND"
                            if
                            contrib[i] > 1.001
                            else
                            (
                                "REDUCE"
                                if
                                contrib[i] < 0.999
                                else
                                "KEEP"
                            )
                        ),

                    "gate_reduce_on":
                        int(
                            p_reduce[i]
                            >
                            0.5
                        ),

                    "gate_expand_on":
                        int(
                            p_expand[i]
                            >
                            0.5
                        ),
                }
            )

        node_offset += len(
            supervised
        )

    return (
        pd.DataFrame(
            node_rows
        ),
        pd.DataFrame(
            graph_rows
        ),
    )


def head_summary(
    df,
):

    rows = []

    for action, g in (
        df.groupby(
            "action",
            sort=False,
        )
    ):

        rows.append(
            {
                "action":
                    action,

                "n":
                    len(g),

                "target_mean":
                    g[
                        "target_contribution"
                    ].mean(),

                "pred_mean":
                    g[
                        "pred_contribution"
                    ].mean(),

                "p_reduce_mean":
                    g[
                        "p_reduce"
                    ].mean(),

                "p_expand_mean":
                    g[
                        "p_expand"
                    ].mean(),

                "reduce_effect_mean":
                    g[
                        "reduce_effect"
                    ].mean(),

                "expand_effect_mean":
                    g[
                        "expand_effect"
                    ].mean(),

                "net_effect_mean":
                    g[
                        "net_effect"
                    ].mean(),

                "reduce_gate_rate":
                    g[
                        "gate_reduce_on"
                    ].mean(),

                "expand_gate_rate":
                    g[
                        "gate_expand_on"
                    ].mean(),

                "both_gate_rate":
                    (
                        (
                            g[
                                "gate_reduce_on"
                            ]
                            ==
                            1
                        )
                        &
                        (
                            g[
                                "gate_expand_on"
                            ]
                            ==
                            1
                        )
                    ).mean(),

                "pred_reduce_rate":
                    (
                        g[
                            "pred_direction"
                        ]
                        ==
                        "REDUCE"
                    ).mean(),

                "pred_keep_rate":
                    (
                        g[
                            "pred_direction"
                        ]
                        ==
                        "KEEP"
                    ).mean(),

                "pred_expand_rate":
                    (
                        g[
                            "pred_direction"
                        ]
                        ==
                        "EXPAND"
                    ).mean(),

                "contribution_mae":
                    np.abs(
                        g[
                            "pred_contribution"
                        ]
                        -
                        g[
                            "target_contribution"
                        ]
                    ).mean(),
            }
        )

    return pd.DataFrame(
        rows
    )


def graph_summary(
    df,
):

    g = (
        df
        .groupby(
            "file_name"
        )
        .agg(
            true_delta=
                ("true_delta", "first"),

            pred_delta_mean=
                ("pred_delta", "mean"),

            pred_delta_std=
                ("pred_delta", "std"),

            baseline_count=
                ("baseline_count", "first"),

            gt_count=
                ("gt_count", "first"),
        )
        .reset_index()
    )

    g[
        "case"
    ] = np.where(
        g[
            "true_delta"
        ]
        >
        0.5,
        "EXPAND_TARGET",
        np.where(
            g[
                "true_delta"
            ]
            <
            -0.5,
            "REDUCE_TARGET",
            "KEEP_TARGET",
        )
    )

    g[
        "sign_correct"
    ] = np.where(
        np.abs(
            g[
                "true_delta"
            ]
        )
        >
        0.5,

        np.sign(
            g[
                "true_delta"
            ]
        )
        ==
        np.sign(
            g[
                "pred_delta_mean"
            ]
        ),

        np.nan,
    )

    return g


# ============================================================
# MAIN
# ============================================================

print("=" * 120)
print("V4 EXPAND-HEAD DIAGNOSTIC — FSC147 VAL ONLY")
print("=" * 120)
print("OFFICIAL TEST IS NOT ACCESSED")

# Labels.
train_labels = (
    audit_label_distribution(
        "train"
    )
)

val_labels = (
    audit_label_distribution(
        "val"
    )
)

# Frozen provenance.
if (
    sha256(
        MANIFEST
    )
    !=
    EXPECTED_MANIFEST_SHA
):
    raise RuntimeError(
        "Frozen manifest SHA mismatch"
    )

# Exact V4 edge normalization.
train = GraphBundle(
    "train"
)

val = GraphBundle(
    "val",

    edge_mean=
        train.edge_mean,

    edge_std=
        train.edge_std,
)

attach_targets(
    val
)

ids = np.arange(
    val.num_graphs,
    dtype=np.int64,
)

loader = DataLoader(
    GraphDatasetV3(
        val,
        ids,
    ),

    batch_size=8,

    shuffle=False,

    num_workers=0,

    collate_fn=
        collate_v3,
)

device = torch.device(
    "cuda"
    if
    torch.cuda.is_available()
    else
    "cpu"
)

print()
print(
    "Device:",
    device
)

all_nodes = []
all_graphs = []


for seed, info in (
    CHECKPOINTS.items()
):

    print()
    print("=" * 120)
    print(
        f"SEED {seed}"
    )
    print("=" * 120)

    if (
        sha256(
            info[
                "path"
            ]
        )
        !=
        info[
            "sha"
        ]
    ):
        raise RuntimeError(
            f"Seed {seed}: checkpoint SHA mismatch"
        )

    ckpt = torch.load(
        info[
            "path"
        ],
        map_location="cpu",
        weights_only=False,
    )

    args = ckpt.get(
        "args",
        {},
    )

    model = (
        InstanceRelationEncoderV4(
            hidden_dim=
                int(
                    args.get(
                        "hidden_dim",
                        128,
                    )
                ),

            num_layers=
                int(
                    args.get(
                        "num_layers",
                        2,
                    )
                ),

            edge_input_dim=
                val
                .edge_features
                .shape[1],
        )
        .to(
            device
        )
    )

    model.load_state_dict(
        ckpt[
            "model_state_dict"
        ],
        strict=True,
    )

    nodes_df, graphs_df = (
        run_seed(
            model,
            loader,
            device,
            seed,
        )
    )

    hs = head_summary(
        nodes_df
    )

    print(
        hs.to_string(
            index=False,
            float_format=
                lambda x:
                    f"{x:.6f}",
        )
    )

    all_nodes.append(
        nodes_df
    )

    all_graphs.append(
        graphs_df
    )


node_df = pd.concat(
    all_nodes,
    ignore_index=True,
)

graph_df = pd.concat(
    all_graphs,
    ignore_index=True,
)


# ============================================================
# AGGREGATED HEAD SUMMARY
# ============================================================

summary = head_summary(
    node_df
)

print()
print("=" * 120)
print("FOUR-SEED NODE-HEAD SUMMARY")
print("=" * 120)

print(
    summary.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


# ============================================================
# GRAPH SIGN SUMMARY
# ============================================================

g = graph_summary(
    graph_df
)

graph_case = (
    g
    .groupby(
        "case"
    )
    .agg(
        n=
            ("file_name", "count"),

        true_delta_mean=
            ("true_delta", "mean"),

        pred_delta_mean=
            ("pred_delta_mean", "mean"),

        pred_delta_median=
            ("pred_delta_mean", "median"),

        sign_accuracy=
            ("sign_correct", "mean"),
    )
    .reset_index()
)

print()
print("=" * 120)
print("GRAPH-LEVEL DELTA DIRECTION")
print("=" * 120)

print(
    graph_case.to_string(
        index=False,
        float_format=
            lambda x:
                f"{x:.6f}",
    )
)


# ============================================================
# SPECIFIC EXPAND FAILURE
# ============================================================

exp = node_df[
    node_df[
        "action"
    ]
    ==
    "EXPAND"
].copy()

print()
print("=" * 120)
print("EXPAND NODE FAILURE")
print("=" * 120)

print(
    "Expand supervised node predictions:",
    len(exp),
)

print(
    "Pred contribution < 1:",
    f"{100.0 * (exp['pred_contribution'] < 1.0).mean():.3f}%"
)

print(
    "Pred contribution > 1:",
    f"{100.0 * (exp['pred_contribution'] > 1.0).mean():.3f}%"
)

print(
    "p_reduce > p_expand:",
    f"{100.0 * (exp['p_reduce'] > exp['p_expand']).mean():.3f}%"
)

print(
    "reduce_effect > expand_effect:",
    f"{100.0 * (exp['reduce_effect'] > exp['expand_effect']).mean():.3f}%"
)

print(
    "Mean target contribution:",
    f"{exp['target_contribution'].mean():.6f}"
)

print(
    "Mean predicted contribution:",
    f"{exp['pred_contribution'].mean():.6f}"
)

print(
    "Mean reduce effect:",
    f"{exp['reduce_effect'].mean():.6f}"
)

print(
    "Mean expand effect:",
    f"{exp['expand_effect'].mean():.6f}"
)


# ============================================================
# SAVE
# ============================================================

node_df.to_csv(
    OUT /
    "v4_val_node_head_predictions_all_seeds.csv",
    index=False,
)

graph_df.to_csv(
    OUT /
    "v4_val_graph_predictions_all_seeds.csv",
    index=False,
)

summary.to_csv(
    OUT /
    "four_seed_node_head_summary.csv",
    index=False,
)

g.to_csv(
    OUT /
    "four_seed_graph_delta_summary.csv",
    index=False,
)

graph_case.to_csv(
    OUT /
    "graph_case_summary.csv",
    index=False,
)

exp.to_csv(
    OUT /
    "expand_node_predictions.csv",
    index=False,
)


result = {
    "split":
        "FSC147 VAL only",

    "official_test_accessed":
        False,

    "seeds":
        list(
            CHECKPOINTS.keys()
        ),

    "expand_node_count_across_seeds":
        int(
            len(exp)
        ),

    "expand_pred_contribution_below_one_rate":
        float(
            (
                exp[
                    "pred_contribution"
                ]
                <
                1.0
            ).mean()
        ),

    "expand_reduce_effect_dominance_rate":
        float(
            (
                exp[
                    "reduce_effect"
                ]
                >
                exp[
                    "expand_effect"
                ]
            ).mean()
        ),

    "expand_target_contribution_mean":
        float(
            exp[
                "target_contribution"
            ].mean()
        ),

    "expand_pred_contribution_mean":
        float(
            exp[
                "pred_contribution"
            ].mean()
        ),
}

(
    OUT /
    "summary.json"
).write_text(
    json.dumps(
        result,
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
    "V4 EXPAND-HEAD AUDIT: COMPLETE"
)
