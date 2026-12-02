#!/usr/bin/env python3

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

ROOT = Path(".").resolve()
sys.path.insert(0, str(ROOT / "scripts"))

from train_instance_relation_encoder_v3 import (
    GraphBundle,
    attach_targets,
    GraphDatasetV3,
    collate_v3,
    move_batch,
    graph_sum,
)

from train_instance_relation_encoder_v5a2 import (
    InstanceRelationEncoderV5A2,
)


CKPT = ROOT / \
    "outputs/instance_relation_encoder_v5a2/best_count.pt"

OUT = ROOT / \
    "outputs/v5a2_failure_decomposition"

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# DATA
# ============================================================

train = GraphBundle(
    "train"
)

val = GraphBundle(
    "val",
    edge_mean=train.edge_mean,
    edge_std=train.edge_std,
)

attach_targets(
    val
)

loader = DataLoader(
    GraphDatasetV3(
        val,
        np.arange(
            val.num_graphs,
            dtype=np.int64,
        ),
    ),
    batch_size=8,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_v3,
)


# ============================================================
# MODEL
# ============================================================

ckpt = torch.load(
    CKPT,
    map_location="cpu",
    weights_only=False,
)

args = ckpt.get(
    "args",
    {},
)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

model = InstanceRelationEncoderV5A2(
    hidden_dim=int(
        args.get(
            "hidden_dim",
            128,
        )
    ),
    num_layers=int(
        args.get(
            "num_layers",
            2,
        )
    ),
    edge_input_dim=
        val.edge_features.shape[1],
).to(
    device
)

model.load_state_dict(
    ckpt[
        "model_state_dict"
    ],
    strict=True,
)

model.eval()


print("=" * 110)
print("V5-A2 ORACLE-ACTION DECOMPOSITION — VAL ONLY")
print("=" * 110)
print("Checkpoint epoch:", ckpt["epoch"])
print("Device:", device)
print("TEST split is NOT accessed.")


graph_rows = []
node_rows = []


@torch.no_grad()
def main():

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        out = model(
            batch["hs"],
            batch["edge_features"],
            batch["edge_index"],
        )

        n_graphs = len(
            batch[
                "file_names"
            ]
        )

        baseline = batch[
            "baseline_count"
        ]

        gt = batch[
            "gt_count"
        ]

        safe = batch[
            "safe_target"
        ]

        supervised = batch[
            "contrib_supervised"
        ].bool()

        action = batch[
            "action_target"
        ].long()

        # ----------------------------------------------------
        # NORMAL V5-A
        # ----------------------------------------------------

        normal_count = graph_sum(
            out[
                "contribution"
            ],
            batch[
                "batch_index"
            ],
            n_graphs,
        )

        # ----------------------------------------------------
        # ORACLE ACTION + PREDICTED MAGNITUDE
        #
        # Correct REDUCE/KEEP/EXPAND action is supplied.
        # Magnitude still comes from V5-A.
        # ----------------------------------------------------

        cf = torch.ones_like(
            out[
                "contribution"
            ]
        )

        rm = (
            supervised
            &
            (
                action == 0
            )
        )

        em = (
            supervised
            &
            (
                action == 2
            )
        )

        cf[
            rm
        ] = (
            1.0
            -
            out[
                "reduce_mag"
            ][rm]
        )

        cf[
            em
        ] = (
            1.0
            +
            out[
                "expand_mag"
            ][em]
        )

        oracle_action_count = graph_sum(
            cf,
            batch[
                "batch_index"
            ],
            n_graphs,
        )

        # ----------------------------------------------------
        # FULL STRUCTURAL ORACLE
        # sanity check only.
        # ----------------------------------------------------

        full_oracle = torch.ones_like(
            out[
                "contribution"
            ]
        )

        full_oracle[
            supervised
        ] = batch[
            "contrib_target"
        ][
            supervised
        ]

        full_oracle_count = graph_sum(
            full_oracle,
            batch[
                "batch_index"
            ],
            n_graphs,
        )

        if not torch.allclose(
            full_oracle_count,
            safe,
            atol=1e-4,
            rtol=1e-4,
        ):

            raise RuntimeError(
                "Structural oracle mismatch."
            )

        true_delta = (
            safe
            -
            baseline
        )

        normal_delta = (
            normal_count
            -
            baseline
        )

        oracle_action_delta = (
            oracle_action_count
            -
            baseline
        )

        for j in range(
            n_graphs
        ):

            td = float(
                true_delta[j]
                .cpu()
            )

            if td > 0.5:
                case = "EXPAND_TARGET"

            elif td < -0.5:
                case = "REDUCE_TARGET"

            else:
                case = "KEEP_TARGET"

            graph_rows.append(
                {
                    "file_name":
                        batch[
                            "file_names"
                        ][j],

                    "case":
                        case,

                    "gt":
                        float(
                            gt[j].cpu()
                        ),

                    "baseline":
                        float(
                            baseline[j].cpu()
                        ),

                    "safe":
                        float(
                            safe[j].cpu()
                        ),

                    "true_delta":
                        td,

                    "normal_pred":
                        float(
                            normal_count[j].cpu()
                        ),

                    "normal_delta":
                        float(
                            normal_delta[j].cpu()
                        ),

                    "oracle_action_pred":
                        float(
                            oracle_action_count[j].cpu()
                        ),

                    "oracle_action_delta":
                        float(
                            oracle_action_delta[j].cpu()
                        ),
                }
            )

        # ----------------------------------------------------
        # TRUE EXPAND NODE DIAGNOSTIC
        # ----------------------------------------------------

        p = out[
            "action_prob"
        ]

        pred_action = p.argmax(
            dim=1
        )

        true_expand = (
            supervised
            &
            (
                action == 2
            )
        )

        idx = torch.where(
            true_expand
        )[0]

        for i in idx.tolist():

            gi = int(
                batch[
                    "batch_index"
                ][i]
                .cpu()
            )

            td = float(
                true_delta[gi]
                .cpu()
            )

            if td > 0.5:
                graph_case = "EXPAND_TARGET"

            elif td < -0.5:
                graph_case = "REDUCE_TARGET"

            else:
                graph_case = "KEEP_TARGET"

            node_rows.append(
                {
                    "file_name":
                        batch[
                            "file_names"
                        ][gi],

                    "graph_case":
                        graph_case,

                    "pred_action":
                        int(
                            pred_action[i]
                            .cpu()
                        ),

                    "p_reduce":
                        float(
                            p[i, 0]
                            .cpu()
                        ),

                    "p_keep":
                        float(
                            p[i, 1]
                            .cpu()
                        ),

                    "p_expand":
                        float(
                            p[i, 2]
                            .cpu()
                        ),

                    "target_expand_mag":
                        float(
                            batch[
                                "expand_target"
                            ][i]
                            .cpu()
                        ),

                    "pred_expand_mag":
                        float(
                            out[
                                "expand_mag"
                            ][i]
                            .cpu()
                        ),

                    "target_contribution":
                        float(
                            batch[
                                "contrib_target"
                            ][i]
                            .cpu()
                        ),

                    "pred_contribution":
                        float(
                            out[
                                "contribution"
                            ][i]
                            .cpu()
                        ),
                }
            )


main()

graphs = pd.DataFrame(
    graph_rows
)

nodes = pd.DataFrame(
    node_rows
)

graphs.to_csv(
    OUT /
    "oracle_action_graphs.csv",
    index=False,
)

nodes.to_csv(
    OUT /
    "oracle_action_expand_nodes.csv",
    index=False,
)


# ============================================================
# GRAPH RESULTS
# ============================================================

print()
print("=" * 110)
print("GRAPH-LEVEL ORACLE-ACTION DECOMPOSITION")
print("=" * 110)

for case, g in graphs.groupby(
    "case",
    sort=False,
):

    gt = g[
        "gt"
    ].to_numpy(float)

    safe = g[
        "safe"
    ].to_numpy(float)

    normal = g[
        "normal_pred"
    ].to_numpy(float)

    oracle = g[
        "oracle_action_pred"
    ].to_numpy(float)

    td = g[
        "true_delta"
    ].to_numpy(float)

    nd = g[
        "normal_delta"
    ].to_numpy(float)

    od = g[
        "oracle_action_delta"
    ].to_numpy(float)

    nz = np.abs(
        td
    ) > 0.5

    def sign_acc(x):

        if not nz.any():
            return float("nan")

        return float(
            (
                np.sign(
                    x[nz]
                )
                ==
                np.sign(
                    td[nz]
                )
            ).mean()
        )

    print()
    print(
        case,
        "N=",
        len(g),
    )

    print(
        f"True delta mean          : {td.mean():+.6f}"
    )

    print(
        f"Normal delta mean        : {nd.mean():+.6f}"
    )

    print(
        f"Oracle-action delta mean : {od.mean():+.6f}"
    )

    print(
        f"Normal sign acc          : {100*sign_acc(nd):.3f}%"
    )

    print(
        f"Oracle-action sign acc   : {100*sign_acc(od):.3f}%"
    )

    print(
        f"Normal safe MAE          : {np.abs(normal-safe).mean():.6f}"
    )

    print(
        f"Oracle-action safe MAE   : {np.abs(oracle-safe).mean():.6f}"
    )

    print(
        f"Normal GT MAE            : {np.abs(normal-gt).mean():.6f}"
    )

    print(
        f"Oracle-action GT MAE     : {np.abs(oracle-gt).mean():.6f}"
    )


# ============================================================
# EXPAND NODE RESULTS
# ============================================================

print()
print("=" * 110)
print("TRUE EXPAND NODE DECOMPOSITION")
print("=" * 110)

for case, g in nodes.groupby(
    "graph_case",
    sort=False,
):

    print()
    print(
        case,
        "N=",
        len(g),
    )

    print(
        "Pred EXPAND rate:",
        f"{100*(g['pred_action']==2).mean():.3f}%"
    )

    print(
        "Pred KEEP rate  :",
        f"{100*(g['pred_action']==1).mean():.3f}%"
    )

    print(
        "Pred REDUCE rate:",
        f"{100*(g['pred_action']==0).mean():.3f}%"
    )

    print(
        "Mean p_expand:",
        f"{g['p_expand'].mean():.6f}"
    )

    print(
        "Target expand mag:",
        f"{g['target_expand_mag'].mean():.6f}"
    )

    print(
        "Pred expand mag:",
        f"{g['pred_expand_mag'].mean():.6f}"
    )

    print(
        "Expand mag MAE:",
        f"{np.abs(g['pred_expand_mag'] - g['target_expand_mag']).mean():.6f}"
    )

    print(
        "Target contribution:",
        f"{g['target_contribution'].mean():.6f}"
    )

    print(
        "Pred contribution:",
        f"{g['pred_contribution'].mean():.6f}"
    )


print()
print("=" * 110)
print("GLOBAL")
print("=" * 110)

gt = graphs[
    "gt"
].to_numpy(float)

for name in [
    "baseline",
    "normal_pred",
    "oracle_action_pred",
    "safe",
]:

    p = graphs[
        name
    ].to_numpy(float)

    print(
        f"{name:20s}",
        f"MAE={np.abs(p-gt).mean():.6f}",
        f"RMSE={np.sqrt(np.mean((p-gt)**2)):.6f}",
    )


print()
print(
    "V5-A2 ORACLE-ACTION DECOMPOSITION: COMPLETE"
)
