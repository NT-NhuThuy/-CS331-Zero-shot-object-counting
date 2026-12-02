#!/usr/bin/env python3

import sys
import json
import math
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))


from train_instance_relation_encoder_v3 import (
    GraphBundle,
    attach_targets,
    GraphDatasetV3,
    collate_v3,
    RelationLayer,
    make_mlp,
    move_batch,
    graph_sum,
    seed_everything,
)

from train_instance_relation_encoder_v4 import (
    binary_pos_weight,
    evaluate,
)


ABLATIONS = [
    "no_message_passing",
    "no_hs",
    "no_edge_aux",
    "reduce_only",
    "expand_only",
]


# ============================================================
# MODEL
# ============================================================

class V4AblationModel(nn.Module):

    def __init__(
        self,
        ablation,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1,
        edge_input_dim=7,
    ):

        super().__init__()

        if ablation not in ABLATIONS:
            raise ValueError(
                f"Unknown ablation: {ablation}"
            )

        self.ablation = ablation
        self.hidden_dim = hidden_dim

        # ====================================================
        # NODE ENCODER
        # ====================================================

        self.node_encoder = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(
                256,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

        # For no_hs:
        # every node starts from the same learned state.
        # Any differentiation must therefore arise from
        # relation graph geometry/message passing.
        self.constant_node = nn.Parameter(
            torch.zeros(
                1,
                hidden_dim,
            )
        )

        # ====================================================
        # EDGE ENCODER
        # ====================================================

        self.edge_encoder = nn.Sequential(
            nn.Linear(
                edge_input_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

        # ====================================================
        # MESSAGE PASSING
        # ====================================================

        self.layers = nn.ModuleList(
            [
                RelationLayer(
                    hidden_dim,
                    hidden_dim,
                    dropout,
                )
                for _ in range(
                    num_layers
                )
            ]
        )

        # ====================================================
        # INDEPENDENT REDUCE / EXPAND GATES
        # ====================================================

        self.reduce_gate = make_mlp(
            hidden_dim,
            hidden_dim,
            1,
            dropout,
        )

        self.expand_gate = make_mlp(
            hidden_dim,
            hidden_dim,
            1,
            dropout,
        )

        for head in [
            self.reduce_gate,
            self.expand_gate,
        ]:

            nn.init.zeros_(
                head[-1].weight
            )

            nn.init.zeros_(
                head[-1].bias
            )

        # ----------------------------------------------------
        # Fair initialization for branch-only ablations.
        #
        # Full V4 starts with:
        #   p_reduce = p_expand = 0.5
        #
        # so equal +/- corrections cancel and contribution=1.
        #
        # In REDUCE-only / EXPAND-only that cancellation no
        # longer exists. Starting the surviving gate at 0.5
        # would introduce a large artificial count shift.
        #
        # Initialize the surviving gate at p=0.01 instead:
        # close to native CountGD++ while keeping healthy BCE
        # gradients for positive examples.
        # ----------------------------------------------------

        branch_only_logit = math.log(
            0.01 / 0.99
        )

        if self.ablation == "reduce_only":

            nn.init.constant_(
                self.reduce_gate[-1].bias,
                branch_only_logit,
            )

        elif self.ablation == "expand_only":

            nn.init.constant_(
                self.expand_gate[-1].bias,
                branch_only_logit,
            )

        # ====================================================
        # MAGNITUDE HEADS
        # ====================================================

        self.reduce_head = make_mlp(
            hidden_dim,
            hidden_dim,
            1,
            dropout,
        )

        self.expand_head = make_mlp(
            hidden_dim,
            hidden_dim,
            1,
            dropout,
        )

        nn.init.zeros_(
            self.reduce_head[-1].weight
        )

        nn.init.zeros_(
            self.expand_head[-1].weight
        )

        reduce_init = math.log(
            0.1 / 0.9
        )

        expand_init = math.log(
            math.exp(0.1) - 1.0
        )

        nn.init.constant_(
            self.reduce_head[-1].bias,
            reduce_init,
        )

        nn.init.constant_(
            self.expand_head[-1].bias,
            expand_init,
        )

        # ====================================================
        # EDGE AUXILIARY
        # ====================================================

        self.edge_head = make_mlp(
            hidden_dim * 3,
            hidden_dim,
            3,
            dropout,
        )

    def forward(
        self,
        hs,
        edge_features,
        edge_index,
    ):

        # ====================================================
        # NODE REPRESENTATION
        # ====================================================

        if self.ablation == "no_hs":

            z = self.constant_node.expand(
                hs.shape[0],
                -1,
            )

        else:

            z = self.node_encoder(
                hs
            )

        edge_z = self.edge_encoder(
            edge_features
        )

        # ====================================================
        # GRAPH REASONING
        # ====================================================

        if (
            self.ablation
            !=
            "no_message_passing"
        ):

            for layer in self.layers:

                z = layer(
                    z,
                    edge_z,
                    edge_index,
                )

        # ====================================================
        # REDUCE
        # ====================================================

        reduce_logit = (
            self.reduce_gate(
                z
            )
            .squeeze(-1)
        )

        p_reduce = torch.sigmoid(
            reduce_logit
        )

        reduce_mag = torch.sigmoid(
            self.reduce_head(
                z
            )
            .squeeze(-1)
        )

        # ====================================================
        # EXPAND
        # ====================================================

        expand_logit = (
            self.expand_gate(
                z
            )
            .squeeze(-1)
        )

        p_expand = torch.sigmoid(
            expand_logit
        )

        expand_mag = F.softplus(
            self.expand_head(
                z
            )
            .squeeze(-1)
        )

        # ====================================================
        # BRANCH ABLATIONS
        # ====================================================

        if self.ablation == "reduce_only":

            # Explicitly remove EXPAND correction.
            p_expand_used = torch.zeros_like(
                p_expand
            )

            p_reduce_used = p_reduce

        elif self.ablation == "expand_only":

            # Explicitly remove REDUCE correction.
            p_reduce_used = torch.zeros_like(
                p_reduce
            )

            p_expand_used = p_expand

        else:

            p_reduce_used = p_reduce
            p_expand_used = p_expand

        # ====================================================
        # INSTANCE CONTRIBUTION
        # ====================================================

        contribution = (
            1.0
            -
            p_reduce_used
            *
            reduce_mag
            +
            p_expand_used
            *
            expand_mag
        )

        contribution = (
            contribution.clamp_min(
                0.0
            )
        )

        # ====================================================
        # EDGE HEAD
        # ====================================================

        if edge_index.shape[1] > 0:

            src = edge_index[0]
            dst = edge_index[1]

            pair = torch.cat(
                [
                    torch.abs(
                        z[src]
                        -
                        z[dst]
                    ),

                    z[src]
                    *
                    z[dst],

                    edge_z,
                ],
                dim=-1,
            )

            edge_logits = (
                self.edge_head(
                    pair
                )
            )

        else:

            edge_logits = torch.empty(
                (
                    0,
                    3,
                ),
                dtype=z.dtype,
                device=z.device,
            )

        # evaluate() expects the standard V4 interface.
        if self.ablation == "reduce_only":

            returned_expand_logit = (
                torch.full_like(
                    expand_logit,
                    -20.0,
                )
            )

            returned_p_expand = (
                torch.zeros_like(
                    p_expand
                )
            )

        else:

            returned_expand_logit = (
                expand_logit
            )

            returned_p_expand = (
                p_expand
            )

        if self.ablation == "expand_only":

            returned_reduce_logit = (
                torch.full_like(
                    reduce_logit,
                    -20.0,
                )
            )

            returned_p_reduce = (
                torch.zeros_like(
                    p_reduce
                )
            )

        else:

            returned_reduce_logit = (
                reduce_logit
            )

            returned_p_reduce = (
                p_reduce
            )

        return {
            "z":
                z,

            "reduce_logit":
                returned_reduce_logit,

            "expand_logit":
                returned_expand_logit,

            "p_reduce":
                returned_p_reduce,

            "p_expand":
                returned_p_expand,

            "reduce_mag":
                reduce_mag,

            "expand_mag":
                expand_mag,

            "contribution":
                contribution,

            "edge_logits":
                edge_logits,
        }


# ============================================================
# LOSS
# ============================================================

def compute_loss(
    output,
    batch,
    reduce_pos_weight,
    expand_pos_weight,
    edge_weights,
    args,
):

    ablation = args.ablation

    n_graphs = (
        batch[
            "safe_target"
        ].shape[0]
    )

    pred_count = graph_sum(
        output[
            "contribution"
        ],
        batch[
            "batch_index"
        ],
        n_graphs,
    )

    # ========================================================
    # MAIN COUNT / SET-UNION TARGET
    # ========================================================

    loss_union = F.smooth_l1_loss(
        pred_count,
        batch[
            "safe_target"
        ],
        beta=1.0,
    )

    supervised = (
        batch[
            "contrib_supervised"
        ]
    )

    action = (
        batch[
            "action_target"
        ]
    )

    zero = (
        pred_count.sum()
        *
        0.0
    )

    # ========================================================
    # REDUCE GATE + MAGNITUDE
    # ========================================================

    if ablation != "expand_only":

        reduce_target = (
            action[
                supervised
            ]
            ==
            0
        ).float()

        loss_reduce_gate = (
            F.binary_cross_entropy_with_logits(
                output[
                    "reduce_logit"
                ][
                    supervised
                ],
                reduce_target,
                pos_weight=
                    reduce_pos_weight,
            )
        )

        reduce_mask = (
            action == 0
        )

        if reduce_mask.any():

            loss_reduce_mag = (
                F.smooth_l1_loss(
                    output[
                        "reduce_mag"
                    ][
                        reduce_mask
                    ],
                    batch[
                        "reduce_target"
                    ][
                        reduce_mask
                    ],
                    beta=0.10,
                )
            )

        else:

            loss_reduce_mag = zero

    else:

        loss_reduce_gate = zero
        loss_reduce_mag = zero

    # ========================================================
    # EXPAND GATE + MAGNITUDE
    # ========================================================

    if ablation != "reduce_only":

        expand_target = (
            action[
                supervised
            ]
            ==
            2
        ).float()

        loss_expand_gate = (
            F.binary_cross_entropy_with_logits(
                output[
                    "expand_logit"
                ][
                    supervised
                ],
                expand_target,
                pos_weight=
                    expand_pos_weight,
            )
        )

        expand_mask = (
            action == 2
        )

        if expand_mask.any():

            loss_expand_mag = (
                F.smooth_l1_loss(
                    torch.log1p(
                        output[
                            "expand_mag"
                        ][
                            expand_mask
                        ]
                    ),
                    torch.log1p(
                        batch[
                            "expand_target"
                        ][
                            expand_mask
                        ]
                    ),
                    beta=0.20,
                )
            )

        else:

            loss_expand_mag = zero

    else:

        loss_expand_gate = zero
        loss_expand_mag = zero

    # ========================================================
    # CONTRIBUTION AUXILIARY
    # ========================================================

    loss_contrib = (
        F.smooth_l1_loss(
            output[
                "contribution"
            ][
                supervised
            ],
            batch[
                "contrib_target"
            ][
                supervised
            ],
            beta=0.25,
        )
    )

    # ========================================================
    # UNCERTAIN NODE CONSERVATIVE PRIOR
    # ========================================================

    uncertain = (
        ~supervised
    )

    if uncertain.any():

        loss_uncertain = (
            F.smooth_l1_loss(
                output[
                    "contribution"
                ][
                    uncertain
                ],
                torch.ones_like(
                    output[
                        "contribution"
                    ][
                        uncertain
                    ]
                ),
                beta=0.25,
            )
        )

    else:

        loss_uncertain = zero

    # ========================================================
    # EXCLUSIVITY
    # ========================================================

    if ablation in [
        "reduce_only",
        "expand_only",
    ]:

        loss_exclusive = zero

    else:

        loss_exclusive = (
            (
                output[
                    "p_reduce"
                ][
                    supervised
                ]
                *
                output[
                    "p_expand"
                ][
                    supervised
                ]
            )
            .mean()
        )

    # ========================================================
    # EDGE AUXILIARY
    # ========================================================

    if ablation == "no_edge_aux":

        loss_edge = zero

    else:

        edge_mask = (
            batch[
                "edge_target"
            ]
            >=
            0
        )

        if (
            edge_mask.any()
            and
            output[
                "edge_logits"
            ].shape[0]
            >
            0
        ):

            loss_edge = (
                F.cross_entropy(
                    output[
                        "edge_logits"
                    ][
                        edge_mask
                    ],
                    batch[
                        "edge_target"
                    ][
                        edge_mask
                    ],
                    weight=
                        edge_weights,
                )
            )

        else:

            loss_edge = zero

    total = (
        loss_union
        +
        args.lambda_reduce_gate
        *
        loss_reduce_gate
        +
        args.lambda_expand_gate
        *
        loss_expand_gate
        +
        args.lambda_reduce_mag
        *
        loss_reduce_mag
        +
        args.lambda_expand_mag
        *
        loss_expand_mag
        +
        args.lambda_contrib
        *
        loss_contrib
        +
        args.lambda_uncertain
        *
        loss_uncertain
        +
        args.lambda_exclusive
        *
        loss_exclusive
        +
        args.lambda_edge
        *
        loss_edge
    )

    return {
        "total":
            total,

        "union":
            loss_union,

        "reduce_gate":
            loss_reduce_gate,

        "expand_gate":
            loss_expand_gate,

        "reduce_mag":
            loss_reduce_mag,

        "expand_mag":
            loss_expand_mag,

        "contrib":
            loss_contrib,

        "uncertain":
            loss_uncertain,

        "exclusive":
            loss_exclusive,

        "edge":
            loss_edge,
    }


# ============================================================
# TRAIN EPOCH
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    reduce_pos_weight,
    expand_pos_weight,
    edge_weights,
    args,
):

    model.train()

    totals = {
        k: 0.0
        for k in [
            "total",
            "union",
            "reduce_gate",
            "expand_gate",
            "reduce_mag",
            "expand_mag",
            "contrib",
            "uncertain",
            "exclusive",
            "edge",
        ]
    }

    steps = 0

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        optimizer.zero_grad(
            set_to_none=True
        )

        output = model(
            batch["hs"],
            batch["edge_features"],
            batch["edge_index"],
        )

        losses = compute_loss(
            output,
            batch,
            reduce_pos_weight,
            expand_pos_weight,
            edge_weights,
            args,
        )

        losses[
            "total"
        ].backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0,
        )

        optimizer.step()

        for k in totals:

            totals[k] += float(
                losses[k]
                .detach()
                .cpu()
            )

        steps += 1

    for k in totals:

        totals[k] /= max(
            steps,
            1,
        )

    return totals


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    metrics,
    args,
):

    torch.save(
        {
            "epoch":
                epoch,

            "ablation":
                args.ablation,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "metrics":
                metrics,

            "args":
                vars(args),
        },
        path,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ablation",
        required=True,
        choices=ABLATIONS,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--num-layers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--dropout",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=3e-4,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=10,
    )

    # Frozen V4 weights.
    parser.add_argument(
        "--lambda-reduce-gate",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lambda-expand-gate",
        type=float,
        default=0.75,
    )

    parser.add_argument(
        "--lambda-reduce-mag",
        type=float,
        default=0.25,
    )

    parser.add_argument(
        "--lambda-expand-mag",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lambda-contrib",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--lambda-uncertain",
        type=float,
        default=0.1,
    )

    parser.add_argument(
        "--lambda-exclusive",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--lambda-edge",
        type=float,
        default=0.2,
    )

    parser.add_argument(
        "--max-train-graphs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-val-graphs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    seed_everything(
        args.seed
    )

    if args.output_dir is None:

        out_root = Path(
            f"outputs/v4_ablation_"
            f"{args.ablation}_"
            f"seed{args.seed}"
        )

    else:

        out_root = Path(
            args.output_dir
        )

    out_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # DATA
    # ========================================================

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
        train
    )

    attach_targets(
        val
    )

    train_ids = np.arange(
        train.num_graphs,
        dtype=np.int64,
    )

    val_ids = np.arange(
        val.num_graphs,
        dtype=np.int64,
    )

    if args.max_train_graphs is not None:

        train_ids = train_ids[
            :args.max_train_graphs
        ]

    if args.max_val_graphs is not None:

        val_ids = val_ids[
            :args.max_val_graphs
        ]

    train_loader = DataLoader(
        GraphDatasetV3(
            train,
            train_ids,
        ),
        batch_size=
            args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=
            collate_v3,
    )

    val_loader = DataLoader(
        GraphDatasetV3(
            val,
            val_ids,
        ),
        batch_size=
            args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=
            collate_v3,
    )

    # ========================================================
    # WEIGHTS
    # ========================================================

    _, _, reduce_weight = (
        binary_pos_weight(
            train.action_target,
            0,
        )
    )

    _, _, expand_weight = (
        binary_pos_weight(
            train.action_target,
            2,
        )
    )

    edge_valid = (
        train.edge_target >= 0
    )

    edge_counts = np.bincount(
        train.edge_target[
            edge_valid
        ],
        minlength=3,
    ).astype(
        np.float64
    )

    edge_w = np.sqrt(
        edge_counts.sum()
        /
        (
            3.0
            *
            np.maximum(
                edge_counts,
                1.0,
            )
        )
    )

    edge_w = (
        edge_w
        /
        edge_w.mean()
    )

    # ========================================================
    # MODEL
    # ========================================================

    device = torch.device(
        "cuda"
        if
        torch.cuda.is_available()
        else
        "cpu"
    )

    print("=" * 110)
    print(
        "V4 ABLATION"
    )
    print("=" * 110)

    print(
        "Ablation:",
        args.ablation
    )

    print(
        "Seed:",
        args.seed
    )

    print(
        "Device:",
        device
    )

    print(
        "Output:",
        out_root
    )

    model = V4AblationModel(
        ablation=
            args.ablation,

        hidden_dim=
            args.hidden_dim,

        num_layers=
            args.num_layers,

        dropout=
            args.dropout,

        edge_input_dim=
            train.edge_features.shape[1],
    ).to(
        device
    )

    reduce_pos_weight = torch.tensor(
        reduce_weight,
        dtype=torch.float32,
        device=device,
    )

    expand_pos_weight = torch.tensor(
        expand_weight,
        dtype=torch.float32,
        device=device,
    )

    edge_weights = torch.tensor(
        edge_w,
        dtype=torch.float32,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # ========================================================
    # INITIAL DIAGNOSTIC
    # ========================================================

    initial_metrics, _ = evaluate(
        model,
        val_loader,
        device,
    )

    print()
    print("=" * 110)
    print("INITIAL")
    print("=" * 110)

    for k, v in initial_metrics.items():

        print(
            f"{k:32s}: {v}"
        )

    # We deliberately select checkpoints only from
    # trained epochs, not epoch 0.
    best_count = float(
        "inf"
    )

    best_structural = float(
        "inf"
    )

    best_count_epoch = -1
    best_structural_epoch = -1

    best_count_path = (
        out_root /
        "best_count.pt"
    )

    best_structural_path = (
        out_root /
        "best_structural.pt"
    )

    history = []

    patience_count = 0

    # ========================================================
    # TRAIN
    # ========================================================

    for epoch in range(
        1,
        args.epochs + 1,
    ):

        train_losses = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            reduce_pos_weight,
            expand_pos_weight,
            edge_weights,
            args,
        )

        metrics, predictions = (
            evaluate(
                model,
                val_loader,
                device,
            )
        )

        history.append(
            {
                "epoch":
                    epoch,

                **{
                    f"train_{k}":
                        v
                    for k, v
                    in train_losses.items()
                },

                **{
                    f"val_{k}":
                        v
                    for k, v
                    in metrics.items()
                },
            }
        )

        print()
        print(
            f"[Epoch {epoch:03d}] "
            f"GT={metrics['gt_mae']:.4f} "
            f"safe={metrics['safe_mae']:.4f} "
            f"rec={metrics['oracle_headroom_recovery']:.3f} "
            f"predΔ={metrics['mean_pred_delta']:.3f} "
            f"sign={metrics['nonzero_delta_sign_accuracy']:.3f} "
            f"R-F1={metrics['reduce_gate_f1']:.3f} "
            f"E-F1={metrics['expand_gate_f1']:.3f}"
        )

        improved = False

        # ----------------------------------------------------
        # COUNT CHECKPOINT
        # ----------------------------------------------------

        if (
            metrics[
                "gt_mae"
            ]
            <
            best_count
        ):

            best_count = (
                metrics[
                    "gt_mae"
                ]
            )

            best_count_epoch = (
                epoch
            )

            save_checkpoint(
                best_count_path,
                epoch,
                model,
                optimizer,
                metrics,
                args,
            )

            predictions.to_csv(
                out_root /
                "best_count_val_predictions.csv",
                index=False,
            )

            print(
                "  -> NEW BEST COUNT"
            )

            improved = True

        # ----------------------------------------------------
        # STRUCTURAL CHECKPOINT
        # ----------------------------------------------------

        if (
            metrics[
                "safe_mae"
            ]
            <
            best_structural
        ):

            best_structural = (
                metrics[
                    "safe_mae"
                ]
            )

            best_structural_epoch = (
                epoch
            )

            save_checkpoint(
                best_structural_path,
                epoch,
                model,
                optimizer,
                metrics,
                args,
            )

            predictions.to_csv(
                out_root /
                "best_structural_val_predictions.csv",
                index=False,
            )

            print(
                "  -> NEW BEST STRUCTURAL"
            )

            improved = True

        if improved:

            patience_count = 0

        else:

            patience_count += 1

        pd.DataFrame(
            history
        ).to_csv(
            out_root /
            "history.csv",
            index=False,
        )

        if (
            patience_count
            >=
            args.patience
        ):

            print(
                "Early stopping."
            )
            break

    # ========================================================
    # FINAL
    # ========================================================

    final = {}

    for name, path in [
        (
            "best_count",
            best_count_path,
        ),
        (
            "best_structural",
            best_structural_path,
        ),
    ]:

        checkpoint = torch.load(
            path,
            map_location=device,
            weights_only=False,
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ]
        )

        metrics, predictions = (
            evaluate(
                model,
                val_loader,
                device,
            )
        )

        final[
            name
        ] = {
            "epoch":
                int(
                    checkpoint[
                        "epoch"
                    ]
                ),

            "metrics":
                metrics,
        }

        predictions.to_csv(
            out_root /
            f"{name}_final_predictions.csv",
            index=False,
        )

    with open(
        out_root /
        "final_metrics.json",
        "w",
    ) as f:

        json.dump(
            {
                "ablation":
                    args.ablation,

                "seed":
                    args.seed,

                "best_count_epoch":
                    best_count_epoch,

                "best_structural_epoch":
                    best_structural_epoch,

                "results":
                    final,

                "test_accessed":
                    False,
            },
            f,
            indent=2,
        )

    print()
    print("=" * 110)
    print("FINAL ABLATION")
    print("=" * 110)

    print(
        "Ablation:",
        args.ablation
    )

    for name, result in final.items():

        print()
        print(
            name.upper(),
            "epoch=",
            result["epoch"],
        )

        for k, v in (
            result[
                "metrics"
            ].items()
        ):

            print(
                f"{k:32s}: {v}"
            )

    print()
    print(
        "TEST split was NOT accessed."
    )


if __name__ == "__main__":
    main()
