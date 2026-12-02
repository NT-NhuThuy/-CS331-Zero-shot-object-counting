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

from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import f1_score


# ============================================================
# REUSE V1 INFRASTRUCTURE
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent

sys.path.insert(
    0,
    str(SCRIPT_DIR),
)

from train_instance_relation_encoder_v1 import (
    seed_everything,
    GraphBundle,
    RelationLayer,
    make_mlp,
    move_batch,
    graph_sum,
    sqrt_inverse_class_weights,
)


OUT_ROOT = Path(
    "outputs/instance_relation_encoder_v2"
)


# ============================================================
# FACTORIZED TARGETS
#
# contribution:
#
#     r_i = c_i * u_i
#
# c_i:
#     point-derived query cardinality
#
# u_i:
#     contribution / cardinality
#
#     = average inverse instance multiplicity
#
#     1.0   -> query instances are unique
#     <1.0  -> query overlaps / duplicates evidence
# ============================================================

def attach_factor_targets(
    bundle,
):

    card = (
        bundle.nodes[
            "point_cardinality"
        ]
        .to_numpy(
            dtype=np.float32
        )
    )

    supervised = (
        bundle.contrib_supervised
        ==
        1
    )

    unique = np.full(
        len(card),
        np.nan,
        dtype=np.float32,
    )

    unique[
        supervised
    ] = (
        bundle.contrib_target[
            supervised
        ]
        /
        card[
            supervised
        ]
    )

    if np.any(
        unique[
            supervised
        ]
        <=
        0
    ):

        raise RuntimeError(
            "Uniqueness target <= 0."
        )

    if np.any(
        unique[
            supervised
        ]
        >
        1.0001
    ):

        bad = unique[
            supervised
        ].max()

        raise RuntimeError(
            f"Uniqueness target > 1: {bad}"
        )

    bundle.exact_cardinality = card
    bundle.uniqueness_target = unique

    # --------------------------------------------------------
    # Cardinality bucket:
    # 1 / 2 / 3 / 4+
    # --------------------------------------------------------

    bucket = np.full(
        len(card),
        -1,
        dtype=np.int64,
    )

    bucket[
        card == 1
    ] = 0

    bucket[
        card == 2
    ] = 1

    bucket[
        card == 3
    ] = 2

    bucket[
        card >= 4
    ] = 3

    bundle.cardinality_bucket_exact = (
        bucket
    )

    # --------------------------------------------------------
    # Uniqueness class:
    #
    # 0 = unique / KEEP
    # 1 = redundant / REDUCE
    # --------------------------------------------------------

    unique_class = np.full(
        len(card),
        -1,
        dtype=np.int64,
    )

    unique_class[
        supervised
        &
        (
            unique
            >=
            0.999999
        )
    ] = 0

    unique_class[
        supervised
        &
        (
            unique
            <
            0.999999
        )
    ] = 1

    bundle.uniqueness_class = (
        unique_class
    )


# ============================================================
# DATASET
# ============================================================

class FactorizedGraphDataset(
    Dataset
):

    def __init__(
        self,
        bundle,
        graph_ids=None,
    ):

        self.b = bundle

        if graph_ids is None:

            graph_ids = np.arange(
                bundle.num_graphs,
                dtype=np.int64,
            )

        self.graph_ids = np.asarray(
            graph_ids,
            dtype=np.int64,
        )

    def __len__(self):

        return len(
            self.graph_ids
        )

    def __getitem__(
        self,
        index,
    ):

        b = self.b

        graph_id = int(
            self.graph_ids[
                index
            ]
        )

        na = int(
            b.node_offsets[
                graph_id
            ]
        )

        nb = int(
            b.node_offsets[
                graph_id + 1
            ]
        )

        node_ids = (
            b.node_order[
                na:nb
            ]
        )

        ea = int(
            b.edge_offsets[
                graph_id
            ]
        )

        eb = int(
            b.edge_offsets[
                graph_id + 1
            ]
        )

        edge_ids = (
            b.edge_order[
                ea:eb
            ]
        )

        if len(
            edge_ids
        ) > 0:

            global_edge = (
                b.edge_index[
                    :,
                    edge_ids
                ]
            )

            local_edge = (
                b.node_local_index[
                    global_edge
                ]
            )

        else:

            local_edge = np.empty(
                (
                    2,
                    0,
                ),
                dtype=np.int64,
            )

        info = (
            b.graph_info.iloc[
                graph_id
            ]
        )

        return {
            "hs":
                np.asarray(
                    b.hs[
                        node_ids
                    ],
                    dtype=np.float32,
                ),

            "contrib_target":
                b.contrib_target[
                    node_ids
                ],

            "contrib_supervised":
                b.contrib_supervised[
                    node_ids
                ],

            "exact_cardinality":
                b.exact_cardinality[
                    node_ids
                ],

            "cardinality_bucket":
                b.cardinality_bucket_exact[
                    node_ids
                ],

            "uniqueness_target":
                b.uniqueness_target[
                    node_ids
                ],

            "uniqueness_class":
                b.uniqueness_class[
                    node_ids
                ],

            "edge_index":
                local_edge.astype(
                    np.int64
                ),

            "edge_features":
                b.edge_features[
                    edge_ids
                ],

            "edge_target":
                b.edge_target[
                    edge_ids
                ],

            "safe_target":
                float(
                    info[
                        "structural_target_keep_uncertain"
                    ]
                ),

            "gt_count":
                float(
                    info[
                        "gt_count"
                    ]
                ),

            "baseline_count":
                float(
                    info[
                        "baseline_count"
                    ]
                ),

            "file_name":
                str(
                    info[
                        "file_name"
                    ]
                ),
        }


# ============================================================
# COLLATE
# ============================================================

def collate_graphs_v2(
    samples,
):

    hs = []

    contrib_target = []
    contrib_supervised = []

    exact_cardinality = []
    cardinality_bucket = []

    uniqueness_target = []
    uniqueness_class = []

    edge_index = []
    edge_features = []
    edge_target = []

    batch_index = []

    safe_target = []
    gt_count = []
    baseline_count = []

    file_names = []

    node_offset = 0

    for batch_id, s in enumerate(
        samples
    ):

        n = (
            s[
                "hs"
            ].shape[0]
        )

        hs.append(
            torch.from_numpy(
                s["hs"]
            )
        )

        contrib_target.append(
            torch.from_numpy(
                s[
                    "contrib_target"
                ]
            )
        )

        contrib_supervised.append(
            torch.from_numpy(
                s[
                    "contrib_supervised"
                ]
            )
        )

        exact_cardinality.append(
            torch.from_numpy(
                s[
                    "exact_cardinality"
                ]
            )
        )

        cardinality_bucket.append(
            torch.from_numpy(
                s[
                    "cardinality_bucket"
                ]
            )
        )

        uniqueness_target.append(
            torch.from_numpy(
                s[
                    "uniqueness_target"
                ]
            )
        )

        uniqueness_class.append(
            torch.from_numpy(
                s[
                    "uniqueness_class"
                ]
            )
        )

        batch_index.append(
            torch.full(
                (n,),
                batch_id,
                dtype=torch.long,
            )
        )

        if (
            s[
                "edge_index"
            ].shape[1]
            >
            0
        ):

            edge_index.append(
                torch.from_numpy(
                    s[
                        "edge_index"
                    ]
                ).long()
                +
                node_offset
            )

            edge_features.append(
                torch.from_numpy(
                    s[
                        "edge_features"
                    ]
                )
            )

            edge_target.append(
                torch.from_numpy(
                    s[
                        "edge_target"
                    ]
                )
            )

        safe_target.append(
            s[
                "safe_target"
            ]
        )

        gt_count.append(
            s[
                "gt_count"
            ]
        )

        baseline_count.append(
            s[
                "baseline_count"
            ]
        )

        file_names.append(
            s[
                "file_name"
            ]
        )

        node_offset += n

    if edge_index:

        edge_index = torch.cat(
            edge_index,
            dim=1,
        )

        edge_features = torch.cat(
            edge_features,
            dim=0,
        )

        edge_target = torch.cat(
            edge_target,
            dim=0,
        )

    else:

        edge_index = torch.empty(
            (
                2,
                0,
            ),
            dtype=torch.long,
        )

        edge_features = torch.empty(
            (
                0,
                7,
            ),
            dtype=torch.float32,
        )

        edge_target = torch.empty(
            (
                0,
            ),
            dtype=torch.long,
        )

    return {
        "hs":
            torch.cat(
                hs,
                dim=0,
            ).float(),

        "contrib_target":
            torch.cat(
                contrib_target,
                dim=0,
            ).float(),

        "contrib_supervised":
            torch.cat(
                contrib_supervised,
                dim=0,
            ).bool(),

        "exact_cardinality":
            torch.cat(
                exact_cardinality,
                dim=0,
            ).float(),

        "cardinality_bucket":
            torch.cat(
                cardinality_bucket,
                dim=0,
            ).long(),

        "uniqueness_target":
            torch.cat(
                uniqueness_target,
                dim=0,
            ).float(),

        "uniqueness_class":
            torch.cat(
                uniqueness_class,
                dim=0,
            ).long(),

        "edge_index":
            edge_index,

        "edge_features":
            edge_features.float(),

        "edge_target":
            edge_target.long(),

        "batch_index":
            torch.cat(
                batch_index,
                dim=0,
            ),

        "safe_target":
            torch.tensor(
                safe_target,
                dtype=torch.float32,
            ),

        "gt_count":
            torch.tensor(
                gt_count,
                dtype=torch.float32,
            ),

        "baseline_count":
            torch.tensor(
                baseline_count,
                dtype=torch.float32,
            ),

        "file_names":
            file_names,
    }


# ============================================================
# MODEL V2
# ============================================================

class InstanceRelationEncoderV2(
    nn.Module
):

    def __init__(
        self,
        hidden_dim=128,
        num_layers=2,
        dropout=0.1,
        edge_input_dim=7,
    ):

        super().__init__()

        self.node_encoder = nn.Sequential(
            nn.LayerNorm(
                256
            ),
            nn.Linear(
                256,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
        )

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

        # ----------------------------------------------------
        # CARDINALITY BRANCH
        #
        # Predict log(c_i).
        #
        # Init = 0
        # => c_i = exp(0) = 1
        # => native CountGD++ assumption.
        # ----------------------------------------------------

        self.card_body = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
        )

        self.card_out = nn.Linear(
            hidden_dim,
            1,
        )

        nn.init.zeros_(
            self.card_out.weight
        )

        nn.init.zeros_(
            self.card_out.bias
        )

        # ----------------------------------------------------
        # UNIQUENESS BRANCH
        #
        # u_i = 1 initially.
        #
        # We parameterize:
        #
        # log(u) = log(2) - softplus(raw)
        #
        # raw = 0
        # => log(u) = 0
        # => u = 1
        #
        # Positive raw reduces uniqueness.
        # ----------------------------------------------------

        self.unique_body = nn.Sequential(
            nn.Linear(
                hidden_dim,
                hidden_dim,
            ),
            nn.GELU(),
            nn.Dropout(
                dropout
            ),
        )

        self.unique_out = nn.Linear(
            hidden_dim,
            1,
        )

        nn.init.zeros_(
            self.unique_out.weight
        )

        nn.init.zeros_(
            self.unique_out.bias
        )

        # ----------------------------------------------------
        # EDGE SHARED-INSTANCE HEAD
        # 0 / 1 / 2+
        # ----------------------------------------------------

        self.edge_head = make_mlp(
            hidden_dim
            * 3,
            hidden_dim,
            3,
            dropout,
        )

        self.log2 = math.log(
            2.0
        )

    def forward(
        self,
        hs,
        edge_features,
        edge_index,
    ):

        z = self.node_encoder(
            hs
        )

        edge_z = self.edge_encoder(
            edge_features
        )

        for layer in self.layers:

            z = layer(
                z,
                edge_z,
                edge_index,
            )

        # ====================================================
        # CARDINALITY
        # ====================================================

        raw_log_card = (
            self.card_out(
                self.card_body(
                    z
                )
            )
            .squeeze(-1)
        )

        # Physical cardinality >= 1.
        #
        # During loss we supervise raw_log_card directly
        # against log(c).
        #
        # For count computation use a safe physical clamp.
        log_card_for_count = torch.clamp(
            raw_log_card,
            min=0.0,
            max=6.5,
        )

        cardinality = torch.exp(
            log_card_for_count
        )

        # ====================================================
        # UNIQUENESS
        # ====================================================

        raw_unique = (
            self.unique_out(
                self.unique_body(
                    z
                )
            )
            .squeeze(-1)
        )

        predicted_log_unique = (
            self.log2
            -
            F.softplus(
                raw_unique
            )
        )

        log_unique_for_count = torch.clamp(
            predicted_log_unique,
            min=-6.0,
            max=0.0,
        )

        uniqueness = torch.exp(
            log_unique_for_count
        )

        # ====================================================
        # CONTRIBUTION
        # ====================================================

        contribution = (
            cardinality
            *
            uniqueness
        )

        # ====================================================
        # EDGE HEAD
        # ====================================================

        if (
            edge_index.shape[1]
            >
            0
        ):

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
                device=z.device,
                dtype=z.dtype,
            )

        return {
            "z":
                z,

            "raw_log_card":
                raw_log_card,

            "cardinality":
                cardinality,

            "predicted_log_unique":
                predicted_log_unique,

            "uniqueness":
                uniqueness,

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
    card_weights,
    unique_weights,
    edge_weights,
    args,
):

    contribution = (
        output[
            "contribution"
        ]
    )

    num_graphs = (
        batch[
            "safe_target"
        ].shape[0]
    )

    pred_count = graph_sum(
        contribution,
        batch[
            "batch_index"
        ],
        num_graphs,
    )

    # ========================================================
    # MAIN IMAGE-LEVEL SET-UNION LOSS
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

    # ========================================================
    # CARDINALITY LOSS
    #
    # log cardinality stabilizes the long tail:
    #
    # 1,2,3,...,59,...
    # ========================================================

    if supervised.any():

        true_card = (
            batch[
                "exact_cardinality"
            ][
                supervised
            ]
        )

        target_log_card = torch.log(
            true_card.clamp_min(
                1.0
            )
        )

        pred_log_card = (
            output[
                "raw_log_card"
            ][
                supervised
            ]
        )

        card_loss_per_node = (
            F.smooth_l1_loss(
                pred_log_card,
                target_log_card,
                beta=0.20,
                reduction="none",
            )
        )

        card_bucket = (
            batch[
                "cardinality_bucket"
            ][
                supervised
            ]
        )

        node_card_weight = (
            card_weights[
                card_bucket
            ]
        )

        loss_card = (
            card_loss_per_node
            *
            node_card_weight
        ).mean()

    else:

        loss_card = (
            contribution.sum()
            *
            0.0
        )

    # ========================================================
    # UNIQUENESS / REDUNDANCY LOSS
    # ========================================================

    if supervised.any():

        true_unique = (
            batch[
                "uniqueness_target"
            ][
                supervised
            ]
        )

        target_log_unique = torch.log(
            true_unique.clamp_min(
                1e-6
            )
        )

        pred_log_unique = (
            output[
                "predicted_log_unique"
            ][
                supervised
            ]
        )

        unique_loss_per_node = (
            F.smooth_l1_loss(
                pred_log_unique,
                target_log_unique,
                beta=0.10,
                reduction="none",
            )
        )

        unique_class = (
            batch[
                "uniqueness_class"
            ][
                supervised
            ]
        )

        node_unique_weight = (
            unique_weights[
                unique_class
            ]
        )

        loss_unique = (
            unique_loss_per_node
            *
            node_unique_weight
        ).mean()

    else:

        loss_unique = (
            contribution.sum()
            *
            0.0
        )

    # ========================================================
    # CANONICAL CONTRIBUTION AUXILIARY
    # ========================================================

    if supervised.any():

        loss_contrib = (
            F.smooth_l1_loss(
                contribution[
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

    else:

        loss_contrib = (
            contribution.sum()
            *
            0.0
        )

    # ========================================================
    # ZERO-POINT UNCERTAIN:
    #
    # Not background.
    #
    # Structural resolver is asked to preserve native
    # contribution approximately 1.
    # ========================================================

    uncertain = (
        ~supervised
    )

    if uncertain.any():

        loss_uncertain = (
            F.smooth_l1_loss(
                contribution[
                    uncertain
                ],
                torch.ones_like(
                    contribution[
                        uncertain
                    ]
                ),
                beta=0.25,
            )
        )

    else:

        loss_uncertain = (
            contribution.sum()
            *
            0.0
        )

    # ========================================================
    # EDGE SHARED-INSTANCE AUXILIARY
    # ========================================================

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

        loss_edge = (
            contribution.sum()
            *
            0.0
        )

    total = (
        loss_union
        +
        args.lambda_card
        *
        loss_card
        +
        args.lambda_unique
        *
        loss_unique
        +
        args.lambda_contrib
        *
        loss_contrib
        +
        args.lambda_uncertain
        *
        loss_uncertain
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

        "card":
            loss_card,

        "unique":
            loss_unique,

        "contrib":
            loss_contrib,

        "uncertain":
            loss_uncertain,

        "edge":
            loss_edge,

        "pred_count":
            pred_count,
    }


# ============================================================
# TRAIN
# ============================================================

def train_epoch(
    model,
    loader,
    optimizer,
    device,
    card_weights,
    unique_weights,
    edge_weights,
    args,
):

    model.train()

    totals = {
        "total": 0.0,
        "union": 0.0,
        "card": 0.0,
        "unique": 0.0,
        "contrib": 0.0,
        "uncertain": 0.0,
        "edge": 0.0,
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
            batch[
                "hs"
            ],
            batch[
                "edge_features"
            ],
            batch[
                "edge_index"
            ],
        )

        loss = compute_loss(
            output,
            batch,
            card_weights,
            unique_weights,
            edge_weights,
            args,
        )

        loss[
            "total"
        ].backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            5.0,
        )

        optimizer.step()

        for k in totals:

            totals[k] += float(
                loss[k]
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
# EVALUATE
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
):

    model.eval()

    pred_counts = []
    safe_targets = []
    gt_counts = []
    baseline_counts = []

    card_pred = []
    card_true = []

    unique_pred = []
    unique_true = []

    contrib_pred = []
    contrib_true = []

    edge_pred = []
    edge_true = []

    file_names = []

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        output = model(
            batch[
                "hs"
            ],
            batch[
                "edge_features"
            ],
            batch[
                "edge_index"
            ],
        )

        num_graphs = (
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
            num_graphs,
        )

        pred_counts.append(
            pred_count
            .cpu()
            .numpy()
        )

        safe_targets.append(
            batch[
                "safe_target"
            ]
            .cpu()
            .numpy()
        )

        gt_counts.append(
            batch[
                "gt_count"
            ]
            .cpu()
            .numpy()
        )

        baseline_counts.append(
            batch[
                "baseline_count"
            ]
            .cpu()
            .numpy()
        )

        file_names.extend(
            batch[
                "file_names"
            ]
        )

        supervised = (
            batch[
                "contrib_supervised"
            ]
        )

        if supervised.any():

            cp = (
                output[
                    "cardinality"
                ][
                    supervised
                ]
            )

            ct = (
                batch[
                    "exact_cardinality"
                ][
                    supervised
                ]
            )

            card_pred.append(
                cp.cpu().numpy()
            )

            card_true.append(
                ct.cpu().numpy()
            )

            up = (
                output[
                    "uniqueness"
                ][
                    supervised
                ]
            )

            ut = (
                batch[
                    "uniqueness_target"
                ][
                    supervised
                ]
            )

            unique_pred.append(
                up.cpu().numpy()
            )

            unique_true.append(
                ut.cpu().numpy()
            )

            rp = (
                output[
                    "contribution"
                ][
                    supervised
                ]
            )

            rt = (
                batch[
                    "contrib_target"
                ][
                    supervised
                ]
            )

            contrib_pred.append(
                rp.cpu().numpy()
            )

            contrib_true.append(
                rt.cpu().numpy()
            )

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

            ep = (
                output[
                    "edge_logits"
                ][
                    edge_mask
                ]
                .argmax(
                    dim=-1
                )
            )

            edge_pred.append(
                ep.cpu().numpy()
            )

            edge_true.append(
                batch[
                    "edge_target"
                ][
                    edge_mask
                ]
                .cpu()
                .numpy()
            )

    pred = np.concatenate(
        pred_counts
    )

    safe = np.concatenate(
        safe_targets
    )

    gt = np.concatenate(
        gt_counts
    )

    baseline = np.concatenate(
        baseline_counts
    )

    safe_err = (
        pred
        -
        safe
    )

    gt_err = (
        pred
        -
        gt
    )

    baseline_gt_err = (
        baseline
        -
        gt
    )

    baseline_safe_err = (
        baseline
        -
        safe
    )

    oracle_gt_err = (
        safe
        -
        gt
    )

    pred_delta = (
        pred
        -
        baseline
    )

    true_delta = (
        safe
        -
        baseline
    )

    nonzero = (
        true_delta
        !=
        0
    )

    if nonzero.any():

        sign_acc = float(
            (
                np.sign(
                    pred_delta[
                        nonzero
                    ]
                )
                ==
                np.sign(
                    true_delta[
                        nonzero
                    ]
                )
            ).mean()
        )

    else:

        sign_acc = float(
            "nan"
        )

    baseline_gt_mae = float(
        np.abs(
            baseline_gt_err
        ).mean()
    )

    safe_oracle_gt_mae = float(
        np.abs(
            oracle_gt_err
        ).mean()
    )

    gt_mae = float(
        np.abs(
            gt_err
        ).mean()
    )

    denominator = (
        baseline_gt_mae
        -
        safe_oracle_gt_mae
    )

    metrics = {
        "safe_mae":
            float(
                np.abs(
                    safe_err
                ).mean()
            ),

        "safe_rmse":
            float(
                np.sqrt(
                    np.mean(
                        safe_err
                        **
                        2
                    )
                )
            ),

        "gt_mae":
            gt_mae,

        "gt_rmse":
            float(
                np.sqrt(
                    np.mean(
                        gt_err
                        **
                        2
                    )
                )
            ),

        "baseline_safe_mae":
            float(
                np.abs(
                    baseline_safe_err
                ).mean()
            ),

        "baseline_gt_mae":
            baseline_gt_mae,

        "safe_oracle_gt_mae":
            safe_oracle_gt_mae,

        "oracle_headroom_recovery":
            float(
                (
                    baseline_gt_mae
                    -
                    gt_mae
                )
                /
                denominator
            )
            if
            abs(
                denominator
            )
            >
            1e-8
            else
            float(
                "nan"
            ),

        "mean_true_delta":
            float(
                true_delta.mean()
            ),

        "mean_pred_delta":
            float(
                pred_delta.mean()
            ),

        "delta_mae":
            float(
                np.abs(
                    pred_delta
                    -
                    true_delta
                ).mean()
            ),

        "nonzero_delta_sign_accuracy":
            sign_acc,
    }

    cp = np.concatenate(
        card_pred
    )

    ct = np.concatenate(
        card_true
    )

    metrics[
        "cardinality_mae"
    ] = float(
        np.abs(
            cp
            -
            ct
        ).mean()
    )

    merged_mask = (
        ct
        >=
        2
    )

    if merged_mask.any():

        metrics[
            "merged_cardinality_mae"
        ] = float(
            np.abs(
                cp[
                    merged_mask
                ]
                -
                ct[
                    merged_mask
                ]
            ).mean()
        )

    up = np.concatenate(
        unique_pred
    )

    ut = np.concatenate(
        unique_true
    )

    metrics[
        "uniqueness_mae"
    ] = float(
        np.abs(
            up
            -
            ut
        ).mean()
    )

    rp = np.concatenate(
        contrib_pred
    )

    rt = np.concatenate(
        contrib_true
    )

    metrics[
        "contribution_mae"
    ] = float(
        np.abs(
            rp
            -
            rt
        ).mean()
    )

    if edge_pred:

        metrics[
            "edge_macro_f1"
        ] = float(
            f1_score(
                np.concatenate(
                    edge_true
                ),
                np.concatenate(
                    edge_pred
                ),
                average="macro",
                zero_division=0,
            )
        )

    pred_df = pd.DataFrame(
        {
            "file_name":
                file_names,

            "prediction":
                pred,

            "safe_structural_target":
                safe,

            "gt_count":
                gt,

            "baseline_count":
                baseline,

            "predicted_delta":
                pred_delta,

            "true_structural_delta":
                true_delta,
        }
    )

    return (
        metrics,
        pred_df,
    )


# ============================================================
# CHECKPOINT
# ============================================================

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    args,
    train_bundle,
    metrics,
):

    torch.save(
        {
            "epoch":
                epoch,

            "model_state_dict":
                model.state_dict(),

            "optimizer_state_dict":
                optimizer.state_dict(),

            "args":
                vars(args),

            "edge_mean":
                train_bundle.edge_mean,

            "edge_std":
                train_bundle.edge_std,

            "metrics":
                metrics,
        },
        path,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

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
        "--weight-decay",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--lambda-card",
        type=float,
        default=0.5,
    )

    parser.add_argument(
        "--lambda-unique",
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
        "--lambda-edge",
        type=float,
        default=0.2,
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

    args = parser.parse_args()

    seed_everything(
        args.seed
    )

    OUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 110)
    print(
        "INSTANCE RELATION ENCODER V2"
    )
    print(
        "CARDINALITY × UNIQUENESS FACTORIZATION"
    )
    print("=" * 110)

    print(args)

    # ========================================================
    # DATA
    # ========================================================

    train_bundle = GraphBundle(
        "train"
    )

    val_bundle = GraphBundle(
        "val",
        edge_mean=
            train_bundle.edge_mean,
        edge_std=
            train_bundle.edge_std,
    )

    attach_factor_targets(
        train_bundle
    )

    attach_factor_targets(
        val_bundle
    )

    train_ids = np.arange(
        train_bundle.num_graphs,
        dtype=np.int64,
    )

    val_ids = np.arange(
        val_bundle.num_graphs,
        dtype=np.int64,
    )

    if args.max_train_graphs is not None:

        train_ids = train_ids[
            :
            args.max_train_graphs
        ]

    if args.max_val_graphs is not None:

        val_ids = val_ids[
            :
            args.max_val_graphs
        ]

    train_dataset = (
        FactorizedGraphDataset(
            train_bundle,
            train_ids,
        )
    )

    val_dataset = (
        FactorizedGraphDataset(
            val_bundle,
            val_ids,
        )
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=
            args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=
            collate_graphs_v2,
        pin_memory=
            torch.cuda.is_available(),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=
            args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=
            collate_graphs_v2,
        pin_memory=
            torch.cuda.is_available(),
    )

    # ========================================================
    # CLASS / SAMPLE WEIGHTS
    # ========================================================

    card_weights_np, card_counts = (
        sqrt_inverse_class_weights(
            train_bundle.cardinality_bucket_exact,
            4,
        )
    )

    unique_weights_np, unique_counts = (
        sqrt_inverse_class_weights(
            train_bundle.uniqueness_class,
            2,
        )
    )

    edge_weights_np, edge_counts = (
        sqrt_inverse_class_weights(
            train_bundle.edge_target,
            3,
        )
    )

    print()
    print(
        "Cardinality bucket counts:",
        card_counts
    )

    print(
        "Cardinality weights:",
        card_weights_np
    )

    print()
    print(
        "Uniqueness counts "
        "[unique, redundant]:",
        unique_counts
    )

    print(
        "Uniqueness weights:",
        unique_weights_np
    )

    print()
    print(
        "Edge counts [0,1,2+]:",
        edge_counts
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

    print()
    print(
        "Device:",
        device
    )

    model = InstanceRelationEncoderV2(
        hidden_dim=
            args.hidden_dim,

        num_layers=
            args.num_layers,

        dropout=
            args.dropout,

        edge_input_dim=
            train_bundle.edge_features.shape[1],
    ).to(
        device
    )

    card_weights = torch.tensor(
        card_weights_np,
        dtype=torch.float32,
        device=device,
    )

    unique_weights = torch.tensor(
        unique_weights_np,
        dtype=torch.float32,
        device=device,
    )

    edge_weights = torch.tensor(
        edge_weights_np,
        dtype=torch.float32,
        device=device,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=
            args.weight_decay,
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        )
    )

    # ========================================================
    # INITIAL BASELINE
    # ========================================================

    print()
    print("=" * 110)
    print(
        "INITIAL BASELINE-LIKE MODEL"
    )
    print("=" * 110)

    initial_metrics, initial_pred = (
        evaluate(
            model,
            val_loader,
            device,
        )
    )

    for k, v in (
        initial_metrics.items()
    ):

        print(
            f"{k:32s}: {v}"
        )

    best_structural = float(
        initial_metrics[
            "safe_mae"
        ]
    )

    best_count = float(
        initial_metrics[
            "gt_mae"
        ]
    )

    best_structural_epoch = 0
    best_count_epoch = 0

    structural_path = (
        OUT_ROOT
        /
        "best_structural.pt"
    )

    count_path = (
        OUT_ROOT
        /
        "best_count.pt"
    )

    save_checkpoint(
        structural_path,
        0,
        model,
        optimizer,
        args,
        train_bundle,
        initial_metrics,
    )

    save_checkpoint(
        count_path,
        0,
        model,
        optimizer,
        args,
        train_bundle,
        initial_metrics,
    )

    initial_pred.to_csv(
        OUT_ROOT
        /
        "epoch0_val_predictions.csv",
        index=False,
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
            card_weights,
            unique_weights,
            edge_weights,
            args,
        )

        val_metrics, val_pred = (
            evaluate(
                model,
                val_loader,
                device,
            )
        )

        scheduler.step(
            val_metrics[
                "gt_mae"
            ]
        )

        row = {
            "epoch":
                epoch,

            "lr":
                optimizer.param_groups[
                    0
                ][
                    "lr"
                ],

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
                in val_metrics.items()
            },
        }

        history.append(
            row
        )

        print()
        print(
            f"[Epoch {epoch:03d}] "
            f"loss={train_losses['total']:.4f} "
            f"union={train_losses['union']:.4f} "
            f"| "
            f"safeMAE={val_metrics['safe_mae']:.4f} "
            f"GT_MAE={val_metrics['gt_mae']:.4f} "
            f"recovery={val_metrics['oracle_headroom_recovery']:.3f} "
            f"sign={val_metrics['nonzero_delta_sign_accuracy']:.3f} "
            f"cardMAE={val_metrics['merged_cardinality_mae']:.3f} "
            f"edgeF1={val_metrics['edge_macro_f1']:.3f}"
        )

        improved = False

        # ----------------------------------------------------
        # Best structural checkpoint
        # ----------------------------------------------------

        if (
            val_metrics[
                "safe_mae"
            ]
            <
            best_structural
        ):

            best_structural = (
                val_metrics[
                    "safe_mae"
                ]
            )

            best_structural_epoch = (
                epoch
            )

            save_checkpoint(
                structural_path,
                epoch,
                model,
                optimizer,
                args,
                train_bundle,
                val_metrics,
            )

            val_pred.to_csv(
                OUT_ROOT
                /
                "best_structural_val_predictions.csv",
                index=False,
            )

            print(
                "  -> NEW BEST STRUCTURAL"
            )

            improved = True

        # ----------------------------------------------------
        # Best final-count checkpoint
        # ----------------------------------------------------

        if (
            val_metrics[
                "gt_mae"
            ]
            <
            best_count
        ):

            best_count = (
                val_metrics[
                    "gt_mae"
                ]
            )

            best_count_epoch = (
                epoch
            )

            save_checkpoint(
                count_path,
                epoch,
                model,
                optimizer,
                args,
                train_bundle,
                val_metrics,
            )

            val_pred.to_csv(
                OUT_ROOT
                /
                "best_count_val_predictions.csv",
                index=False,
            )

            print(
                "  -> NEW BEST COUNT"
            )

            improved = True

        if improved:

            patience_count = 0

        else:

            patience_count += 1

        pd.DataFrame(
            history
        ).to_csv(
            OUT_ROOT
            /
            "history.csv",
            index=False,
        )

        if (
            patience_count
            >=
            args.patience
        ):

            print()
            print(
                "Early stopping."
            )

            break

    # ========================================================
    # EVALUATE BOTH CHECKPOINTS
    # ========================================================

    final = {}

    for name, path in [
        (
            "best_structural",
            structural_path,
        ),
        (
            "best_count",
            count_path,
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
            OUT_ROOT
            /
            f"{name}_final_predictions.csv",
            index=False,
        )

    with open(
        OUT_ROOT
        /
        "final_metrics.json",
        "w",
    ) as f:

        json.dump(
            {
                "best_structural_epoch":
                    best_structural_epoch,

                "best_count_epoch":
                    best_count_epoch,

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
    print(
        "FINAL V2 RESULTS"
    )
    print("=" * 110)

    for name, result in (
        final.items()
    ):

        print()
        print(
            name.upper(),
            "epoch=",
            result[
                "epoch"
            ]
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
