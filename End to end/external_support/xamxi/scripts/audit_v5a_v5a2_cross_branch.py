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

from train_instance_relation_encoder_v5a import (
    InstanceRelationEncoderV5A,
)

from train_instance_relation_encoder_v5a2 import (
    InstanceRelationEncoderV5A2,
)


OUT = ROOT / "outputs/v5a_v5a2_cross_branch"
OUT.mkdir(parents=True, exist_ok=True)

CKPT_A = (
    ROOT
    / "outputs/instance_relation_encoder_v5a/best_count.pt"
)

CKPT_A2 = (
    ROOT
    / "outputs/instance_relation_encoder_v5a2/best_count.pt"
)


# ============================================================
# DATA — TRAIN stats, VAL evaluation only
# ============================================================

train = GraphBundle("train")

val = GraphBundle(
    "val",
    edge_mean=train.edge_mean,
    edge_std=train.edge_std,
)

attach_targets(val)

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


device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


def load_model(cls, ckpt_path):

    ckpt = torch.load(
        ckpt_path,
        map_location="cpu",
        weights_only=False,
    )

    args = ckpt.get("args", {})

    model = cls(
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
    ).to(device)

    model.load_state_dict(
        ckpt["model_state_dict"],
        strict=True,
    )

    model.eval()

    return model, ckpt


model_a, ckpt_a = load_model(
    InstanceRelationEncoderV5A,
    CKPT_A,
)

model_a2, ckpt_a2 = load_model(
    InstanceRelationEncoderV5A2,
    CKPT_A2,
)


print("=" * 110)
print("V5-A × V5-A2 CROSS-BRANCH DIAGNOSTIC — VAL ONLY")
print("=" * 110)
print("V5-A epoch :", ckpt_a["epoch"])
print("V5-A2 epoch:", ckpt_a2["epoch"])
print("Device     :", device)
print("TEST split is NOT accessed.")


rows = []


@torch.no_grad()
def main():

    for batch in loader:

        batch = move_batch(
            batch,
            device,
        )

        out_a = model_a(
            batch["hs"],
            batch["edge_features"],
            batch["edge_index"],
        )

        out_a2 = model_a2(
            batch["hs"],
            batch["edge_features"],
            batch["edge_index"],
        )

        p_a = out_a["action_prob"]
        p_a2 = out_a2["action_prob"]

        # ----------------------------------------------------
        # Native models
        # ----------------------------------------------------

        contrib_a = out_a[
            "contribution"
        ]

        contrib_a2 = out_a2[
            "contribution"
        ]

        # ----------------------------------------------------
        # HYBRID 1
        #
        # Keep V5-A action probabilities and REDUCE magnitude.
        # Replace ONLY EXPAND magnitude by V5-A2.
        # ----------------------------------------------------

        contrib_a_action_a2_expand = (
            1.0
            -
            p_a[:, 0]
            *
            out_a["reduce_mag"]
            +
            p_a[:, 2]
            *
            out_a2["expand_mag"]
        ).clamp_min(0.0)

        # ----------------------------------------------------
        # HYBRID 2
        #
        # V5-A action probabilities,
        # both magnitudes from V5-A2.
        # ----------------------------------------------------

        contrib_a_action_a2_allmag = (
            1.0
            -
            p_a[:, 0]
            *
            out_a2["reduce_mag"]
            +
            p_a[:, 2]
            *
            out_a2["expand_mag"]
        ).clamp_min(0.0)

        # ----------------------------------------------------
        # Reverse control
        #
        # V5-A2 actions but V5-A magnitudes.
        # ----------------------------------------------------

        contrib_a2_action_a_mag = (
            1.0
            -
            p_a2[:, 0]
            *
            out_a["reduce_mag"]
            +
            p_a2[:, 2]
            *
            out_a["expand_mag"]
        ).clamp_min(0.0)

        variants = {
            "v5a":
                contrib_a,

            "v5a2":
                contrib_a2,

            "A_action_A2_expandmag":
                contrib_a_action_a2_expand,

            "A_action_A2_allmag":
                contrib_a_action_a2_allmag,

            "A2_action_A_mag":
                contrib_a2_action_a_mag,
        }

        n_graphs = len(
            batch["file_names"]
        )

        counts = {}

        for name, contribution in variants.items():

            counts[name] = graph_sum(
                contribution,
                batch["batch_index"],
                n_graphs,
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

        true_delta = (
            safe
            -
            baseline
        )

        for j in range(n_graphs):

            td = float(
                true_delta[j].cpu()
            )

            if td > 0.5:
                case = "EXPAND_TARGET"

            elif td < -0.5:
                case = "REDUCE_TARGET"

            else:
                case = "KEEP_TARGET"

            row = {
                "file_name":
                    batch["file_names"][j],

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
            }

            for name in variants:

                pred = float(
                    counts[name][j]
                    .cpu()
                )

                row[name] = pred

                row[
                    name + "_delta"
                ] = (
                    pred
                    -
                    row["baseline"]
                )

            rows.append(row)


main()

df = pd.DataFrame(rows)

df.to_csv(
    OUT / "cross_branch_predictions.csv",
    index=False,
)


variants = [
    "v5a",
    "v5a2",
    "A_action_A2_expandmag",
    "A_action_A2_allmag",
    "A2_action_A_mag",
]


def summarize(g, name):

    gt = g["gt"].to_numpy(float)
    safe = g["safe"].to_numpy(float)

    pred = g[name].to_numpy(float)

    td = g[
        "true_delta"
    ].to_numpy(float)

    pdlt = g[
        name + "_delta"
    ].to_numpy(float)

    nz = np.abs(td) > 0.5

    if nz.any():
        sign = (
            np.sign(pdlt[nz])
            ==
            np.sign(td[nz])
        ).mean()
    else:
        sign = np.nan

    return {
        "mae":
            np.abs(pred - gt).mean(),

        "rmse":
            np.sqrt(
                np.mean(
                    (pred - gt) ** 2
                )
            ),

        "safe_mae":
            np.abs(pred - safe).mean(),

        "delta_mean":
            pdlt.mean(),

        "sign_acc":
            sign,
    }


print()
print("=" * 110)
print("GLOBAL")
print("=" * 110)

for name in variants:

    m = summarize(
        df,
        name,
    )

    print(
        f"{name:24s} "
        f"GT_MAE={m['mae']:.6f} "
        f"RMSE={m['rmse']:.6f} "
        f"SAFE_MAE={m['safe_mae']:.6f} "
        f"DELTA={m['delta_mean']:+.6f} "
        f"SIGN={100*m['sign_acc']:.3f}%"
    )


for case in [
    "KEEP_TARGET",
    "EXPAND_TARGET",
    "REDUCE_TARGET",
]:

    g = df[
        df["case"] == case
    ]

    print()
    print("=" * 110)
    print(case, "N=", len(g))
    print("=" * 110)

    print(
        "True delta mean:",
        f"{g['true_delta'].mean():+.6f}"
    )

    for name in variants:

        m = summarize(
            g,
            name,
        )

        print(
            f"{name:24s} "
            f"GT_MAE={m['mae']:.6f} "
            f"SAFE_MAE={m['safe_mae']:.6f} "
            f"DELTA={m['delta_mean']:+.6f} "
            f"SIGN={100*m['sign_acc']:.3f}%"
        )


print()
print("=" * 110)
print("INTERPRETATION KEY")
print("=" * 110)
print(
    "If A_action_A2_expandmag beats both native A and A2, "
    "then action/magnitude decoupling is directly supported."
)

print(
    "If it does not, the remaining problem is not merely "
    "branch interference and richer representation becomes the stronger next step."
)

print()
print("CROSS-BRANCH DIAGNOSTIC: COMPLETE")
