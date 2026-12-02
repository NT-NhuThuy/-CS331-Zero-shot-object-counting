#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


ROOT = Path(".").resolve()

SCRIPTS = ROOT / "scripts"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(
        0,
        str(SCRIPTS),
    )


from train_instance_relation_encoder_v3 import (
    GraphBundle,
    attach_targets,
    GraphDatasetV3,
    collate_v3,
)

from train_instance_relation_encoder_v4 import (
    InstanceRelationEncoderV4,
    evaluate,
)


OUT = (
    ROOT /
    "outputs/final_test_v4"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


MANIFEST = (
    ROOT /
    "generated/final_method_manifest.txt"
)


EXPECTED_MANIFEST_SHA = (
    "567aff25862267ae4b8f9940a809a873"
    "5bc8843d2145d4f01c5e339288f3626c"
)


CHECKPOINTS = {
    42: {
        "path":
            ROOT /
            "outputs/instance_relation_encoder_v4/"
            "best_count.pt",

        "sha":
            "310343ac678e6cc421749b4165c4a3253"
            "f047dd109795605dbd27b8212d98507",

        "epoch":
            10,
    },

    13: {
        "path":
            ROOT /
            "outputs/instance_relation_encoder_v4_seed13/"
            "best_count.pt",

        "sha":
            "6474e9ae91c5cc0bae70715ca9ec21b3"
            "e0dbd27ec63e6ab9d4253c89ab3a929e",

        "epoch":
            14,
    },

    101: {
        "path":
            ROOT /
            "outputs/instance_relation_encoder_v4_seed101/"
            "best_count.pt",

        "sha":
            "33ae179d8d48fd39de857ba7df6daab17"
            "b1ef151ccb947da7153ce807c2ba9d7",

        "epoch":
            11,
    },

    202: {
        "path":
            ROOT /
            "outputs/instance_relation_encoder_v4_seed202/"
            "best_count.pt",

        "sha":
            "7bc70bce34a6b3e5e16d5d30716f181f"
            "2851699122a10b9326b6bd02d27f4c82",

        "epoch":
            16,
    },
}


def sha256(path):

    h = hashlib.sha256()

    with open(
        path,
        "rb",
    ) as f:

        for block in iter(
            lambda:
                f.read(
                    1 << 20
                ),
            b"",
        ):
            h.update(
                block
            )

    return h.hexdigest()


def metric(
    gt,
    pred,
):

    gt = np.asarray(
        gt,
        dtype=np.float64,
    )

    pred = np.asarray(
        pred,
        dtype=np.float64,
    )

    err = (
        pred
        -
        gt
    )

    return {
        "mae":
            float(
                np.abs(
                    err
                ).mean()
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


def main():

    print(
        "=" * 110
    )

    print(
        "OFFICIAL FSC147 TEST — "
        "FROZEN FULL V4"
    )

    print(
        "=" * 110
    )

    # ========================================================
    # PROVENANCE
    # ========================================================

    got = sha256(
        MANIFEST
    )

    if (
        got
        !=
        EXPECTED_MANIFEST_SHA
    ):
        raise RuntimeError(
            "Manifest SHA mismatch: "
            f"{got}"
        )

    print(
        "Manifest SHA: PASS"
    )

    for seed, info in (
        CHECKPOINTS.items()
    ):

        got = sha256(
            info[
                "path"
            ]
        )

        if (
            got
            !=
            info["sha"]
        ):
            raise RuntimeError(
                f"Seed {seed} "
                f"checkpoint SHA mismatch: "
                f"{got}"
            )

        ckpt = torch.load(
            info[
                "path"
            ],
            map_location="cpu",
            weights_only=False,
        )

        epoch = int(
            ckpt[
                "epoch"
            ]
        )

        if (
            epoch
            !=
            info["epoch"]
        ):
            raise RuntimeError(
                f"Seed {seed}: "
                f"expected epoch "
                f"{info['epoch']}, "
                f"got {epoch}"
            )

        print(
            f"seed {seed:3d}: "
            "checkpoint SHA/epoch PASS"
        )

    # ========================================================
    # EXACT FROZEN DATA CONTRACT
    #
    # TRAIN is loaded ONLY to recover the same edge
    # normalization statistics used for VAL.
    # ========================================================

    print()
    print(
        "=" * 110
    )
    print(
        "LOAD EXACT V4 DATA CONTRACT"
    )
    print(
        "=" * 110
    )

    train = GraphBundle(
        "train"
    )

    test = GraphBundle(
        "test",

        edge_mean=
            train.edge_mean,

        edge_std=
            train.edge_std,
    )

    attach_targets(
        test
    )

    test_ids = np.arange(
        test.num_graphs,
        dtype=np.int64,
    )

    if (
        test.num_graphs
        !=
        1190
    ):
        raise RuntimeError(
            f"Expected 1190 TEST graphs, "
            f"got {test.num_graphs}"
        )

    print(
        "TEST graphs:",
        test.num_graphs,
    )

    print(
        "TEST nodes:",
        len(
            test.hs
        ),
    )

    print(
        "TEST edges:",
        len(
            test.edge_features
        ),
    )

    print(
        "edge dim:",
        test.edge_features.shape[
            1
        ],
    )

    print(
        "edge mean source: TRAIN"
    )

    print(
        "edge std source : TRAIN"
    )

    loader = DataLoader(
        GraphDatasetV3(
            test,
            test_ids,
        ),

        batch_size=8,

        shuffle=False,

        num_workers=0,

        collate_fn=
            collate_v3,
    )

    # ========================================================
    # DEVICE
    # ========================================================

    device = torch.device(
        "cuda"
        if
        torch.cuda.is_available()
        else
        "cpu"
    )

    print(
        "Device:",
        device,
    )

    # ========================================================
    # FOUR FROZEN CHECKPOINTS
    # ========================================================

    rows = []

    all_predictions = None

    baseline_ref = None

    gt_ref = None

    for seed, info in (
        CHECKPOINTS.items()
    ):

        print()
        print(
            "=" * 110
        )

        print(
            f"SEED {seed}"
        )

        print(
            "=" * 110
        )

        checkpoint = torch.load(
            info[
                "path"
            ],
            map_location="cpu",
            weights_only=False,
        )

        args = checkpoint.get(
            "args",
            {},
        )

        hidden_dim = int(
            args.get(
                "hidden_dim",
                128,
            )
        )

        num_layers = int(
            args.get(
                "num_layers",
                2,
            )
        )

        model = (
            InstanceRelationEncoderV4(
                hidden_dim=
                    hidden_dim,

                num_layers=
                    num_layers,

                edge_input_dim=
                    test.edge_features.shape[
                        1
                    ],
            )
            .to(
                device
            )
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        metrics, pred_df = (
            evaluate(
                model,
                loader,
                device,
            )
        )

        gt = (
            pred_df[
                "gt_count"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        pred = (
            pred_df[
                "prediction"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        baseline = (
            pred_df[
                "baseline_count"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        # Independent recomputation of official count metrics.
        official = metric(
            gt,
            pred,
        )

        baseline_metrics = metric(
            gt,
            baseline,
        )

        # Sanity check against native evaluate().
        if not np.isclose(
            official[
                "mae"
            ],
            metrics[
                "gt_mae"
            ],
            atol=1e-6,
        ):
            raise RuntimeError(
                f"seed {seed}: "
                "MAE mismatch between "
                "official recomputation "
                "and V4 evaluate()"
            )

        if not np.isclose(
            official[
                "rmse"
            ],
            metrics[
                "gt_rmse"
            ],
            atol=1e-6,
        ):
            raise RuntimeError(
                f"seed {seed}: "
                "RMSE mismatch between "
                "official recomputation "
                "and V4 evaluate()"
            )

        if baseline_ref is None:

            baseline_ref = (
                baseline.copy()
            )

            gt_ref = (
                gt.copy()
            )

            all_predictions = (
                pred_df[
                    [
                        "file_name",
                        "gt_count",
                        "baseline_count",
                    ]
                ]
                .copy()
            )

        else:

            if not np.array_equal(
                gt_ref,
                gt,
            ):
                raise RuntimeError(
                    "GT ordering changed "
                    "across seeds"
                )

            if not np.array_equal(
                baseline_ref,
                baseline,
            ):
                raise RuntimeError(
                    "Baseline ordering changed "
                    "across seeds"
                )

        all_predictions[
            f"v4_seed{seed}"
        ] = pred

        row = {
            "seed":
                int(seed),

            "epoch":
                int(
                    checkpoint[
                        "epoch"
                    ]
                ),

            "mae":
                official[
                    "mae"
                ],

            "rmse":
                official[
                    "rmse"
                ],

            "signed_error":
                official[
                    "signed_error"
                ],
        }

        rows.append(
            row
        )

        print(
            f"epoch        : "
            f"{row['epoch']}"
        )

        print(
            f"MAE          : "
            f"{row['mae']:.6f}"
        )

        print(
            f"RMSE         : "
            f"{row['rmse']:.6f}"
        )

        print(
            f"signed error : "
            f"{row['signed_error']:.6f}"
        )

        del model

        if (
            device.type
            ==
            "cuda"
        ):
            torch.cuda.empty_cache()

    # ========================================================
    # FINAL AGGREGATION
    # ========================================================

    result = pd.DataFrame(
        rows
    )

    baseline_metrics = metric(
        gt_ref,
        baseline_ref,
    )

    mae_mean = float(
        result[
            "mae"
        ].mean()
    )

    # sample std to match frozen VAL reporting
    mae_std = float(
        result[
            "mae"
        ].std(
            ddof=1
        )
    )

    rmse_mean = float(
        result[
            "rmse"
        ].mean()
    )

    rmse_std = float(
        result[
            "rmse"
        ].std(
            ddof=1
        )
    )

    delta = (
        baseline_metrics[
            "mae"
        ]
        -
        mae_mean
    )

    relative = (
        100.0
        *
        delta
        /
        baseline_metrics[
            "mae"
        ]
    )

    print()
    print(
        "=" * 110
    )

    print(
        "OFFICIAL TEST FINAL"
    )

    print(
        "=" * 110
    )

    print(
        f"CountGD++ baseline MAE : "
        f"{baseline_metrics['mae']:.6f}"
    )

    print(
        f"CountGD++ baseline RMSE: "
        f"{baseline_metrics['rmse']:.6f}"
    )

    print(
        f"CountGD++ signed error : "
        f"{baseline_metrics['signed_error']:.6f}"
    )

    print()

    print(
        result.to_string(
            index=False,
            float_format=
                lambda x:
                    f"{x:.6f}",
        )
    )

    print()

    print(
        "Full V4 MAE  mean ± std: "
        f"{mae_mean:.6f} ± "
        f"{mae_std:.6f}"
    )

    print(
        "Full V4 RMSE mean ± std: "
        f"{rmse_mean:.6f} ± "
        f"{rmse_std:.6f}"
    )

    print(
        "Δ MAE vs baseline      : "
        f"{delta:+.6f}"
    )

    print(
        "Relative improvement   : "
        f"{relative:+.3f}%"
    )

    # ========================================================
    # SAVE
    # ========================================================

    result.to_csv(
        OUT /
        "official_test_per_seed.csv",
        index=False,
    )

    all_predictions.to_csv(
        OUT /
        "official_test_predictions.csv",
        index=False,
    )

    summary = {
        "protocol":
            "official_fsc147_test_frozen_v4",

        "test_images":
            1190,

        "checkpoint_selection":
            "frozen_best_count_on_val",

        "seeds":
            [
                42,
                13,
                101,
                202,
            ],

        "baseline":
            baseline_metrics,

        "v4_mae_mean":
            mae_mean,

        "v4_mae_std_sample":
            mae_std,

        "v4_rmse_mean":
            rmse_mean,

        "v4_rmse_std_sample":
            rmse_std,

        "mae_improvement_absolute":
            delta,

        "mae_improvement_relative_pct":
            relative,

        "test_used_for_model_selection":
            False,

        "semantic_verifier":
            "excluded",

        "edge_normalization":
            "train_statistics_only",
    }

    with open(
        OUT /
        "official_test_summary.json",
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print()
    print(
        "Saved:",
        OUT /
        "official_test_per_seed.csv",
    )

    print(
        "Saved:",
        OUT /
        "official_test_predictions.csv",
    )

    print(
        "Saved:",
        OUT /
        "official_test_summary.json",
    )


if __name__ == "__main__":
    main()
