#!/usr/bin/env python3

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader


ROOT = Path(".").resolve()

SCRIPT_DIR = ROOT / "scripts"
sys.path.insert(
    0,
    str(SCRIPT_DIR),
)


# ============================================================
# FROZEN V4 IMPLEMENTATION
# ============================================================

import train_instance_relation_encoder_v3 as v3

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

# Reuse EXACT checkpoint manifest / hashes from
# official FSC147 V4 evaluator.
from evaluate_frozen_v4_official_test import (
    CHECKPOINTS,
    MANIFEST,
    EXPECTED_MANIFEST_SHA,
    sha256,
)


OUT = (
    ROOT /
    "outputs/final_test_v4_absent111"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


STANDARD_SUP = (
    ROOT /
    "generated/fsc147_instance_set_supervision"
)

STANDARD_FEATURE = (
    ROOT /
    "outputs/fsc147_instance_reasoning_features"
)


ABSENT_SUP = (
    ROOT /
    "generated/fsc147_instance_set_supervision_absent111"
)

ABSENT_FEATURE = (
    ROOT /
    "outputs/fsc147_instance_reasoning_features_absent111"
)


ABSENT_BASE = (
    ABSENT_SUP /
    "val"
)

GRAPH_IMAGES = (
    ABSENT_BASE /
    "relation_graph_images.csv"
)

PAIRS = (
    ROOT /
    "generated/fsc147_presence_v4/"
    "verified_absent_hard_111.csv"
)


# ============================================================
# ROOT PATCHING
#
# Important:
# some loader helpers may have been imported from another
# training module. Changing only v3.SUP_ROOT is therefore
# not guaranteed to change the globals of those functions.
#
# We patch the globals of the actual function objects used.
# ============================================================

def patch_loader_roots(
    sup_root,
    feature_root,
):

    sup_root = Path(
        sup_root
    )

    feature_root = Path(
        feature_root
    )

    globals_list = [
        GraphBundle.__init__.__globals__,
        attach_targets.__globals__,
    ]

    # GraphBundle usually calls load_hs_embeddings.
    gb_globals = (
        GraphBundle
        .__init__
        .__globals__
    )

    load_hs = gb_globals.get(
        "load_hs_embeddings"
    )

    if callable(load_hs):
        globals_list.append(
            load_hs.__globals__
        )

    # Deduplicate global dictionaries by identity.
    unique = []

    seen = set()

    for g in globals_list:

        ident = id(g)

        if ident in seen:
            continue

        seen.add(ident)
        unique.append(g)

    touched_sup = 0
    touched_feature = 0

    for g in unique:

        if "SUP_ROOT" in g:

            g["SUP_ROOT"] = (
                sup_root
            )

            touched_sup += 1

        if "FEATURE_ROOT" in g:

            g["FEATURE_ROOT"] = (
                feature_root
            )

            touched_feature += 1

    if touched_sup == 0:
        raise RuntimeError(
            "Could not patch any SUP_ROOT"
        )

    print(
        "Patched SUP_ROOT globals    :",
        touched_sup,
    )

    print(
        "Patched FEATURE_ROOT globals:",
        touched_feature,
    )


# ============================================================
# METRICS FOR VERIFIED ABSENT TARGETS
#
# GT = 0 for every pair.
# ============================================================

def absent_metrics(
    prediction,
):

    x = np.asarray(
        prediction,
        dtype=np.float64,
    )

    if x.ndim != 1:
        raise RuntimeError(
            f"Expected 1-D prediction, got {x.shape}"
        )

    if not np.isfinite(x).all():
        raise RuntimeError(
            "Non-finite absent predictions"
        )

    return {
        "mean_false_count":
            float(
                x.mean()
            ),

        "median_false_count":
            float(
                np.median(x)
            ),

        "rmse":
            float(
                np.sqrt(
                    np.mean(
                        x ** 2
                    )
                )
            ),

        "total_false_count":
            float(
                x.sum()
            ),

        "zero_accuracy":
            float(
                np.mean(
                    np.isclose(
                        x,
                        0.0,
                        atol=1e-6,
                    )
                )
            ),

        "gt1_rate":
            float(
                np.mean(
                    x > 1.0
                )
            ),

        "gt5_rate":
            float(
                np.mean(
                    x > 5.0
                )
            ),

        "gt10_rate":
            float(
                np.mean(
                    x > 10.0
                )
            ),

        "max_false_count":
            float(
                x.max()
            ),
    }



# ============================================================
# ABSENT111 PREDICTION-ONLY EVALUATION
#
# This reproduces EXACTLY the prediction-producing prefix of
# frozen V4 evaluate():
#
#   model(...)
#       ->
#   output["contribution"]
#       ->
#   graph_sum(...)
#
# We intentionally omit auxiliary supervised-node metrics
# because absent111 has zero supervised contribution nodes.
#
# No label is fabricated and prediction is unchanged.
# ============================================================

@torch.no_grad()
def evaluate_absent_prediction_only(
    model,
    loader,
    device,
):

    model.eval()

    predictions = []
    safe_targets = []
    gt_counts = []
    baselines = []
    names = []

    for batch in loader:

        batch = v3.move_batch(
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

        # EXACT frozen V4 prediction rule.
        pred_count = v3.graph_sum(
            output[
                "contribution"
            ],
            batch[
                "batch_index"
            ],
            n_graphs,
        )

        predictions.append(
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

        baselines.append(
            batch[
                "baseline_count"
            ]
            .cpu()
            .numpy()
        )

        names.extend(
            batch[
                "file_names"
            ]
        )

    pred = np.concatenate(
        predictions
    )

    safe = np.concatenate(
        safe_targets
    )

    gt = np.concatenate(
        gt_counts
    )

    baseline = np.concatenate(
        baselines
    )

    if len(pred) != 111:
        raise RuntimeError(
            f"Expected 111 predictions, got {len(pred)}"
        )

    if not np.isfinite(pred).all():
        raise RuntimeError(
            "Non-finite V4 predictions"
        )

    if not np.allclose(
        gt,
        0.0,
        atol=0.0,
    ):
        raise RuntimeError(
            "Absent111 GT is not all zero"
        )

    metrics = {
        "gt_mae":
            float(
                np.abs(
                    pred - gt
                ).mean()
            ),

        "gt_rmse":
            float(
                np.sqrt(
                    np.mean(
                        (
                            pred - gt
                        )
                        ** 2
                    )
                )
            ),

        "baseline_mae":
            float(
                np.abs(
                    baseline - gt
                ).mean()
            ),

        "safe_mae":
            float(
                np.abs(
                    pred - safe
                ).mean()
            ),
    }

    pred_df = pd.DataFrame(
        {
            "file_name":
                names,

            "gt_count":
                gt,

            "baseline_count":
                baseline,

            "safe_target":
                safe,

            "prediction":
                pred,
        }
    )

    return (
        metrics,
        pred_df,
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 110)
    print(
        "POST-HOC ABSENT111 DIAGNOSTIC — "
        "FROZEN FULL V4"
    )
    print("=" * 110)

    print()
    print(
        "NO TRAINING / NO TUNING / "
        "NO THRESHOLD SELECTION"
    )

    print(
        "GT for all 111 verified absent pairs = 0"
    )

    # ========================================================
    # VERIFY FROZEN PROVENANCE
    # ========================================================

    print()
    print("=" * 110)
    print("VERIFY FROZEN V4 PROVENANCE")
    print("=" * 110)

    got_manifest = sha256(
        MANIFEST
    )

    if (
        got_manifest
        !=
        EXPECTED_MANIFEST_SHA
    ):
        raise RuntimeError(
            "Manifest SHA mismatch: "
            f"{got_manifest}"
        )

    print(
        "Manifest SHA: PASS"
    )

    for seed, info in (
        CHECKPOINTS.items()
    ):

        got = sha256(
            info["path"]
        )

        if got != info["sha"]:
            raise RuntimeError(
                f"Seed {seed} SHA mismatch: "
                f"{got}"
            )

        checkpoint = torch.load(
            info["path"],
            map_location="cpu",
            weights_only=False,
        )

        epoch = int(
            checkpoint["epoch"]
        )

        if epoch != info["epoch"]:
            raise RuntimeError(
                f"Seed {seed}: expected "
                f"epoch {info['epoch']}, "
                f"got {epoch}"
            )

        print(
            f"seed {seed:3d}: "
            "SHA/epoch PASS"
        )

    # ========================================================
    # LOAD ORIGINAL TRAIN
    #
    # ONLY PURPOSE:
    # recover EXACT frozen edge normalization statistics.
    # ========================================================

    print()
    print("=" * 110)
    print(
        "LOAD ORIGINAL TRAIN NORMALIZATION"
    )
    print("=" * 110)

    patch_loader_roots(
        STANDARD_SUP,
        STANDARD_FEATURE,
    )

    train = GraphBundle(
        "train"
    )

    print(
        "TRAIN graphs:",
        train.num_graphs,
    )

    print(
        "TRAIN nodes :",
        len(train.hs),
    )

    print(
        "TRAIN edges :",
        len(train.edge_features),
    )

    print(
        "Edge dim    :",
        train.edge_features.shape[1],
    )

    # ========================================================
    # LOAD ABSENT111
    # ========================================================

    print()
    print("=" * 110)
    print(
        "LOAD ABSENT111 WITH TRAIN NORMALIZATION"
    )
    print("=" * 110)

    patch_loader_roots(
        ABSENT_SUP,
        ABSENT_FEATURE,
    )

    absent = GraphBundle(
        "val",

        edge_mean=
            train.edge_mean,

        edge_std=
            train.edge_std,
    )

    attach_targets(
        absent
    )

    if absent.num_graphs != 111:
        raise RuntimeError(
            "Expected 111 absent graphs, "
            f"got {absent.num_graphs}"
        )

    if len(absent.hs) != 6940:
        raise RuntimeError(
            "Expected 6940 absent nodes, "
            f"got {len(absent.hs)}"
        )

    if len(absent.edge_features) != 10651:
        raise RuntimeError(
            "Expected 10651 absent edges, "
            f"got {len(absent.edge_features)}"
        )

    if (
        absent.edge_features.shape[1]
        !=
        7
    ):
        raise RuntimeError(
            "Expected 7-D edges, got "
            f"{absent.edge_features.shape}"
        )

    print(
        "Absent graphs:",
        absent.num_graphs,
    )

    print(
        "Absent nodes :",
        len(absent.hs),
    )

    print(
        "Absent edges :",
        len(absent.edge_features),
    )

    print(
        "Edge dim     :",
        absent.edge_features.shape[1],
    )

    print(
        "Edge mean source: ORIGINAL TRAIN"
    )

    print(
        "Edge std source : ORIGINAL TRAIN"
    )

    # ========================================================
    # LOADER
    # ========================================================

    graph_ids = np.arange(
        absent.num_graphs,
        dtype=np.int64,
    )

    loader = DataLoader(
        GraphDatasetV3(
            absent,
            graph_ids,
        ),

        batch_size=8,

        shuffle=False,

        num_workers=0,

        collate_fn=
            collate_v3,
    )

    # Smoke one batch before checkpoints.
    first_batch = next(
        iter(loader)
    )

    print()
    print(
        "Loader batch keys:",
        sorted(
            first_batch.keys()
        ),
    )

    # ========================================================
    # GRAPH / PAIR IDENTITY TABLE
    # ========================================================

    graph_info = pd.read_csv(
        GRAPH_IMAGES
    )

    if len(graph_info) != 111:
        raise RuntimeError(
            "relation_graph_images.csv "
            f"has {len(graph_info)} rows"
        )

    if "graph_id" not in graph_info:
        raise RuntimeError(
            "graph_id missing from relation_graph_images.csv"
        )

    graph_info = (
        graph_info
        .sort_values(
            "graph_id"
        )
        .reset_index(
            drop=True
        )
    )

    expected_ids = np.arange(
        111,
        dtype=np.int64,
    )

    if not np.array_equal(
        graph_info[
            "graph_id"
        ].to_numpy(
            dtype=np.int64
        ),
        expected_ids,
    ):
        raise RuntimeError(
            "Graph IDs are not exactly 0..110"
        )

    pair_meta = pd.read_csv(
        PAIRS
    )

    if len(pair_meta) != 111:
        raise RuntimeError(
            f"Expected 111 verified pairs, "
            f"got {len(pair_meta)}"
        )

    identity = graph_info.merge(
        pair_meta,

        on=[
            "file_name",
            "query",
        ],

        how="left",

        validate="one_to_one",

        suffixes=(
            "",
            "_pair",
        ),
    )

    if (
        "pair_id" not in identity
        or
        identity[
            "pair_id"
        ].isna().any()
    ):
        raise RuntimeError(
            "Failed to map all 111 graphs "
            "to verified pair_id"
        )

    if (
        identity[
            [
                "file_name",
                "query",
            ]
        ]
        .drop_duplicates()
        .shape[0]
        !=
        111
    ):
        raise RuntimeError(
            "Pair identity is not unique"
        )

    # ========================================================
    # DEVICE
    # ========================================================

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else
        "cpu"
    )

    print()
    print(
        "Device:",
        device,
    )

    # ========================================================
    # FROZEN SEEDS
    # ========================================================

    prediction_table = (
        identity[
            [
                c
                for c in [
                    "graph_id",
                    "pair_id",
                    "file_name",
                    "source_class",
                    "query",
                    "presence_label",
                    "count_target",
                    "pair_type",
                ]
                if c in identity.columns
            ]
        ]
        .copy()
    )

    rows = []

    baseline_ref = None

    for seed, info in (
        CHECKPOINTS.items()
    ):

        print()
        print("=" * 110)
        print(
            f"FROZEN V4 SEED {seed}"
        )
        print("=" * 110)

        checkpoint = torch.load(
            info["path"],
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
                    absent
                    .edge_features
                    .shape[1],
            )
            .to(device)
        )

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ],
            strict=True,
        )

        model.eval()

        # ----------------------------------------------------
        # Use exact frozen V4 evaluate() path.
        # ----------------------------------------------------

        metrics, pred_df = (
            evaluate_absent_prediction_only(
                model,
                loader,
                device,
            )
        )

        if len(pred_df) != 111:
            raise RuntimeError(
                f"Seed {seed}: expected 111 "
                f"predictions, got {len(pred_df)}"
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

        gt = (
            pred_df[
                "gt_count"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        if not np.isfinite(
            pred
        ).all():
            raise RuntimeError(
                f"Seed {seed}: non-finite prediction"
            )

        if not np.allclose(
            gt,
            0.0,
            atol=0.0,
        ):
            raise RuntimeError(
                f"Seed {seed}: absent GT is not all zero"
            )

        # Native baseline must equal retained node total
        # per graph from THIS SAME extraction run.
        graph_baseline = (
            graph_info[
                "baseline_count"
            ]
            .to_numpy(
                dtype=np.float64
            )
            if
            "baseline_count"
            in graph_info.columns
            else
            graph_info[
                "num_nodes"
            ]
            .to_numpy(
                dtype=np.float64
            )
        )

        if not np.allclose(
            baseline,
            graph_baseline,
            atol=1e-6,
        ):
            diff = np.max(
                np.abs(
                    baseline
                    -
                    graph_baseline
                )
            )

            raise RuntimeError(
                "Baseline/graph mismatch: "
                f"max diff={diff}"
            )

        if baseline_ref is None:

            baseline_ref = (
                baseline.copy()
            )

            prediction_table[
                "gt_count"
            ] = 0.0

            prediction_table[
                "baseline_count"
            ] = baseline_ref

        else:

            if not np.allclose(
                baseline,
                baseline_ref,
                atol=1e-6,
            ):
                raise RuntimeError(
                    "Baseline changed across seeds"
                )

        prediction_table[
            f"v4_seed{seed}"
        ] = pred

        m = absent_metrics(
            pred
        )

        base_m = absent_metrics(
            baseline
        )

        reduction = (
            base_m[
                "mean_false_count"
            ]
            -
            m[
                "mean_false_count"
            ]
        )

        relative = (
            100.0
            *
            reduction
            /
            base_m[
                "mean_false_count"
            ]
        )

        row = {
            "seed":
                int(seed),

            **m,

            "mfc_reduction_vs_baseline":
                float(
                    reduction
                ),

            "relative_mfc_reduction_percent":
                float(
                    relative
                ),

            "native_evaluate_gt_mae":
                float(
                    metrics[
                        "gt_mae"
                    ]
                ),

            "checkpoint_epoch":
                int(
                    checkpoint[
                        "epoch"
                    ]
                ),
        }

        rows.append(
            row
        )

        print(
            "MFC      :",
            f"{m['mean_false_count']:.6f}",
        )

        print(
            "Median   :",
            f"{m['median_false_count']:.6f}",
        )

        print(
            "RMSE     :",
            f"{m['rmse']:.6f}",
        )

        print(
            "Δ MFC    :",
            f"{reduction:+.6f}",
        )

        print(
            "Reduction:",
            f"{relative:+.3f}%",
        )

    # ========================================================
    # SUMMARY
    # ========================================================

    per_seed = pd.DataFrame(
        rows
    )

    base_metrics = absent_metrics(
        baseline_ref
    )

    seed_cols = [
        f"v4_seed{s}"
        for s in CHECKPOINTS
    ]

    prediction_table[
        "v4_seed_mean"
    ] = (
        prediction_table[
            seed_cols
        ]
        .mean(
            axis=1
        )
    )

    mean_pred_metrics = absent_metrics(
        prediction_table[
            "v4_seed_mean"
        ].to_numpy(
            dtype=np.float64
        )
    )

    mean_seed_mfc = float(
        per_seed[
            "mean_false_count"
        ].mean()
    )

    std_seed_mfc = float(
        per_seed[
            "mean_false_count"
        ].std(
            ddof=1
        )
    )

    mean_seed_rmse = float(
        per_seed[
            "rmse"
        ].mean()
    )

    std_seed_rmse = float(
        per_seed[
            "rmse"
        ].std(
            ddof=1
        )
    )

    mean_reduction = (
        base_metrics[
            "mean_false_count"
        ]
        -
        mean_seed_mfc
    )

    relative_mean_reduction = (
        100.0
        *
        mean_reduction
        /
        base_metrics[
            "mean_false_count"
        ]
    )

    print()
    print("=" * 110)
    print("ABSENT111 POST-HOC FROZEN V4 SUMMARY")
    print("=" * 110)

    print(
        "Native CountGD++ MFC :",
        f"{base_metrics['mean_false_count']:.6f}",
    )

    print(
        "Native median        :",
        f"{base_metrics['median_false_count']:.6f}",
    )

    print(
        "Native RMSE          :",
        f"{base_metrics['rmse']:.6f}",
    )

    print()

    print(
        per_seed.to_string(
            index=False,
            float_format=
                lambda x: f"{x:.6f}",
        )
    )

    print()

    print(
        "V4 seed MFC mean ± std : "
        f"{mean_seed_mfc:.6f} ± "
        f"{std_seed_mfc:.6f}"
    )

    print(
        "V4 seed RMSE mean ± std: "
        f"{mean_seed_rmse:.6f} ± "
        f"{std_seed_rmse:.6f}"
    )

    print(
        "Mean MFC reduction      : "
        f"{mean_reduction:+.6f}"
    )

    print(
        "Relative MFC reduction  : "
        f"{relative_mean_reduction:+.3f}%"
    )

    print()
    print(
        "4-seed prediction mean MFC:",
        f"{mean_pred_metrics['mean_false_count']:.6f}",
    )

    # ========================================================
    # SAVE
    # ========================================================

    predictions_path = (
        OUT /
        "posthoc_absent111_predictions.csv"
    )

    seeds_path = (
        OUT /
        "posthoc_absent111_per_seed.csv"
    )

    summary_path = (
        OUT /
        "posthoc_absent111_summary.json"
    )

    prediction_table.to_csv(
        predictions_path,
        index=False,
    )

    per_seed.to_csv(
        seeds_path,
        index=False,
    )

    summary = {
        "protocol":
            "posthoc_verified_absent111_frozen_v4_diagnostic",

        "official_fsc147_test_claim":
            False,

        "posthoc_methodology":
            True,

        "no_training_on_absent111":
            True,

        "no_tuning_on_absent111":
            True,

        "no_threshold_selection_on_absent111":
            True,

        "verified_absent_pairs":
            111,

        "physical_images":
            96,

        "nodes":
            6940,

        "edges":
            10651,

        "edge_dim":
            7,

        "target_exemplars":
            0,

        "gt_count_all_zero":
            True,

        "edge_normalization_source":
            "original_fsc147_train",

        "checkpoint_source":
            "frozen_full_v4",

        "baseline":
            base_metrics,

        "per_seed":
            rows,

        "v4_seed_mfc_mean":
            mean_seed_mfc,

        "v4_seed_mfc_std_sample":
            std_seed_mfc,

        "v4_seed_rmse_mean":
            mean_seed_rmse,

        "v4_seed_rmse_std_sample":
            std_seed_rmse,

        "mfc_reduction_vs_native":
            float(
                mean_reduction
            ),

        "relative_mfc_reduction_percent":
            float(
                relative_mean_reduction
            ),

        "four_seed_prediction_mean":
            mean_pred_metrics,
    }

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print()
    print("=" * 110)
    print("SAVED")
    print("=" * 110)

    print(
        predictions_path
    )

    print(
        seeds_path
    )

    print(
        summary_path
    )

    print()
    print(
        "POST-HOC ABSENT111 FROZEN V4: COMPLETE"
    )


if __name__ == "__main__":
    main()
