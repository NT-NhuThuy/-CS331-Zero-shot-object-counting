#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

OUT = (
    ROOT /
    "outputs/posthoc_unified_1301"
)

OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# FROZEN INPUTS
# ============================================================

META_PATH = (
    ROOT /
    "generated/fsc147_presence_v4/test_pairs_1301.csv"
)

V4_PRESENT_PATH = (
    ROOT /
    "outputs/final_test_v4/"
    "official_test_predictions.csv"
)

V4_ABSENT_PATH = (
    ROOT /
    "outputs/final_test_v4_absent111/"
    "posthoc_absent111_predictions.csv"
)


SEEDS = [
    42,
    13,
    101,
    202,
]


# ============================================================
# HELPERS
# ============================================================

def require(
    cond,
    msg,
):

    if not cond:
        raise RuntimeError(msg)


def pick_col(
    df,
    candidates,
    label,
):

    for c in candidates:

        if c in df.columns:
            return c

    raise RuntimeError(
        f"Could not find {label}. "
        f"Candidates={candidates}; "
        f"columns={list(df.columns)}"
    )


def norm_query(x):

    return (
        str(x)
        .strip()
        .casefold()
    )


def add_pair_key(
    df,
):

    require(
        "file_name" in df.columns,
        "file_name missing"
    )

    require(
        "query" in df.columns,
        "query missing"
    )

    df = df.copy()

    df["file_name"] = (
        df["file_name"]
        .astype(str)
    )

    df["query"] = (
        df["query"]
        .astype(str)
    )

    df["_pair_key"] = (
        df["file_name"]
        +
        "\x1f"
        +
        df["query"].map(
            norm_query
        )
    )

    return df


# ============================================================
# LOCATE FROZEN PRESENCE PREDICTION FILE
#
# Do not guess a directory.
# Accept only a CSV containing BOTH frozen gate outputs
# and exactly 1301 rows.
# ============================================================

def find_presence_prediction():

    candidates = []

    for p in ROOT.rglob(
        "official_test_predictions.csv"
    ):

        try:
            df = pd.read_csv(p)

        except Exception:
            continue

        required = {
            "presence_prediction_fusion_v2",
            "presence_prediction_clip",
        }

        if not required.issubset(
            df.columns
        ):
            continue

        if len(df) != 1301:
            continue

        candidates.append(
            (
                p,
                df,
            )
        )

    if len(candidates) != 1:

        print()
        print(
            "Presence prediction candidates:"
        )

        for p, df in candidates:

            print(
                p,
                "rows=",
                len(df),
                "cols=",
                list(df.columns),
            )

        raise RuntimeError(
            "Expected exactly one frozen "
            "1301-row presence prediction file; "
            f"found {len(candidates)}"
        )

    return candidates[0]


# ============================================================
# COUNT METRICS
# ============================================================

def metrics(
    df,
    pred_col,
):

    gt = (
        df["gt_count"]
        .to_numpy(
            dtype=np.float64
        )
    )

    pred = (
        df[pred_col]
        .to_numpy(
            dtype=np.float64
        )
    )

    require(
        np.isfinite(pred).all(),
        f"Non-finite predictions: {pred_col}"
    )

    present = (
        df["presence_label"]
        .to_numpy(
            dtype=np.int64
        )
        ==
        1
    )

    absent = ~present

    p_gt = gt[present]
    p_pred = pred[present]

    a_pred = pred[absent]

    p_err = (
        p_pred
        -
        p_gt
    )

    all_err = (
        pred
        -
        gt
    )

    return {
        "present_mae":
            float(
                np.abs(
                    p_err
                ).mean()
            ),

        "present_rmse":
            float(
                np.sqrt(
                    np.mean(
                        p_err ** 2
                    )
                )
            ),

        "present_signed_error":
            float(
                p_err.mean()
            ),

        "absent_mfc":
            float(
                a_pred.mean()
            ),

        "absent_median_false_count":
            float(
                np.median(
                    a_pred
                )
            ),

        "absent_rmse":
            float(
                np.sqrt(
                    np.mean(
                        a_pred ** 2
                    )
                )
            ),

        "absent_zero_accuracy":
            float(
                np.mean(
                    np.isclose(
                        a_pred,
                        0.0,
                        atol=1e-6,
                    )
                )
            ),

        "absent_gt1_rate":
            float(
                np.mean(
                    a_pred > 1.0
                )
            ),

        "absent_gt5_rate":
            float(
                np.mean(
                    a_pred > 5.0
                )
            ),

        "absent_gt10_rate":
            float(
                np.mean(
                    a_pred > 10.0
                )
            ),

        "overall_pair_mae":
            float(
                np.abs(
                    all_err
                ).mean()
            ),

        "overall_pair_rmse":
            float(
                np.sqrt(
                    np.mean(
                        all_err ** 2
                    )
                )
            ),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 120)
    print(
        "POST-HOC UNIFIED 1301-PAIR SYSTEM DIAGNOSTIC"
    )
    print("=" * 120)

    print(
        "This is NOT an official homogeneous "
        "FSC147 benchmark result."
    )

    print(
        "1190 present official TEST queries + "
        "111 verified hard-absent queries."
    )

    print(
        "NO TRAINING / NO TUNING / "
        "NO THRESHOLD SELECTION."
    )

    # ========================================================
    # META
    # ========================================================

    meta = pd.read_csv(
        META_PATH
    )

    require(
        len(meta) == 1301,
        f"Expected 1301 metadata rows, got {len(meta)}"
    )

    presence_col = pick_col(
        meta,
        [
            "presence_label",
            "gt_presence",
        ],
        "presence label",
    )

    if presence_col != "presence_label":

        meta = meta.rename(
            columns={
                presence_col:
                    "presence_label"
            }
        )

    meta[
        "presence_label"
    ] = (
        meta[
            "presence_label"
        ]
        .astype(int)
    )

    require(
        set(
            meta[
                "presence_label"
            ].unique()
        )
        ==
        {0, 1},
        "presence labels must be {0,1}"
    )

    meta = add_pair_key(
        meta
    )

    meta["_original_row"] = np.arange(
        len(meta),
        dtype=np.int64,
    )

    present_meta = (
        meta[
            meta[
                "presence_label"
            ]
            ==
            1
        ]
        .copy()
    )

    absent_meta = (
        meta[
            meta[
                "presence_label"
            ]
            ==
            0
        ]
        .copy()
    )

    require(
        len(present_meta) == 1190,
        f"Expected 1190 present, got {len(present_meta)}"
    )

    require(
        len(absent_meta) == 111,
        f"Expected 111 absent, got {len(absent_meta)}"
    )

    require(
        present_meta[
            "file_name"
        ].nunique()
        ==
        1190,
        "Present file_name is not unique"
    )

    require(
        absent_meta[
            "_pair_key"
        ].nunique()
        ==
        111,
        "Absent pair identity is not unique"
    )

    print()
    print("Metadata contract: PASS")
    print(
        "Present:",
        len(present_meta)
    )
    print(
        "Absent :",
        len(absent_meta)
    )

    # ========================================================
    # PRESENT COUNT BRANCH
    # ========================================================

    vp = pd.read_csv(
        V4_PRESENT_PATH
    )

    expected_vp = {
        "file_name",
        "gt_count",
        "baseline_count",
        "v4_seed42",
        "v4_seed13",
        "v4_seed101",
        "v4_seed202",
    }

    require(
        expected_vp.issubset(
            vp.columns
        ),
        "Official V4 present columns mismatch: "
        f"{list(vp.columns)}"
    )

    require(
        len(vp) == 1190,
        f"Expected 1190 present V4 rows, got {len(vp)}"
    )

    vp["file_name"] = (
        vp["file_name"]
        .astype(str)
    )

    require(
        vp["file_name"].nunique()
        ==
        1190,
        "Present V4 file_name is not unique"
    )

    keep = [
        "file_name",
        "gt_count",
        "baseline_count",
    ] + [
        f"v4_seed{s}"
        for s in SEEDS
    ]

    p = present_meta.merge(
        vp[keep],

        on="file_name",

        how="left",

        validate="one_to_one",
    )

    require(
        p[
            "baseline_count"
        ].notna().all(),
        "Missing present V4 rows"
    )

    # ========================================================
    # ABSENT COUNT BRANCH
    # ========================================================

    va = pd.read_csv(
        V4_ABSENT_PATH
    )

    va = add_pair_key(
        va
    )

    expected_va = {
        "gt_count",
        "baseline_count",
        "v4_seed42",
        "v4_seed13",
        "v4_seed101",
        "v4_seed202",
    }

    require(
        expected_va.issubset(
            va.columns
        ),
        "Absent V4 columns mismatch: "
        f"{list(va.columns)}"
    )

    require(
        len(va) == 111,
        f"Expected 111 absent V4 rows, got {len(va)}"
    )

    require(
        va["_pair_key"].nunique()
        ==
        111,
        "Absent V4 pair identity is not unique"
    )

    keep = [
        "_pair_key",
        "gt_count",
        "baseline_count",
    ] + [
        f"v4_seed{s}"
        for s in SEEDS
    ]

    a = absent_meta.merge(
        va[keep],

        on="_pair_key",

        how="left",

        validate="one_to_one",
    )

    require(
        a[
            "baseline_count"
        ].notna().all(),
        "Missing absent V4 rows"
    )

    require(
        np.allclose(
            a[
                "gt_count"
            ].to_numpy(
                dtype=float
            ),
            0.0,
            atol=0.0,
        ),
        "Absent GT count is not all zero"
    )

    # ========================================================
    # UNIFY COUNT BRANCHES
    # ========================================================

    unified = pd.concat(
        [
            p,
            a,
        ],
        ignore_index=True,
        sort=False,
    )

    unified = (
        unified
        .sort_values(
            "_original_row"
        )
        .reset_index(
            drop=True
        )
    )

    require(
        len(unified) == 1301,
        "Unified count table is not 1301 rows"
    )

    # ========================================================
    # PRESENCE PREDICTIONS
    # ========================================================

    presence_path, pres = (
        find_presence_prediction()
    )

    print()
    print(
        "Frozen presence prediction file:"
    )

    print(
        presence_path
    )

    fusion_col = (
        "presence_prediction_fusion_v2"
    )

    clip_col = (
        "presence_prediction_clip"
    )

    # Prefer pair_id if available.
    if (
        "pair_id" in unified.columns
        and
        "pair_id" in pres.columns
    ):

        require(
            pres["pair_id"].nunique()
            ==
            1301,
            "Presence pair_id is not unique"
        )

        presence_keep = [
            "pair_id",
            fusion_col,
            clip_col,
        ]

        # Preserve probability/score columns when present.
        for c in pres.columns:

            if (
                c not in presence_keep
                and
                (
                    "fusion" in c.lower()
                    or
                    "clip" in c.lower()
                )
            ):
                presence_keep.append(c)

        presence_keep = list(
            dict.fromkeys(
                presence_keep
            )
        )

        unified = unified.merge(
            pres[
                presence_keep
            ],

            on="pair_id",

            how="left",

            validate="one_to_one",
        )

    else:

        require(
            {
                "file_name",
                "query",
            }.issubset(
                pres.columns
            ),
            "Presence predictions have neither "
            "pair_id nor (file_name, query)"
        )

        pres = add_pair_key(
            pres
        )

        require(
            pres["_pair_key"].nunique()
            ==
            1301,
            "Presence pair keys are not unique"
        )

        presence_keep = [
            "_pair_key",
            fusion_col,
            clip_col,
        ]

        for c in pres.columns:

            if (
                c not in presence_keep
                and
                (
                    "fusion" in c.lower()
                    or
                    "clip" in c.lower()
                )
            ):
                presence_keep.append(c)

        presence_keep = list(
            dict.fromkeys(
                presence_keep
            )
        )

        unified = unified.merge(
            pres[
                presence_keep
            ],

            on="_pair_key",

            how="left",

            validate="one_to_one",
        )

    for c in [
        fusion_col,
        clip_col,
    ]:

        require(
            unified[c].notna().all(),
            f"Missing presence values: {c}"
        )

        unified[c] = (
            unified[c]
            .astype(int)
        )

        require(
            set(
                unified[c].unique()
            )
            .issubset(
                {0, 1}
            ),
            f"{c} is not binary"
        )

    # ========================================================
    # PRESENCE-ONLY DIAGNOSTIC
    # ========================================================

    y = (
        unified[
            "presence_label"
        ]
        .to_numpy(
            dtype=int
        )
    )

    present_mask = (
        y == 1
    )

    absent_mask = (
        y == 0
    )

    print()
    print("=" * 120)
    print("PRESENCE GATE CHECK")
    print("=" * 120)

    for name, c in [
        (
            "Fusion V2",
            fusion_col,
        ),
        (
            "CLIP reference",
            clip_col,
        ),
    ]:

        pred = (
            unified[c]
            .to_numpy(
                dtype=int
            )
        )

        present_recall = float(
            pred[
                present_mask
            ].mean()
        )

        absent_rejection = float(
            (
                pred[
                    absent_mask
                ]
                ==
                0
            ).mean()
        )

        print(
            f"{name:16s} | "
            f"present recall="
            f"{100*present_recall:7.3f}% | "
            f"hard-absent rejection="
            f"{100*absent_rejection:7.3f}%"
        )

    # ========================================================
    # BUILD SYSTEM PREDICTIONS
    # ========================================================

    unified[
        "pred_countgdpp"
    ] = (
        unified[
            "baseline_count"
        ]
        .astype(float)
    )

    unified[
        "pred_fusion_countgdpp"
    ] = np.where(
        unified[
            fusion_col
        ]
        .to_numpy()
        ==
        1,

        unified[
            "pred_countgdpp"
        ]
        .to_numpy(),

        0.0,
    )

    unified[
        "pred_clip_countgdpp"
    ] = np.where(
        unified[
            clip_col
        ]
        .to_numpy()
        ==
        1,

        unified[
            "pred_countgdpp"
        ]
        .to_numpy(),

        0.0,
    )

    for seed in SEEDS:

        base = (
            f"v4_seed{seed}"
        )

        full = (
            f"pred_v4_seed{seed}"
        )

        fusion = (
            f"pred_fusion_v4_seed{seed}"
        )

        clip = (
            f"pred_clip_v4_seed{seed}"
        )

        unified[full] = (
            unified[base]
            .astype(float)
        )

        unified[fusion] = np.where(
            unified[
                fusion_col
            ]
            .to_numpy()
            ==
            1,

            unified[full]
            .to_numpy(),

            0.0,
        )

        unified[clip] = np.where(
            unified[
                clip_col
            ]
            .to_numpy()
            ==
            1,

            unified[full]
            .to_numpy(),

            0.0,
        )

    # ========================================================
    # METRICS
    # ========================================================

    rows = []

    deterministic = [
        (
            "CountGD++",
            "pred_countgdpp",
        ),
        (
            "Fusion V2 + CountGD++",
            "pred_fusion_countgdpp",
        ),
        (
            "CLIP + CountGD++",
            "pred_clip_countgdpp",
        ),
    ]

    for method, col in deterministic:

        rows.append(
            {
                "method":
                    method,

                "seed":
                    "deterministic",

                **metrics(
                    unified,
                    col,
                ),
            }
        )

    for seed in SEEDS:

        configs = [
            (
                "Full V4",
                f"pred_v4_seed{seed}",
            ),
            (
                "Fusion V2 + Full V4",
                f"pred_fusion_v4_seed{seed}",
            ),
            (
                "CLIP + Full V4",
                f"pred_clip_v4_seed{seed}",
            ),
        ]

        for method, col in configs:

            rows.append(
                {
                    "method":
                        method,

                    "seed":
                        str(seed),

                    **metrics(
                        unified,
                        col,
                    ),
                }
            )

    per_seed = pd.DataFrame(
        rows
    )

    # ========================================================
    # MEAN ± STD ACROSS FOUR FROZEN V4 SEEDS
    # ========================================================

    metric_cols = [
        c
        for c in per_seed.columns
        if c not in {
            "method",
            "seed",
        }
    ]

    summary_rows = []

    for method in [
        "CountGD++",
        "Fusion V2 + CountGD++",
        "CLIP + CountGD++",
    ]:

        row = (
            per_seed[
                per_seed[
                    "method"
                ]
                ==
                method
            ]
            .iloc[0]
        )

        out = {
            "method":
                method,

            "num_seeds":
                1,
        }

        for c in metric_cols:

            out[
                f"{c}_mean"
            ] = float(
                row[c]
            )

            out[
                f"{c}_std"
            ] = 0.0

        summary_rows.append(
            out
        )

    for method in [
        "Full V4",
        "Fusion V2 + Full V4",
        "CLIP + Full V4",
    ]:

        g = (
            per_seed[
                per_seed[
                    "method"
                ]
                ==
                method
            ]
        )

        require(
            len(g) == 4,
            f"{method}: expected four seeds"
        )

        out = {
            "method":
                method,

            "num_seeds":
                4,
        }

        for c in metric_cols:

            x = (
                g[c]
                .to_numpy(
                    dtype=float
                )
            )

            out[
                f"{c}_mean"
            ] = float(
                x.mean()
            )

            out[
                f"{c}_std"
            ] = float(
                x.std(
                    ddof=1
                )
            )

        summary_rows.append(
            out
        )

    summary = pd.DataFrame(
        summary_rows
    )

    # ========================================================
    # PRINT PAPER-FRIENDLY TABLE
    # ========================================================

    compact = summary[
        [
            "method",
            "present_mae_mean",
            "present_mae_std",
            "present_rmse_mean",
            "absent_mfc_mean",
            "absent_mfc_std",
            "absent_zero_accuracy_mean",
            "absent_gt10_rate_mean",
            "overall_pair_mae_mean",
            "overall_pair_rmse_mean",
        ]
    ].copy()

    compact[
        "absent_zero_accuracy_mean"
    ] *= 100.0

    compact[
        "absent_gt10_rate_mean"
    ] *= 100.0

    compact = compact.rename(
        columns={
            "present_mae_mean":
                "Present_MAE",

            "present_mae_std":
                "Present_MAE_std",

            "present_rmse_mean":
                "Present_RMSE",

            "absent_mfc_mean":
                "Absent_MFC",

            "absent_mfc_std":
                "Absent_MFC_std",

            "absent_zero_accuracy_mean":
                "Absent_ZeroAcc_pct",

            "absent_gt10_rate_mean":
                "Absent_gt10_pct",

            "overall_pair_mae_mean":
                "Overall1301_MAE",

            "overall_pair_rmse_mean":
                "Overall1301_RMSE",
        }
    )

    print()
    print("=" * 120)
    print(
        "UNIFIED 1301 SYSTEM DIAGNOSTIC"
    )
    print("=" * 120)

    print(
        compact.to_string(
            index=False,
            float_format=
                lambda x: f"{x:.6f}",
        )
    )

    print()
    print(
        "NOTE: Overall1301 metrics are descriptive "
        "mixture metrics only; they depend on the "
        "1190/111 composition and are NOT a standard "
        "FSC147 benchmark score."
    )

    # ========================================================
    # SAVE
    # ========================================================

    unified_path = (
        OUT /
        "unified_1301_predictions.csv"
    )

    per_seed_path = (
        OUT /
        "unified_1301_per_seed_metrics.csv"
    )

    summary_path = (
        OUT /
        "unified_1301_method_summary.csv"
    )

    compact_path = (
        OUT /
        "unified_1301_paper_table.csv"
    )

    protocol_path = (
        OUT /
        "unified_1301_protocol.json"
    )

    unified.to_csv(
        unified_path,
        index=False,
    )

    per_seed.to_csv(
        per_seed_path,
        index=False,
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    compact.to_csv(
        compact_path,
        index=False,
    )

    protocol = {
        "name":
            "posthoc_unified_1301_system_diagnostic",

        "official_benchmark":
            False,

        "headline_fsc147_result":
            False,

        "present_pairs":
            1190,

        "verified_hard_absent_pairs":
            111,

        "total_pairs":
            1301,

        "present_protocol":
            "official FSC147 TEST source-class query "
            "with standard visual exemplars",

        "absent_protocol":
            "manually verified absent target query "
            "with zero target visual exemplars",

        "countgd_threshold":
            0.23,

        "full_v4_seeds":
            SEEDS,

        "full_v4_frozen":
            True,

        "presence_fusion_v2_frozen":
            True,

        "clip_reference_frozen":
            True,

        "no_training_on_1301":
            True,

        "no_threshold_selection_on_1301":
            True,

        "presence_prediction_file":
            str(
                presence_path
            ),

        "present_count_file":
            str(
                V4_PRESENT_PATH
            ),

        "absent_count_file":
            str(
                V4_ABSENT_PATH
            ),

        "interpretation":
            (
                "System-level post-hoc diagnostic used "
                "to separate semantic presence errors "
                "from structural instance-resolution "
                "errors. Overall 1301 metrics are "
                "descriptive and must not replace the "
                "official FSC147 TEST table."
            ),
    }

    protocol_path.write_text(
        json.dumps(
            protocol,
            indent=2,
        )
    )

    print()
    print("=" * 120)
    print("SAVED")
    print("=" * 120)

    for pth in [
        unified_path,
        per_seed_path,
        summary_path,
        compact_path,
        protocol_path,
    ]:

        print(pth)

    print()
    print(
        "POST-HOC UNIFIED 1301: COMPLETE"
    )


if __name__ == "__main__":
    main()
