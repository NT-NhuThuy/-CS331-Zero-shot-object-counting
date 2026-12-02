#!/usr/bin/env python3

import os
import json
import argparse
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd


ROOT = (
    "generated/fsc147_instance_set_supervision_absent111"
)


# ============================================================
# MEMBERSHIP
# ============================================================

def membership_for_node(
    node_id,
    offsets,
    flat_members,
):

    a = int(
        offsets[
            node_id
        ]
    )

    b = int(
        offsets[
            node_id + 1
        ]
    )

    return flat_members[
        a:b
    ]


# ============================================================
# PAIRWISE GEOMETRY
# ============================================================

def build_geometry(
    g,
):

    x0 = (
        g["x0"]
        .to_numpy(
            np.float32
        )
    )

    y0 = (
        g["y0"]
        .to_numpy(
            np.float32
        )
    )

    x1 = (
        g["x1"]
        .to_numpy(
            np.float32
        )
    )

    y1 = (
        g["y1"]
        .to_numpy(
            np.float32
        )
    )

    w = np.maximum(
        x1 - x0,
        1e-6,
    )

    h = np.maximum(
        y1 - y0,
        1e-6,
    )

    area = (
        w * h
    )

    cx = (
        x0 + x1
    ) / 2.0

    cy = (
        y0 + y1
    ) / 2.0

    diag = np.sqrt(
        w * w
        +
        h * h
    )

    # --------------------------------------------------------
    # Intersection
    # --------------------------------------------------------

    ix0 = np.maximum(
        x0[:, None],
        x0[None, :],
    )

    iy0 = np.maximum(
        y0[:, None],
        y0[None, :],
    )

    ix1 = np.minimum(
        x1[:, None],
        x1[None, :],
    )

    iy1 = np.minimum(
        y1[:, None],
        y1[None, :],
    )

    iw = np.maximum(
        0.0,
        ix1 - ix0,
    )

    ih = np.maximum(
        0.0,
        iy1 - iy0,
    )

    inter = (
        iw * ih
    )

    union = (
        area[:, None]
        +
        area[None, :]
        -
        inter
    )

    iou = (
        inter
        /
        np.maximum(
            union,
            1e-8,
        )
    )

    # --------------------------------------------------------
    # Intersection / smaller box
    # --------------------------------------------------------

    min_area = np.minimum(
        area[:, None],
        area[None, :],
    )

    iom = (
        inter
        /
        np.maximum(
            min_area,
            1e-8,
        )
    )

    # --------------------------------------------------------
    # Center distance
    # --------------------------------------------------------

    dx = (
        cx[:, None]
        -
        cx[None, :]
    )

    dy = (
        cy[:, None]
        -
        cy[None, :]
    )

    center_dist = np.sqrt(
        dx * dx
        +
        dy * dy
    )

    max_diag = np.maximum(
        diag[:, None],
        diag[None, :],
    )

    center_dist_norm = (
        center_dist
        /
        np.maximum(
            max_diag,
            1e-6,
        )
    )

    # --------------------------------------------------------
    # Scale relations
    # --------------------------------------------------------

    log_area = np.log(
        np.maximum(
            area,
            1e-8,
        )
    )

    log_w = np.log(
        np.maximum(
            w,
            1e-8,
        )
    )

    log_h = np.log(
        np.maximum(
            h,
            1e-8,
        )
    )

    abs_log_area_ratio = np.abs(
        log_area[:, None]
        -
        log_area[None, :]
    )

    abs_log_w_ratio = np.abs(
        log_w[:, None]
        -
        log_w[None, :]
    )

    abs_log_h_ratio = np.abs(
        log_h[:, None]
        -
        log_h[None, :]
    )

    # --------------------------------------------------------
    # Center containment
    # --------------------------------------------------------

    j_inside_i = (
        (cx[None, :] >= x0[:, None])
        &
        (cx[None, :] <= x1[:, None])
        &
        (cy[None, :] >= y0[:, None])
        &
        (cy[None, :] <= y1[:, None])
    )

    np.fill_diagonal(
        j_inside_i,
        False,
    )

    containment_count = (
        j_inside_i.astype(
            np.int8
        )
        +
        j_inside_i.T.astype(
            np.int8
        )
    )

    return {
        "iou":
            iou,

        "intersection_over_min":
            iom,

        "center_distance_norm":
            center_dist_norm,

        "abs_log_area_ratio":
            abs_log_area_ratio,

        "abs_log_w_ratio":
            abs_log_w_ratio,

        "abs_log_h_ratio":
            abs_log_h_ratio,

        "containment_count":
            containment_count,
    }


EDGE_FEATURE_NAMES = [
    "iou",
    "intersection_over_min",
    "center_distance_norm",
    "abs_log_area_ratio",
    "abs_log_w_ratio",
    "abs_log_h_ratio",
    "containment_count",
]


# ============================================================
# SHARED INSTANCE COUNT
# ============================================================

def shared_count(
    a,
    b,
):

    if (
        len(a) == 0
        or
        len(b) == 0
    ):
        return 0

    # Membership arrays are small.
    return int(
        np.intersect1d(
            a,
            b,
            assume_unique=True,
        ).size
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "val", "test"],
    )

    args = parser.parse_args()

    split = args.split

    base = (
        Path(ROOT)
        /
        split
    )

    nodes_path = (
        base
        /
        "nodes.csv"
    )

    membership_path = (
        base
        /
        "node_membership_csr.npz"
    )

    images_path = (
        base
        /
        "images.csv"
    )

    out_path = (
        base
        /
        "relation_graph_iou_gt0.npz"
    )

    image_targets_path = (
        base
        /
        "relation_graph_images.csv"
    )

    summary_path = (
        base
        /
        "relation_graph_summary.json"
    )

    feature_names_path = (
        base
        /
        "relation_edge_feature_names.csv"
    )

    # ========================================================
    # LOAD
    # ========================================================

    nodes = pd.read_csv(
        nodes_path
    )

    images = pd.read_csv(
        images_path
    )

    membership = np.load(
        membership_path
    )

    offsets = membership[
        "offsets"
    ]

    flat_members = membership[
        "gt_members"
    ]

    if (
        len(offsets)
        !=
        len(nodes) + 1
    ):

        raise RuntimeError(
            "Membership/node mismatch."
        )

    print("=" * 110)
    print(
        f"BUILD INSTANCE RELATION GRAPH — "
        f"{split.upper()}"
    )
    print("=" * 110)

    print(
        "Nodes:",
        len(nodes)
    )

    print(
        "Images:",
        nodes[
            "file_name"
        ].nunique()
    )

    # ========================================================
    # OUTPUT ARRAYS
    # ========================================================

    edge_src = []
    edge_dst = []

    edge_features = []

    edge_shared_count = []
    edge_shared_any = []

    edge_supervised = []
    edge_graph_id = []

    node_graph_id = np.full(
        len(nodes),
        -1,
        dtype=np.int32,
    )

    graph_rows = []

    label_counter = Counter()
    shared_counter = Counter()

    total_edges = 0
    supervised_edges = 0
    ignored_uncertain_edges = 0

    groups = list(
        nodes.groupby(
            [
                "file_name",
                "query",
            ],
            sort=False,
        )
    )

    image_lookup = (
        images
        .set_index(
            [
                "file_name",
                "query",
            ]
        )
    )

    # ========================================================
    # GRAPH LOOP
    # ========================================================

    for graph_id, (
        (
            file_name,
            query_group,
        ),
        g,
    ) in enumerate(
        groups
    ):

        g = g.reset_index(
            drop=True
        )

        global_ids = (
            g[
                "global_node_id"
            ]
            .to_numpy(
                np.int64
            )
        )

        node_graph_id[
            global_ids
        ] = graph_id

        n = len(g)

        graph_key = (
            file_name,
            query_group,
        )

        if graph_key not in (
            image_lookup.index
        ):
            raise RuntimeError(
                "Missing image-query target: "
                f"{graph_key}"
            )

        image_info = (
            image_lookup.loc[
                graph_key
            ]
        )

        point_card = (
            g[
                "point_cardinality"
            ]
            .to_numpy(
                np.int32
            )
        )

        uncertain_count = int(
            (
                point_card == 0
            ).sum()
        )

        covered_gt = int(
            image_info[
                "covered_gt_count"
            ]
        )

        baseline_count = int(
            n
        )

        # ----------------------------------------------------
        # SAFE STRUCTURAL TARGET
        #
        # Resolve target-bearing query overlap/cardinality,
        # but preserve zero-point uncertain queries at their
        # baseline contribution (+1 each).
        # ----------------------------------------------------

        structural_target = (
            covered_gt
            +
            uncertain_count
        )

        structural_delta = (
            structural_target
            -
            baseline_count
        )

        graph_rows.append(
            {
                "graph_id":
                    graph_id,

                "file_name":
                    file_name,

                "query":
                    str(
                        g.iloc[0][
                            "query"
                        ]
                    ),

                "num_nodes":
                    n,

                "gt_count":
                    int(
                        image_info[
                            "gt_count"
                        ]
                    ),

                "covered_gt_count":
                    covered_gt,

                "uncertain_nodes":
                    uncertain_count,

                "baseline_count":
                    baseline_count,

                "structural_target_keep_uncertain":
                    structural_target,

                "structural_delta_target":
                    structural_delta,

                "unreachable_gt_count":
                    int(
                        image_info[
                            "unreachable_gt_count"
                        ]
                    ),
            }
        )

        if n < 2:
            continue

        geom = build_geometry(
            g
        )

        # Exact graph rule selected from audit:
        #
        # IoU > 0
        candidate = (
            geom[
                "iou"
            ]
            >
            0.0
        )

        upper = np.triu(
            np.ones(
                (n, n),
                dtype=bool,
            ),
            k=1,
        )

        ii, jj = np.where(
            candidate
            &
            upper
        )

        # Per-image membership cache.
        memberships = []

        for node_id in global_ids:

            memberships.append(
                membership_for_node(
                    int(
                        node_id
                    ),
                    offsets,
                    flat_members,
                )
            )

        for i, j in zip(
            ii.tolist(),
            jj.tolist(),
        ):

            node_i = int(
                global_ids[i]
            )

            node_j = int(
                global_ids[j]
            )

            shared = (
                shared_count(
                    memberships[i],
                    memberships[j],
                )
            )

            # Clean point-derived relation supervision
            # requires BOTH endpoints to have >=1 GT point.
            supervised = (
                point_card[i] >= 1
                and
                point_card[j] >= 1
            )

            feat = [
                float(
                    geom[name][
                        i,
                        j
                    ]
                )
                for name
                in EDGE_FEATURE_NAMES
            ]

            edge_src.append(
                node_i
            )

            edge_dst.append(
                node_j
            )

            edge_features.append(
                feat
            )

            edge_shared_count.append(
                shared
            )

            edge_shared_any.append(
                int(
                    shared > 0
                )
            )

            edge_supervised.append(
                int(
                    supervised
                )
            )

            edge_graph_id.append(
                graph_id
            )

            total_edges += 1

            if supervised:

                supervised_edges += 1

                label_counter[
                    "positive"
                    if shared > 0
                    else "negative"
                ] += 1

                if shared == 0:

                    shared_key = "0"

                elif shared == 1:

                    shared_key = "1"

                else:

                    shared_key = "2+"

                shared_counter[
                    shared_key
                ] += 1

            else:

                ignored_uncertain_edges += 1

        if (
            (graph_id + 1)
            %
            500
            ==
            0
            or
            graph_id + 1
            ==
            len(groups)
        ):

            print(
                f"  images "
                f"{graph_id + 1}/"
                f"{len(groups)}"
                f" | edges="
                f"{total_edges}"
            )

    # ========================================================
    # VALIDATION
    # ========================================================

    if np.any(
        node_graph_id < 0
    ):

        raise RuntimeError(
            "Some nodes have no graph id."
        )

    edge_index = np.asarray(
        [
            edge_src,
            edge_dst,
        ],
        dtype=np.int64,
    )

    edge_features = np.asarray(
        edge_features,
        dtype=np.float32,
    )

    edge_shared_count = np.asarray(
        edge_shared_count,
        dtype=np.int32,
    )

    edge_shared_any = np.asarray(
        edge_shared_any,
        dtype=np.int8,
    )

    edge_supervised = np.asarray(
        edge_supervised,
        dtype=np.int8,
    )

    edge_graph_id = np.asarray(
        edge_graph_id,
        dtype=np.int32,
    )

    # Every positive relation from previous builder
    # should be represented by the IoU>0 graph.
    positive_total = int(
        (
            (
                edge_shared_any
                ==
                1
            )
            &
            (
                edge_supervised
                ==
                1
            )
        ).sum()
    )

    expected_positive = len(
        pd.read_csv(
            base /
            "positive_shared_instance_edges.csv"
        )
    )

    if (
        positive_total
        !=
        expected_positive
    ):

        raise RuntimeError(
            f"Positive edge mismatch: "
            f"{positive_total} vs "
            f"{expected_positive}"
        )

    # ========================================================
    # SAVE
    # ========================================================

    np.savez_compressed(
        out_path,

        edge_index=
            edge_index,

        edge_features=
            edge_features,

        edge_shared_count=
            edge_shared_count,

        edge_shared_any=
            edge_shared_any,

        edge_supervised=
            edge_supervised,

        edge_graph_id=
            edge_graph_id,

        node_graph_id=
            node_graph_id,
    )

    graph_df = pd.DataFrame(
        graph_rows
    )

    graph_df.to_csv(
        image_targets_path,
        index=False,
    )

    pd.DataFrame(
        {
            "index":
                np.arange(
                    len(
                        EDGE_FEATURE_NAMES
                    )
                ),

            "feature":
                EDGE_FEATURE_NAMES,
        }
    ).to_csv(
        feature_names_path,
        index=False,
    )

    # ========================================================
    # STRUCTURAL TARGET STATS
    # ========================================================

    delta = (
        graph_df[
            "structural_delta_target"
        ]
    )

    delta_sign = {
        "negative":
            int(
                (
                    delta < 0
                ).sum()
            ),

        "zero":
            int(
                (
                    delta == 0
                ).sum()
            ),

        "positive":
            int(
                (
                    delta > 0
                ).sum()
            ),
    }

    supervised_positive = int(
        label_counter[
            "positive"
        ]
    )

    supervised_negative = int(
        label_counter[
            "negative"
        ]
    )

    relation_positive_rate = (
        supervised_positive
        /
        max(
            supervised_edges,
            1,
        )
    )

    summary = {
        "split":
            split,

        "nodes":
            int(
                len(nodes)
            ),

        "graphs":
            int(
                len(graph_df)
            ),

        "candidate_graph_rule":
            "IoU > 0",

        "candidate_edges":
            int(
                total_edges
            ),

        "supervised_edges":
            int(
                supervised_edges
            ),

        "ignored_edges_touching_uncertain_node":
            int(
                ignored_uncertain_edges
            ),

        "supervised_positive_edges":
            supervised_positive,

        "supervised_negative_edges":
            supervised_negative,

        "relation_positive_rate":
            float(
                relation_positive_rate
            ),

        "negative_per_positive":
            float(
                supervised_negative
                /
                max(
                    supervised_positive,
                    1,
                )
            ),

        "shared_count_bucket":
            {
                str(k):
                    int(v)
                for k, v
                in shared_counter.items()
            },

        "structural_delta_sign":
            delta_sign,

        "structural_delta_mean":
            float(
                delta.mean()
            ),

        "structural_delta_median":
            float(
                delta.median()
            ),

        "structural_delta_std":
            float(
                delta.std()
            ),

        "structural_delta_min":
            int(
                delta.min()
            ),

        "structural_delta_max":
            int(
                delta.max()
            ),

        "baseline_total":
            int(
                graph_df[
                    "baseline_count"
                ].sum()
            ),

        "structural_target_total":
            int(
                graph_df[
                    "structural_target_keep_uncertain"
                ].sum()
            ),
    }

    with open(
        summary_path,
        "w",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    # ========================================================
    # PRINT
    # ========================================================

    print()
    print("=" * 110)
    print("RELATION GRAPH")
    print("=" * 110)

    print(
        "Candidate edges:",
        total_edges
    )

    print(
        "Supervised edges:",
        supervised_edges
    )

    print(
        "Ignored uncertain-touching edges:",
        ignored_uncertain_edges
    )

    print(
        "Positive supervised edges:",
        supervised_positive
    )

    print(
        "Negative supervised edges:",
        supervised_negative
    )

    print(
        "Positive rate:",
        relation_positive_rate
    )

    print(
        "Negative / positive:",
        supervised_negative
        /
        max(
            supervised_positive,
            1,
        )
    )

    print()
    print(
        "Shared-count buckets:",
        dict(
            shared_counter
        )
    )

    print()
    print("=" * 110)
    print("STRUCTURAL COUNT TARGET")
    print("=" * 110)

    print(
        "Baseline total:",
        int(
            graph_df[
                "baseline_count"
            ].sum()
        )
    )

    print(
        "Safe structural target total:",
        int(
            graph_df[
                "structural_target_keep_uncertain"
            ].sum()
        )
    )

    print(
        "Delta sign:",
        delta_sign
    )

    print()
    print(
        delta.describe(
            percentiles=[
                .25,
                .5,
                .75,
                .9,
                .95,
                .99,
            ]
        )
    )

    print()
    print("=" * 110)
    print("SAVED")
    print("=" * 110)

    print(out_path)
    print(image_targets_path)
    print(feature_names_path)
    print(summary_path)

    print()
    print(
        "TEST was NOT accessed."
    )


if __name__ == "__main__":
    main()
