#!/usr/bin/env python3

import os
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd


ROOT = "generated/fsc147_instance_set_supervision"

RULE_NAMES = [
    "IOU_GT_0",
    "IOU_GE_001",
    "IOU_GE_005",
    "IOU_GE_010",

    "DIST_LE_050",
    "DIST_LE_100",
    "DIST_LE_150",
    "DIST_LE_200",

    "CENTER_CONTAINMENT",

    "IOU_GT_0_OR_DIST_LE_050",
    "IOU_GT_0_OR_DIST_LE_100",

    "KNN_4",
    "KNN_8",
    "KNN_16",

    "IOU_GT_0_OR_KNN_4",
    "IOU_GT_0_OR_KNN_8",
]


def pairwise_geometry(g):

    x0 = g["x0"].to_numpy(np.float32)
    y0 = g["y0"].to_numpy(np.float32)
    x1 = g["x1"].to_numpy(np.float32)
    y1 = g["y1"].to_numpy(np.float32)

    n = len(g)

    w = np.maximum(
        x1 - x0,
        1e-6,
    )

    h = np.maximum(
        y1 - y0,
        1e-6,
    )

    area = w * h

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0

    diag = np.sqrt(
        w * w + h * h
    )

    # ========================================================
    # IOU
    # ========================================================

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

    inter = iw * ih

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

    np.fill_diagonal(
        iou,
        0.0,
    )

    # ========================================================
    # CENTER DISTANCE
    # ========================================================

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

    dist = np.sqrt(
        dx * dx + dy * dy
    )

    max_diag = np.maximum(
        diag[:, None],
        diag[None, :],
    )

    dist_norm = (
        dist
        /
        np.maximum(
            max_diag,
            1e-6,
        )
    )

    np.fill_diagonal(
        dist_norm,
        np.inf,
    )

    # ========================================================
    # CENTER CONTAINMENT
    #
    # center of j inside box i
    # OR center of i inside box j
    # ========================================================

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

    containment = (
        j_inside_i
        |
        j_inside_i.T
    )

    return (
        iou,
        dist_norm,
        containment,
    )


def knn_graph(
    dist_norm,
    k,
):

    n = (
        dist_norm.shape[0]
    )

    out = np.zeros(
        (n, n),
        dtype=bool,
    )

    if n <= 1:
        return out

    kk = min(
        k,
        n - 1,
    )

    # Self distance is already inf.
    idx = np.argpartition(
        dist_norm,
        kth=kk - 1,
        axis=1,
    )[:, :kk]

    rows = np.repeat(
        np.arange(n),
        kk,
    )

    cols = idx.reshape(-1)

    out[
        rows,
        cols,
    ] = True

    # Undirected graph:
    # edge exists if either endpoint selects the other.
    out = (
        out
        |
        out.T
    )

    np.fill_diagonal(
        out,
        False,
    )

    return out


def build_rules(
    iou,
    dist_norm,
    containment,
):

    knn4 = knn_graph(
        dist_norm,
        4,
    )

    knn8 = knn_graph(
        dist_norm,
        8,
    )

    knn16 = knn_graph(
        dist_norm,
        16,
    )

    overlap = (
        iou > 0
    )

    return {
        "IOU_GT_0":
            overlap,

        "IOU_GE_001":
            iou >= 0.01,

        "IOU_GE_005":
            iou >= 0.05,

        "IOU_GE_010":
            iou >= 0.10,

        "DIST_LE_050":
            dist_norm <= 0.50,

        "DIST_LE_100":
            dist_norm <= 1.00,

        "DIST_LE_150":
            dist_norm <= 1.50,

        "DIST_LE_200":
            dist_norm <= 2.00,

        "CENTER_CONTAINMENT":
            containment,

        "IOU_GT_0_OR_DIST_LE_050":
            (
                overlap
                |
                (dist_norm <= 0.50)
            ),

        "IOU_GT_0_OR_DIST_LE_100":
            (
                overlap
                |
                (dist_norm <= 1.00)
            ),

        "KNN_4":
            knn4,

        "KNN_8":
            knn8,

        "KNN_16":
            knn16,

        "IOU_GT_0_OR_KNN_4":
            overlap | knn4,

        "IOU_GT_0_OR_KNN_8":
            overlap | knn8,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        required=True,
        choices=[
            "train",
            "val",
        ],
    )

    args = parser.parse_args()

    base = os.path.join(
        ROOT,
        args.split,
    )

    nodes_path = os.path.join(
        base,
        "nodes.csv",
    )

    positive_path = os.path.join(
        base,
        "positive_shared_instance_edges.csv",
    )

    nodes = pd.read_csv(
        nodes_path
    )

    positive = pd.read_csv(
        positive_path
    )

    print("=" * 110)
    print(
        f"INSTANCE CANDIDATE GRAPH AUDIT — "
        f"{args.split.upper()}"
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

    print(
        "True positive shared-instance pairs:",
        len(positive)
    )

    # ========================================================
    # file -> positive global-id pairs
    # ========================================================

    positive_by_file = defaultdict(
        set
    )

    for r in positive.itertuples():

        a = int(
            r.node_i
        )

        b = int(
            r.node_j
        )

        if a > b:
            a, b = b, a

        positive_by_file[
            r.file_name
        ].add(
            (a, b)
        )

    stats = {
        name: {
            "candidate_edges": 0,
            "captured_positive": 0,
        }
        for name in RULE_NAMES
    }

    total_possible = 0
    total_positive = len(
        positive
    )

    groups = list(
        nodes.groupby(
            "file_name",
            sort=False,
        )
    )

    # ========================================================
    # IMAGE LOOP
    # ========================================================

    for image_num, (
        file_name,
        g,
    ) in enumerate(
        groups,
        start=1,
    ):

        g = g.reset_index(
            drop=True
        )

        global_ids = (
            g[
                "global_node_id"
            ]
            .to_numpy(
                dtype=np.int64
            )
        )

        n = len(g)

        total_possible += (
            n
            *
            (n - 1)
            //
            2
        )

        if n < 2:
            continue

        (
            iou,
            dist_norm,
            containment,
        ) = pairwise_geometry(
            g
        )

        rules = build_rules(
            iou,
            dist_norm,
            containment,
        )

        # Map true positive global pairs
        # to local indices for this image.
        local_lookup = {
            int(node_id):
                i
            for i, node_id
            in enumerate(
                global_ids
            )
        }

        true_pairs_local = []

        for a, b in positive_by_file.get(
            file_name,
            set(),
        ):

            if (
                a in local_lookup
                and
                b in local_lookup
            ):

                true_pairs_local.append(
                    (
                        local_lookup[a],
                        local_lookup[b],
                    )
                )

        upper = np.triu(
            np.ones(
                (n, n),
                dtype=bool,
            ),
            k=1,
        )

        for name, adjacency in (
            rules.items()
        ):

            candidate_mask = (
                adjacency
                &
                upper
            )

            candidate_count = int(
                candidate_mask.sum()
            )

            captured = 0

            for i, j in true_pairs_local:

                if adjacency[
                    i,
                    j
                ]:

                    captured += 1

            stats[
                name
            ][
                "candidate_edges"
            ] += candidate_count

            stats[
                name
            ][
                "captured_positive"
            ] += captured

        if (
            image_num % 500 == 0
            or
            image_num == len(groups)
        ):

            print(
                f"  images "
                f"{image_num}/"
                f"{len(groups)}"
            )

    # ========================================================
    # SUMMARY
    # ========================================================

    rows = []

    for name in RULE_NAMES:

        candidate_edges = (
            stats[
                name
            ][
                "candidate_edges"
            ]
        )

        captured = (
            stats[
                name
            ][
                "captured_positive"
            ]
        )

        recall = (
            captured
            /
            total_positive
            if total_positive > 0
            else 0.0
        )

        edge_fraction = (
            candidate_edges
            /
            total_possible
            if total_possible > 0
            else 0.0
        )

        candidate_precision = (
            captured
            /
            candidate_edges
            if candidate_edges > 0
            else 0.0
        )

        negatives = max(
            candidate_edges
            -
            captured,
            0,
        )

        neg_per_positive = (
            negatives
            /
            captured
            if captured > 0
            else float("inf")
        )

        mean_degree = (
            2.0
            *
            candidate_edges
            /
            len(nodes)
            if len(nodes) > 0
            else 0.0
        )

        rows.append(
            {
                "rule":
                    name,

                "positive_recall":
                    recall,

                "captured_positive":
                    captured,

                "total_positive":
                    total_positive,

                "candidate_edges":
                    candidate_edges,

                "all_possible_edges":
                    total_possible,

                "edge_fraction":
                    edge_fraction,

                "candidate_precision":
                    candidate_precision,

                "negative_per_positive":
                    neg_per_positive,

                "mean_degree":
                    mean_degree,
            }
        )

    result = pd.DataFrame(
        rows
    )

    result = result.sort_values(
        [
            "positive_recall",
            "candidate_edges",
        ],
        ascending=[
            False,
            True,
        ],
    )

    print()
    print("=" * 110)
    print("GRAPH RULE COMPARISON")
    print("=" * 110)

    print(
        result[
            [
                "rule",
                "positive_recall",
                "candidate_edges",
                "edge_fraction",
                "candidate_precision",
                "negative_per_positive",
                "mean_degree",
            ]
        ]
        .to_string(
            index=False
        )
    )

    out_path = os.path.join(
        base,
        "candidate_graph_audit.csv",
    )

    result.to_csv(
        out_path,
        index=False,
    )

    print()
    print("Saved:")
    print(out_path)

    print()
    print(
        "No GT information is used "
        "to construct candidate graphs; "
        "GT-derived positive edges are used "
        "only to measure graph recall."
    )

    print(
        "TEST was NOT accessed."
    )


if __name__ == "__main__":
    main()
