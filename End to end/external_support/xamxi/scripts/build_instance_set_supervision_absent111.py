#!/usr/bin/env python3

import os
import csv
import json
import glob
import argparse
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd


FEATURE_ROOT = (
    "outputs/fsc147_instance_reasoning_features_absent111"
)

ANNOTATION = (
    "generated/fsc147_presence_v4/"
    "annotation_absent111_empty.json"
)

OUT_ROOT = (
    "generated/fsc147_instance_set_supervision_absent111"
)


# ============================================================
# LOAD RETAINED QUERY METADATA
# ============================================================

def load_split(split):

    base = os.path.join(
        FEATURE_ROOT,
        split,
        "threshold_023",
    )

    files = sorted(
        glob.glob(
            os.path.join(
                base,
                "shard_*_metadata.csv",
            )
        )
    )

    if not files:
        raise RuntimeError(
            f"No metadata shards for {split}: {base}"
        )

    frames = []

    for f in files:

        d = pd.read_csv(f)

        d["source_shard"] = (
            Path(f)
            .name
            .replace(
                "_metadata.csv",
                "",
            )
        )

        frames.append(d)

    df = pd.concat(
        frames,
        ignore_index=True,
    )

    df.insert(
        0,
        "global_node_id",
        np.arange(
            len(df),
            dtype=np.int64,
        ),
    )

    return df


# ============================================================
# POINT MEMBERSHIP
# ============================================================

def points_inside_boxes(
    boxes,
    points,
):

    n = len(boxes)

    if len(points) == 0:

        return [
            np.empty(
                0,
                dtype=np.int32,
            )
            for _ in range(n)
        ]

    pts = np.asarray(
        points,
        dtype=np.float32,
    )

    px = pts[:, 0]
    py = pts[:, 1]

    memberships = []

    for box in boxes:

        x0, y0, x1, y1 = (
            box.astype(
                np.float32
            )
        )

        mask = (
            (px >= x0)
            &
            (px <= x1)
            &
            (py >= y0)
            &
            (py <= y1)
        )

        memberships.append(
            np.where(mask)[0]
            .astype(np.int32)
        )

    return memberships


# ============================================================
# PAIR GEOMETRY
# ============================================================

def pair_geometry(
    box_i,
    box_j,
):

    xi0, yi0, xi1, yi1 = (
        map(
            float,
            box_i,
        )
    )

    xj0, yj0, xj1, yj1 = (
        map(
            float,
            box_j,
        )
    )

    wi = max(
        xi1 - xi0,
        1e-6,
    )

    hi = max(
        yi1 - yi0,
        1e-6,
    )

    wj = max(
        xj1 - xj0,
        1e-6,
    )

    hj = max(
        yj1 - yj0,
        1e-6,
    )

    ai = wi * hi
    aj = wj * hj

    cxi = (
        xi0 + xi1
    ) / 2.0

    cyi = (
        yi0 + yi1
    ) / 2.0

    cxj = (
        xj0 + xj1
    ) / 2.0

    cyj = (
        yj0 + yj1
    ) / 2.0

    inter_x0 = max(
        xi0,
        xj0,
    )

    inter_y0 = max(
        yi0,
        yj0,
    )

    inter_x1 = min(
        xi1,
        xj1,
    )

    inter_y1 = min(
        yi1,
        yj1,
    )

    inter_w = max(
        0.0,
        inter_x1 - inter_x0,
    )

    inter_h = max(
        0.0,
        inter_y1 - inter_y0,
    )

    inter = (
        inter_w
        *
        inter_h
    )

    union = (
        ai
        +
        aj
        -
        inter
    )

    iou = (
        inter
        /
        max(
            union,
            1e-8,
        )
    )

    dist = np.hypot(
        cxi - cxj,
        cyi - cyj,
    )

    diag_i = np.hypot(
        wi,
        hi,
    )

    diag_j = np.hypot(
        wj,
        hj,
    )

    max_diag = max(
        diag_i,
        diag_j,
        1e-6,
    )

    min_diag = max(
        min(
            diag_i,
            diag_j,
        ),
        1e-6,
    )

    center_i_inside_j = (
        cxi >= xj0
        and
        cxi <= xj1
        and
        cyi >= yj0
        and
        cyi <= yj1
    )

    center_j_inside_i = (
        cxj >= xi0
        and
        cxj <= xi1
        and
        cyj >= yi0
        and
        cyj <= yi1
    )

    return {
        "iou":
            float(iou),

        "center_distance_px":
            float(dist),

        "center_distance_norm_maxdiag":
            float(
                dist
                /
                max_diag
            ),

        "center_distance_norm_mindiag":
            float(
                dist
                /
                min_diag
            ),

        "center_i_inside_j":
            int(
                center_i_inside_j
            ),

        "center_j_inside_i":
            int(
                center_j_inside_i
            ),
    }


# ============================================================
# CARDINALITY BUCKET
# ============================================================

def cardinality_bucket(c):

    if c == 0:
        return "0_UNCERTAIN"

    if c == 1:
        return "1"

    if c == 2:
        return "2"

    if c == 3:
        return "3"

    return "4+"


# ============================================================
# POSITIVE EDGE TYPE
# ============================================================

def relation_type(
    ci,
    cj,
):

    if (
        ci == 1
        and
        cj == 1
    ):
        return "SINGLETON_SINGLETON"

    if (
        ci == 1
        or
        cj == 1
    ):
        return "SINGLETON_MERGED"

    return "MERGED_MERGED"


# ============================================================
# MAIN BUILD
# ============================================================

def build(split):

    print("=" * 110)
    print(
        f"BUILD INSTANCE-SET SUPERVISION — {split.upper()}"
    )
    print("=" * 110)

    if split == "test":
        raise RuntimeError(
            "TEST is sealed. "
            "This builder must not access TEST."
        )

    df = load_split(
        split
    )

    with open(
        ANNOTATION,
        "r",
    ) as f:

        annotations = json.load(f)

    out_dir = (
        Path(OUT_ROOT)
        /
        split
    )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    nodes_path = (
        out_dir
        /
        "nodes.csv"
    )

    membership_path = (
        out_dir
        /
        "node_membership_csr.npz"
    )

    positive_edges_path = (
        out_dir
        /
        "positive_shared_instance_edges.csv"
    )

    images_path = (
        out_dir
        /
        "images.csv"
    )

    summary_path = (
        out_dir
        /
        "summary.json"
    )

    n_nodes = len(df)

    # --------------------------------------------------------
    # Per-node supervision arrays
    # --------------------------------------------------------

    point_cardinality = np.zeros(
        n_nodes,
        dtype=np.int32,
    )

    cardinality_bucket_arr = np.empty(
        n_nodes,
        dtype=object,
    )

    supervision_valid = np.zeros(
        n_nodes,
        dtype=np.int8,
    )

    members_by_node = [
        None
        for _ in range(
            n_nodes
        )
    ]

    image_rows = []

    cardinality_counter = Counter()
    bucket_counter = Counter()

    gt_multiplicity_counter = Counter()

    total_gt = 0
    total_covered_gt = 0

    all_possible_pairs = 0
    positive_pair_count = 0

    shared_count_counter = Counter()
    relation_type_counter = Counter()

    # --------------------------------------------------------
    # Stream positive edges.
    # --------------------------------------------------------

    edge_fields = [
        "file_name",
        "query",

        "node_i",
        "node_j",

        "raw_query_i",
        "raw_query_j",

        "cardinality_i",
        "cardinality_j",

        "shared_gt_count",
        "relation_type",

        "iou",

        "center_distance_px",
        "center_distance_norm_maxdiag",
        "center_distance_norm_mindiag",

        "center_i_inside_j",
        "center_j_inside_i",
    ]

    with open(
        positive_edges_path,
        "w",
        newline="",
    ) as edge_f:

        edge_writer = csv.DictWriter(
            edge_f,
            fieldnames=edge_fields,
        )

        edge_writer.writeheader()

        groups = list(
            df.groupby(
                [
                    "file_name",
                    "query",
                ],
                sort=False,
            )
        )

        for image_num, (
            (
                file_name,
                query_group,
            ),
            g,
        ) in enumerate(
            groups,
            start=1,
        ):

            annotation = (
                annotations[
                    file_name
                ]
            )

            points = (
                annotation[
                    "points"
                ]
            )

            gt_count = len(
                points
            )

            expected_gt = int(
                g.iloc[0][
                    "gt_count"
                ]
            )

            if (
                gt_count
                !=
                expected_gt
            ):

                raise RuntimeError(
                    f"GT mismatch for "
                    f"{file_name}: "
                    f"{gt_count} "
                    f"vs metadata "
                    f"{expected_gt}"
                )

            global_ids = (
                g[
                    "global_node_id"
                ]
                .to_numpy(
                    dtype=np.int64
                )
            )

            boxes = (
                g[
                    [
                        "x0",
                        "y0",
                        "x1",
                        "y1",
                    ]
                ]
                .to_numpy(
                    dtype=np.float32
                )
            )

            memberships = (
                points_inside_boxes(
                    boxes,
                    points,
                )
            )

            saved_inside = (
                g[
                    "inside_gt_count"
                ]
                .to_numpy(
                    dtype=np.int32
                )
            )

            recomputed_inside = np.asarray(
                [
                    len(x)
                    for x
                    in memberships
                ],
                dtype=np.int32,
            )

            if not np.array_equal(
                saved_inside,
                recomputed_inside,
            ):

                bad = np.where(
                    saved_inside
                    !=
                    recomputed_inside
                )[0]

                raise RuntimeError(
                    f"Containment mismatch "
                    f"{file_name}; "
                    f"{len(bad)} bad nodes."
                )

            # ------------------------------------------------
            # Save node membership.
            # ------------------------------------------------

            for local_i, node_id in enumerate(
                global_ids
            ):

                members = (
                    memberships[
                        local_i
                    ]
                )

                c = len(
                    members
                )

                members_by_node[
                    int(node_id)
                ] = members

                point_cardinality[
                    int(node_id)
                ] = c

                cardinality_bucket_arr[
                    int(node_id)
                ] = (
                    cardinality_bucket(c)
                )

                # c=0 is NOT treated as a supervised
                # semantic negative.
                supervision_valid[
                    int(node_id)
                ] = int(
                    c >= 1
                )

                cardinality_counter[
                    str(c)
                ] += 1

                bucket_counter[
                    cardinality_bucket(c)
                ] += 1

            # ------------------------------------------------
            # GT -> queries inverted mapping.
            # ------------------------------------------------

            gt_to_nodes = defaultdict(
                list
            )

            covered_gt = set()

            for local_i, members in enumerate(
                memberships
            ):

                node_id = int(
                    global_ids[
                        local_i
                    ]
                )

                for gt_id in members:

                    gt_id = int(
                        gt_id
                    )

                    gt_to_nodes[
                        gt_id
                    ].append(
                        node_id
                    )

                    covered_gt.add(
                        gt_id
                    )

            # ------------------------------------------------
            # GT multiplicity:
            # how many queries represent each physical GT.
            # Includes zero for unreachable GT.
            # ------------------------------------------------

            multiplicities = []

            for gt_id in range(
                gt_count
            ):

                m = len(
                    gt_to_nodes.get(
                        gt_id,
                        [],
                    )
                )

                multiplicities.append(
                    m
                )

                if m >= 4:
                    key = "4+"
                else:
                    key = str(m)

                gt_multiplicity_counter[
                    key
                ] += 1

            # ------------------------------------------------
            # Build ALL positive query-query relations.
            #
            # Pair is positive iff the two queries contain
            # at least one common physical GT point.
            # ------------------------------------------------

            shared_pairs = Counter()

            for gt_id, node_ids in (
                gt_to_nodes.items()
            ):

                unique_ids = sorted(
                    set(
                        node_ids
                    )
                )

                if len(
                    unique_ids
                ) < 2:
                    continue

                for i, j in combinations(
                    unique_ids,
                    2,
                ):

                    shared_pairs[
                        (i, j)
                    ] += 1

            # global node id -> local row within this image
            local_lookup = {
                int(node_id):
                    local_i

                for local_i, node_id
                in enumerate(
                    global_ids
                )
            }

            raw_query_lookup = {
                int(row.global_node_id):
                    int(
                        row.raw_query_index
                    )

                for row
                in g.itertuples()
            }

            query_name = str(
                g.iloc[0][
                    "query"
                ]
            )

            for (
                node_i,
                node_j,
            ), shared_count in (
                shared_pairs.items()
            ):

                li = local_lookup[
                    node_i
                ]

                lj = local_lookup[
                    node_j
                ]

                ci = int(
                    point_cardinality[
                        node_i
                    ]
                )

                cj = int(
                    point_cardinality[
                        node_j
                    ]
                )

                geom = pair_geometry(
                    boxes[li],
                    boxes[lj],
                )

                rtype = relation_type(
                    ci,
                    cj,
                )

                edge_writer.writerow(
                    {
                        "file_name":
                            file_name,

                        "query":
                            query_name,

                        "node_i":
                            node_i,

                        "node_j":
                            node_j,

                        "raw_query_i":
                            raw_query_lookup[
                                node_i
                            ],

                        "raw_query_j":
                            raw_query_lookup[
                                node_j
                            ],

                        "cardinality_i":
                            ci,

                        "cardinality_j":
                            cj,

                        "shared_gt_count":
                            int(
                                shared_count
                            ),

                        "relation_type":
                            rtype,

                        **geom,
                    }
                )

                positive_pair_count += 1

                shared_count_counter[
                    str(
                        shared_count
                    )
                ] += 1

                relation_type_counter[
                    rtype
                ] += 1

            # ------------------------------------------------
            # Image-level structural supervision.
            # ------------------------------------------------

            n = len(g)

            possible_pairs = (
                n
                *
                (n - 1)
                //
                2
            )

            all_possible_pairs += (
                possible_pairs
            )

            image_rows.append(
                {
                    "split":
                        split,

                    "file_name":
                        file_name,

                    "query":
                        query_name,

                    "gt_count":
                        gt_count,

                    "num_queries":
                        n,

                    "covered_gt_count":
                        len(
                            covered_gt
                        ),

                    "unreachable_gt_count":
                        gt_count
                        -
                        len(
                            covered_gt
                        ),

                    "coverage_recall":
                        (
                            len(
                                covered_gt
                            )
                            /
                            gt_count
                            if gt_count > 0
                            else 1.0
                        ),

                    # Main target for structural resolver.
                    "instance_set_target":
                        len(
                            covered_gt
                        ),

                    "possible_query_pairs":
                        possible_pairs,

                    "positive_shared_pairs":
                        len(
                            shared_pairs
                        ),

                    "mean_gt_query_multiplicity":
                        float(
                            np.mean(
                                multiplicities
                            )
                            if multiplicities
                            else 0.0
                        ),

                    "max_gt_query_multiplicity":
                        int(
                            max(
                                multiplicities
                            )
                            if multiplicities
                            else 0
                        ),
                }
            )

            total_gt += (
                gt_count
            )

            total_covered_gt += len(
                covered_gt
            )

            if (
                image_num % 500 == 0
                or
                image_num == len(groups)
            ):

                print(
                    f"  images "
                    f"{image_num}/"
                    f"{len(groups)}"
                    f" | nodes={n_nodes}"
                    f" | positive_edges="
                    f"{positive_pair_count}"
                )

    # ========================================================
    # SAVE NODE SUPERVISION
    # ========================================================

    df[
        "point_cardinality"
    ] = point_cardinality

    df[
        "cardinality_bucket"
    ] = cardinality_bucket_arr

    df[
        "cardinality_supervised"
    ] = supervision_valid

    # Safety checks against old proxy labels.
    bad_atomic = df[
        (
            df["instance_label"]
            ==
            "ATOMIC"
        )
        &
        (
            df[
                "point_cardinality"
            ]
            !=
            1
        )
    ]

    bad_duplicate = df[
        (
            df["instance_label"]
            ==
            "DUPLICATE"
        )
        &
        (
            df[
                "point_cardinality"
            ]
            !=
            1
        )
    ]

    bad_merged = df[
        (
            df["instance_label"]
            ==
            "MERGED"
        )
        &
        (
            df[
                "point_cardinality"
            ]
            <
            2
        )
    ]

    bad_ambiguous = df[
        (
            df["instance_label"]
            ==
            "AMBIGUOUS"
        )
        &
        (
            df[
                "point_cardinality"
            ]
            !=
            0
        )
    ]

    if any(
        [
            len(
                bad_atomic
            ),
            len(
                bad_duplicate
            ),
            len(
                bad_merged
            ),
            len(
                bad_ambiguous
            ),
        ]
    ):

        raise RuntimeError(
            "Proxy-label/cardinality "
            "consistency check failed."
        )

    df.to_csv(
        nodes_path,
        index=False,
    )

    # ========================================================
    # SAVE MEMBERSHIP AS CSR-LIKE ARRAYS
    #
    # offsets[i]: start of memberships for node i.
    # members[offsets[i]:offsets[i+1]]
    # = local GT ids represented by query i.
    # ========================================================

    offsets = np.zeros(
        n_nodes + 1,
        dtype=np.int64,
    )

    flat_members = []

    cursor = 0

    for node_id in range(
        n_nodes
    ):

        members = (
            members_by_node[
                node_id
            ]
        )

        if members is None:
            raise RuntimeError(
                f"Missing membership "
                f"for node {node_id}"
            )

        flat_members.extend(
            members.tolist()
        )

        cursor += len(
            members
        )

        offsets[
            node_id + 1
        ] = cursor

    flat_members = np.asarray(
        flat_members,
        dtype=np.int32,
    )

    np.savez_compressed(
        membership_path,

        offsets=
            offsets,

        gt_members=
            flat_members,
    )

    # ========================================================
    # SAVE IMAGE TARGETS
    # ========================================================

    images_df = pd.DataFrame(
        image_rows
    )

    images_df.to_csv(
        images_path,
        index=False,
    )

    # ========================================================
    # SUMMARY
    # ========================================================

    cardinality_hist_sorted = {
        k: int(v)
        for k, v
        in sorted(
            cardinality_counter.items(),
            key=lambda kv:
                int(
                    kv[0]
                ),
        )
    }

    pair_density = (
        positive_pair_count
        /
        all_possible_pairs
        if all_possible_pairs > 0
        else 0.0
    )

    summary = {
        "split":
            split,

        "images":
            int(
                df[
                    "file_name"
                ]
                .nunique()
            ),

        "classes":
            int(
                df[
                    "query"
                ]
                .nunique()
            ),

        "nodes":
            int(
                len(df)
            ),

        "supervised_target_bearing_nodes":
            int(
                supervision_valid.sum()
            ),

        "uncertain_zero_point_nodes":
            int(
                (
                    supervision_valid
                    ==
                    0
                ).sum()
            ),

        "total_point_memberships":
            int(
                len(
                    flat_members
                )
            ),

        "node_cardinality_exact":
            cardinality_hist_sorted,

        "node_cardinality_bucket":
            {
                str(k):
                    int(v)

                for k, v
                in bucket_counter.items()
            },

        "total_gt":
            int(
                total_gt
            ),

        "covered_gt":
            int(
                total_covered_gt
            ),

        "unreachable_gt":
            int(
                total_gt
                -
                total_covered_gt
            ),

        "coverage_recall":
            float(
                total_covered_gt
                /
                max(
                    total_gt,
                    1,
                )
            ),

        "gt_query_multiplicity":
            {
                str(k):
                    int(v)

                for k, v
                in gt_multiplicity_counter.items()
            },

        "all_possible_query_pairs":
            int(
                all_possible_pairs
            ),

        "positive_shared_instance_pairs":
            int(
                positive_pair_count
            ),

        "positive_pair_density":
            float(
                pair_density
            ),

        "shared_gt_count_distribution":
            {
                str(k):
                    int(v)

                for k, v
                in shared_count_counter.items()
            },

        "positive_relation_types":
            {
                str(k):
                    int(v)

                for k, v
                in relation_type_counter.items()
            },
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
    print("NODE SUPERVISION")
    print("=" * 110)

    print(
        "Nodes:",
        len(df)
    )

    print(
        "Target-bearing supervised:",
        int(
            supervision_valid.sum()
        )
    )

    print(
        "Zero-point uncertain:",
        int(
            (
                supervision_valid
                ==
                0
            ).sum()
        )
    )

    print()
    print(
        "Cardinality buckets:"
    )

    print(
        pd.Series(
            bucket_counter
        )
        .sort_index()
    )

    print()
    print("=" * 110)
    print("INSTANCE COVERAGE")
    print("=" * 110)

    print(
        "Total GT:",
        total_gt
    )

    print(
        "Covered GT:",
        total_covered_gt
    )

    print(
        "Unreachable GT:",
        total_gt
        -
        total_covered_gt
    )

    print(
        "Coverage recall:",
        total_covered_gt
        /
        max(
            total_gt,
            1,
        )
    )

    print()
    print(
        "GT query multiplicity:"
    )

    print(
        dict(
            gt_multiplicity_counter
        )
    )

    print()
    print("=" * 110)
    print("POSITIVE QUERY-QUERY RELATIONS")
    print("=" * 110)

    print(
        "All possible within-image pairs:",
        all_possible_pairs
    )

    print(
        "Shared-instance positive pairs:",
        positive_pair_count
    )

    print(
        "Positive pair density:",
        pair_density
    )

    print()
    print(
        "Relation types:"
    )

    print(
        dict(
            relation_type_counter
        )
    )

    print()
    print(
        "Shared GT count:"
    )

    print(
        dict(
            shared_count_counter
        )
    )

    print()
    print("=" * 110)
    print("SAVED")
    print("=" * 110)

    print(nodes_path)
    print(membership_path)
    print(positive_edges_path)
    print(images_path)
    print(summary_path)

    print()
    print(
        "TEST was NOT accessed."
    )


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

    build(
        args.split
    )


if __name__ == "__main__":
    main()
