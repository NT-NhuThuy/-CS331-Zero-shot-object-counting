#!/usr/bin/env python3

import os
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


ROOT = "generated/fsc147_instance_set_supervision_absent111"


def get_membership(
    node_id,
    offsets,
    members,
):
    a = int(offsets[node_id])
    b = int(offsets[node_id + 1])
    return members[a:b]


def contribution_bucket(x, eps=1e-6):

    if not np.isfinite(x):
        return "UNSUPERVISED"

    if abs(x) <= eps:
        return "ZERO"

    if x < 1.0 - eps:
        return "REDUCE"

    if abs(x - 1.0) <= eps:
        return "KEEP"

    return "EXPAND"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--split",
        required=True,
        choices=["train", "val"],
    )

    args = parser.parse_args()

    split = args.split

    base = Path(ROOT) / split

    nodes_path = (
        base / "nodes.csv"
    )

    membership_path = (
        base / "node_membership_csr.npz"
    )

    graph_images_path = (
        base / "relation_graph_images.csv"
    )

    output_path = (
        base /
        "node_instance_contribution_targets.csv"
    )

    summary_path = (
        base /
        "instance_contribution_summary.json"
    )

    nodes = pd.read_csv(
        nodes_path
    )

    membership = np.load(
        membership_path
    )

    offsets = membership["offsets"]
    flat_members = membership["gt_members"]

    graph_images = pd.read_csv(
        graph_images_path
    )

    graph_info = (
        graph_images
        .set_index(
            [
                "file_name",
                "query",
            ]
        )
    )

    if not graph_info.index.is_unique:
        raise RuntimeError(
            "relation_graph_images.csv has duplicate "
            "(file_name, query) keys"
        )

    print("=" * 110)
    print(
        f"BUILD INSTANCE CONTRIBUTION TARGETS — "
        f"{split.upper()}"
    )
    print("=" * 110)

    print("Nodes:", len(nodes))
    print(
        "Images:",
        nodes["file_name"].nunique()
    )

    contributions = np.full(
        len(nodes),
        np.nan,
        dtype=np.float32,
    )

    correction_targets = np.full(
        len(nodes),
        np.nan,
        dtype=np.float32,
    )

    mean_member_multiplicity = np.full(
        len(nodes),
        np.nan,
        dtype=np.float32,
    )

    max_member_multiplicity = np.full(
        len(nodes),
        -1,
        dtype=np.int32,
    )

    min_member_multiplicity = np.full(
        len(nodes),
        -1,
        dtype=np.int32,
    )

    bucket_arr = np.empty(
        len(nodes),
        dtype=object,
    )

    bucket_arr[:] = "UNSUPERVISED"

    image_rows = []

    multiplicity_counter = Counter()
    action_counter = Counter()

    conservation_failures = []

    groups = list(
        nodes.groupby(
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

        global_ids = (
            g["global_node_id"]
            .to_numpy(
                dtype=np.int64
            )
        )

        memberships = []

        max_gt_id = -1

        for node_id in global_ids:

            m = get_membership(
                int(node_id),
                offsets,
                flat_members,
            )

            memberships.append(m)

            if len(m) > 0:
                max_gt_id = max(
                    max_gt_id,
                    int(m.max()),
                )

        graph_key = (
            file_name,
            query_group,
        )

        if graph_key not in graph_info.index:
            raise RuntimeError(
                "Missing graph info: "
                f"{graph_key}"
            )

        info = graph_info.loc[
            graph_key
        ]

        gt_count = int(
            info["gt_count"]
        )

        if max_gt_id >= gt_count:
            raise RuntimeError(
                f"Invalid GT membership in "
                f"{file_name}: "
                f"max={max_gt_id}, "
                f"gt_count={gt_count}"
            )

        # ====================================================
        # multiplicity[g]
        # = number of queries representing GT instance g
        # ====================================================

        multiplicity = np.zeros(
            gt_count,
            dtype=np.int32,
        )

        for m in memberships:

            for gt_id in m:

                multiplicity[
                    int(gt_id)
                ] += 1

        covered_mask = (
            multiplicity > 0
        )

        covered_gt = int(
            covered_mask.sum()
        )

        expected_covered = int(
            info[
                "covered_gt_count"
            ]
        )

        if covered_gt != expected_covered:

            raise RuntimeError(
                f"Coverage mismatch "
                f"{file_name}: "
                f"{covered_gt} vs "
                f"{expected_covered}"
            )

        for m in multiplicity[
            covered_mask
        ]:

            if m >= 4:
                key = "4+"
            else:
                key = str(int(m))

            multiplicity_counter[
                key
            ] += 1

        # ====================================================
        # Fractional instance contribution
        #
        # r_i = sum_g 1 / multiplicity[g]
        # ====================================================

        supervised_sum = 0.0

        uncertain_nodes = 0

        for local_i, node_id in enumerate(
            global_ids
        ):

            node_id = int(node_id)

            member_ids = (
                memberships[
                    local_i
                ]
            )

            if len(member_ids) == 0:

                # Important:
                # zero-point != background.
                # No contribution supervision.
                uncertain_nodes += 1

                continue

            mult = multiplicity[
                member_ids
            ].astype(
                np.float32
            )

            if np.any(mult <= 0):

                raise RuntimeError(
                    f"Bad multiplicity "
                    f"{file_name}"
                )

            contribution = float(
                np.sum(
                    1.0 / mult
                )
            )

            contributions[
                node_id
            ] = contribution

            correction_targets[
                node_id
            ] = (
                contribution
                -
                1.0
            )

            mean_member_multiplicity[
                node_id
            ] = float(
                mult.mean()
            )

            min_member_multiplicity[
                node_id
            ] = int(
                mult.min()
            )

            max_member_multiplicity[
                node_id
            ] = int(
                mult.max()
            )

            bucket = (
                contribution_bucket(
                    contribution
                )
            )

            bucket_arr[
                node_id
            ] = bucket

            action_counter[
                bucket
            ] += 1

            supervised_sum += (
                contribution
            )

        # ====================================================
        # Exact conservation check
        #
        # sum supervised node contributions
        # must equal unique covered GT.
        # ====================================================

        error = (
            supervised_sum
            -
            covered_gt
        )

        if abs(error) > 1e-4:

            conservation_failures.append(
                {
                    "file_name":
                        file_name,

                    "covered_gt":
                        covered_gt,

                    "contribution_sum":
                        supervised_sum,

                    "error":
                        error,
                }
            )

        safe_total = (
            supervised_sum
            +
            uncertain_nodes
        )

        expected_safe = float(
            info[
                "structural_target_keep_uncertain"
            ]
        )

        if abs(
            safe_total
            -
            expected_safe
        ) > 1e-4:

            raise RuntimeError(
                f"Safe target mismatch "
                f"{file_name}: "
                f"{safe_total} vs "
                f"{expected_safe}"
            )

        image_rows.append(
            {
                "file_name":
                    file_name,

                "query":
                    str(
                        g.iloc[0][
                            "query"
                        ]
                    ),

                "num_nodes":
                    len(g),

                "gt_count":
                    gt_count,

                "covered_gt":
                    covered_gt,

                "uncertain_nodes":
                    uncertain_nodes,

                "contribution_sum":
                    supervised_sum,

                "safe_structural_sum":
                    safe_total,

                "baseline_count":
                    len(g),

                "structural_delta":
                    safe_total
                    -
                    len(g),
            }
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
            )

    if conservation_failures:

        raise RuntimeError(
            f"Set-union conservation failed "
            f"for {len(conservation_failures)} "
            f"images."
        )

    # ========================================================
    # SAVE NODE TARGETS
    # ========================================================

    out = pd.DataFrame(
        {
            "global_node_id":
                nodes[
                    "global_node_id"
                ].to_numpy(),

            "file_name":
                nodes[
                    "file_name"
                ].to_numpy(),

            "query":
                nodes[
                    "query"
                ].to_numpy(),

            "raw_query_index":
                nodes[
                    "raw_query_index"
                ].to_numpy(),

            "point_cardinality":
                nodes[
                    "point_cardinality"
                ].to_numpy(),

            "cardinality_bucket":
                nodes[
                    "cardinality_bucket"
                ].to_numpy(),

            "contribution_supervised":
                np.isfinite(
                    contributions
                ).astype(
                    np.int8
                ),

            "instance_contribution_target":
                contributions,

            "correction_target":
                correction_targets,

            "contribution_action":
                bucket_arr,

            "mean_member_multiplicity":
                mean_member_multiplicity,

            "min_member_multiplicity":
                min_member_multiplicity,

            "max_member_multiplicity":
                max_member_multiplicity,
        }
    )

    out.to_csv(
        output_path,
        index=False,
    )

    # ========================================================
    # REPORT
    # ========================================================

    supervised = out[
        out[
            "contribution_supervised"
        ]
        ==
        1
    ].copy()

    print()
    print("=" * 110)
    print("INSTANCE CONTRIBUTION TARGET")
    print("=" * 110)

    print(
        "Supervised nodes:",
        len(supervised)
    )

    print(
        "Unsupervised uncertain nodes:",
        len(out)
        -
        len(supervised)
    )

    print()
    print(
        "Action distribution:"
    )

    print(
        supervised[
            "contribution_action"
        ]
        .value_counts()
    )

    print()
    print(
        "Action percent:"
    )

    print(
        (
            supervised[
                "contribution_action"
            ]
            .value_counts(
                normalize=True
            )
            *
            100.0
        ).round(3)
    )

    print()
    print(
        "Contribution statistics:"
    )

    print(
        supervised[
            "instance_contribution_target"
        ]
        .describe(
            percentiles=[
                .01,
                .05,
                .10,
                .25,
                .50,
                .75,
                .90,
                .95,
                .99,
            ]
        )
    )

    print()
    print("=" * 110)
    print("BY NODE CARDINALITY")
    print("=" * 110)

    cardinality_report = (
        supervised
        .groupby(
            "cardinality_bucket"
        )[
            "instance_contribution_target"
        ]
        .agg(
            [
                "count",
                "mean",
                "median",
                "min",
                "max",
            ]
        )
    )

    print(
        cardinality_report
    )

    print()
    print("=" * 110)
    print("SET-UNION CONSERVATION")
    print("=" * 110)

    images_df = pd.DataFrame(
        image_rows
    )

    print(
        "Images:",
        len(images_df)
    )

    print(
        "Covered-GT total:",
        int(
            images_df[
                "covered_gt"
            ].sum()
        )
    )

    print(
        "Contribution total:",
        float(
            images_df[
                "contribution_sum"
            ].sum()
        )
    )

    print(
        "Safe structural total:",
        float(
            images_df[
                "safe_structural_sum"
            ].sum()
        )
    )

    print(
        "Baseline total:",
        int(
            images_df[
                "baseline_count"
            ].sum()
        )
    )

    print()
    print(
        "GT multiplicity:",
        dict(
            multiplicity_counter
        )
    )

    summary = {
        "split":
            split,

        "nodes":
            int(
                len(out)
            ),

        "supervised_nodes":
            int(
                len(supervised)
            ),

        "uncertain_nodes":
            int(
                len(out)
                -
                len(supervised)
            ),

        "action_counts":
            {
                str(k):
                    int(v)

                for k, v
                in (
                    supervised[
                        "contribution_action"
                    ]
                    .value_counts()
                    .items()
                )
            },

        "action_percent":
            {
                str(k):
                    float(v)

                for k, v
                in (
                    supervised[
                        "contribution_action"
                    ]
                    .value_counts(
                        normalize=True
                    )
                    .mul(
                        100.0
                    )
                    .items()
                )
            },

        "covered_gt_total":
            int(
                images_df[
                    "covered_gt"
                ].sum()
            ),

        "contribution_total":
            float(
                images_df[
                    "contribution_sum"
                ].sum()
            ),

        "safe_structural_total":
            float(
                images_df[
                    "safe_structural_sum"
                ].sum()
            ),

        "baseline_total":
            int(
                images_df[
                    "baseline_count"
                ].sum()
            ),

        "gt_multiplicity":
            {
                str(k):
                    int(v)

                for k, v
                in multiplicity_counter.items()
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

    print()
    print("=" * 110)
    print("SAVED")
    print("=" * 110)

    print(output_path)
    print(summary_path)

    print()
    print(
        "Conservation identity verified:"
    )

    print(
        "sum_i contribution_i "
        "= unique covered physical instances"
    )

    print()
    print(
        "Zero-point nodes remain UNSUPERVISED."
    )

    print(
        "TEST was NOT accessed."
    )


if __name__ == "__main__":
    main()
