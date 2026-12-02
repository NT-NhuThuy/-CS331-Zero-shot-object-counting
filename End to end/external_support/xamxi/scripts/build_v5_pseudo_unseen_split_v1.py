#!/usr/bin/env python3

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

SRC = (
    ROOT
    / "generated/fsc147_instance_set_supervision/train"
    / "relation_graph_images.csv"
)

VAL_SRC = (
    ROOT
    / "generated/fsc147_instance_set_supervision/val"
    / "relation_graph_images.csv"
)

OUT = (
    ROOT
    / "generated/v5_pseudo_unseen_split_v1"
)

SPLIT_SEED = 42

# 18 / 89 = 20.22% held-out classes.
N_DEV_CLASSES = 18

# Search only uses TRAIN metadata.
N_CANDIDATES = 100_000


def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        while True:

            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


if (
    OUT
    / "manifest.json"
).exists():

    raise RuntimeError(
        f"{OUT}/manifest.json already exists. "
        "Split V1 is treated as frozen; refusing to overwrite it."
    )


OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# LOAD TRAIN ONLY FOR SPLIT CONSTRUCTION
# ============================================================

df = pd.read_csv(
    SRC
)

required = {
    "graph_id",
    "file_name",
    "query",
    "num_nodes",
    "structural_delta_target",
}

missing = required - set(
    df.columns
)

if missing:

    raise RuntimeError(
        f"Missing columns: {sorted(missing)}"
    )


df["query"] = (
    df["query"]
    .astype(str)
)


df["case"] = np.select(
    [
        df[
            "structural_delta_target"
        ] > 0.5,

        df[
            "structural_delta_target"
        ] < -0.5,
    ],
    [
        "EXPAND",
        "REDUCE",
    ],
    default="KEEP",
)


# ============================================================
# QUERY-LEVEL STATISTICS
# ============================================================

rows = []

for query, g in df.groupby(
    "query",
    sort=True,
):

    rows.append(
        {
            "query":
                query,

            "n_graphs":
                len(g),

            "n_nodes":
                int(
                    g[
                        "num_nodes"
                    ].sum()
                ),

            "keep":
                int(
                    (
                        g["case"]
                        ==
                        "KEEP"
                    ).sum()
                ),

            "expand":
                int(
                    (
                        g["case"]
                        ==
                        "EXPAND"
                    ).sum()
                ),

            "reduce":
                int(
                    (
                        g["case"]
                        ==
                        "REDUCE"
                    ).sum()
                ),
        }
    )


Q = pd.DataFrame(rows)

if len(Q) != 89:

    raise RuntimeError(
        f"Expected 89 TRAIN queries, got {len(Q)}"
    )


stat_cols = [
    "n_graphs",
    "n_nodes",
    "keep",
    "expand",
    "reduce",
]

X = (
    Q[
        stat_cols
    ]
    .to_numpy(
        dtype=np.float64
    )
)

total = X.sum(
    axis=0
)

target_ratio = (
    N_DEV_CLASSES
    /
    len(Q)
)

target = (
    total
    *
    target_ratio
)


# ============================================================
# DETERMINISTIC RANDOM SUBSET SEARCH
#
# No model metrics.
# No VAL.
# No TEST.
#
# Objective:
# hold out ~20% of graphs/nodes and each structural regime.
# ============================================================

rng = np.random.default_rng(
    SPLIT_SEED
)

best_obj = None
best_idx = None
best_stats = None

scale = np.maximum(
    target,
    1.0,
)


for _ in range(
    N_CANDIDATES
):

    idx = rng.choice(
        len(Q),
        size=N_DEV_CLASSES,
        replace=False,
    )

    stats = X[
        idx
    ].sum(
        axis=0
    )

    rel = (
        stats
        -
        target
    ) / scale

    obj = float(
        np.mean(
            rel ** 2
        )
    )

    if (
        best_obj is None
        or
        obj < best_obj
    ):

        best_obj = obj
        best_idx = np.sort(
            idx
        )

        best_stats = stats.copy()


dev_queries = set(
    Q.iloc[
        best_idx
    ][
        "query"
    ]
    .tolist()
)

Q["role"] = np.where(
    Q[
        "query"
    ].isin(
        dev_queries
    ),
    "DEV_UNSEEN",
    "INNER_TRAIN",
)


inner = df[
    ~df[
        "query"
    ].isin(
        dev_queries
    )
].copy()

dev = df[
    df[
        "query"
    ].isin(
        dev_queries
    )
].copy()


# ============================================================
# SAFETY ASSERTIONS
# ============================================================

assert set(
    inner["query"]
).isdisjoint(
    set(
        dev["query"]
    )
)

assert len(
    set(
        dev["query"]
    )
) == N_DEV_CLASSES

assert (
    len(inner)
    +
    len(dev)
    ==
    len(df)
)


# Original VAL is read ONLY here for an overlap assertion,
# not for split selection.
val = pd.read_csv(
    VAL_SRC
)

val_queries = set(
    val["query"]
    .astype(str)
)

assert set(
    df["query"]
).isdisjoint(
    val_queries
)


# ============================================================
# SAVE
# ============================================================

Q.to_csv(
    OUT
    / "query_assignment.csv",
    index=False,
)

inner.to_csv(
    OUT
    / "inner_train_graphs.csv",
    index=False,
)

dev.to_csv(
    OUT
    / "dev_unseen_graphs.csv",
    index=False,
)


def split_summary(g):

    return {
        "graphs":
            int(
                len(g)
            ),

        "queries":
            int(
                g[
                    "query"
                ].nunique()
            ),

        "nodes":
            int(
                g[
                    "num_nodes"
                ].sum()
            ),

        "keep":
            int(
                (
                    g["case"]
                    ==
                    "KEEP"
                ).sum()
            ),

        "expand":
            int(
                (
                    g["case"]
                    ==
                    "EXPAND"
                ).sum()
            ),

        "reduce":
            int(
                (
                    g["case"]
                    ==
                    "REDUCE"
                ).sum()
            ),
    }


manifest = {
    "name":
        "v5_pseudo_unseen_split_v1",

    "source":
        str(
            SRC.relative_to(
                ROOT
            )
        ),

    "source_sha256":
        sha256_file(
            SRC
        ),

    "split_seed":
        SPLIT_SEED,

    "candidate_subsets":
        N_CANDIDATES,

    "total_train_queries":
        int(
            len(Q)
        ),

    "dev_query_count":
        N_DEV_CLASSES,

    "target_ratio":
        target_ratio,

    "selection_objective":
        "mean squared relative deviation from target "
        "for graphs,nodes,KEEP,EXPAND,REDUCE; TRAIN only",

    "objective_value":
        best_obj,

    "inner_train":
        split_summary(
            inner
        ),

    "dev_unseen":
        split_summary(
            dev
        ),

    "dev_queries":
        sorted(
            dev_queries
        ),

    "original_val_query_overlap":
        0,

    "test_accessed":
        False,
}


manifest_path = (
    OUT
    / "manifest.json"
)

manifest_path.write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False,
    )
    +
    "\n"
)


files = [
    OUT
    / "query_assignment.csv",

    OUT
    / "inner_train_graphs.csv",

    OUT
    / "dev_unseen_graphs.csv",

    OUT
    / "manifest.json",
]

with open(
    OUT
    / "SHA256SUMS.txt",
    "w",
) as f:

    for p in files:

        f.write(
            f"{sha256_file(p)}  {p.name}\n"
        )


# ============================================================
# REPORT
# ============================================================

print("=" * 100)
print("V5 PSEUDO-UNSEEN SPLIT V1 — FROZEN")
print("=" * 100)

print(
    "Objective:",
    best_obj,
)

print()

for name, g in [
    (
        "FULL TRAIN",
        df,
    ),
    (
        "INNER TRAIN",
        inner,
    ),
    (
        "DEV UNSEEN",
        dev,
    ),
]:

    s = split_summary(
        g
    )

    print(name)

    for k, v in s.items():
        print(
            f"  {k:10s}: {v}"
        )

    print()


print("DEV / FULL ratios:")

for col in [
    "graphs",
    "nodes",
    "keep",
    "expand",
    "reduce",
]:

    full_v = split_summary(
        df
    )[col]

    dev_v = split_summary(
        dev
    )[col]

    print(
        f"  {col:10s}: "
        f"{dev_v / full_v:.4%}"
    )


print()
print(
    "DEV queries:"
)

for q in sorted(
    dev_queries
):
    print(
        " ",
        q
    )


print()
print(
    "Original VAL overlap:",
    0,
)

print(
    "TEST accessed:",
    False,
)

print()
print(
    "Manifest:",
    manifest_path,
)

print(
    "Manifest SHA256:",
    sha256_file(
        manifest_path
    ),
)
