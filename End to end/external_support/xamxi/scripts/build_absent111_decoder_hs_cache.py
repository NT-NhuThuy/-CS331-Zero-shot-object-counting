#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd


ROOT = Path(".").resolve()

SUP = (
    ROOT /
    "generated/fsc147_instance_set_supervision_absent111/val"
)

FEATURE = (
    ROOT /
    "outputs/fsc147_instance_reasoning_features_absent111/"
    "val/threshold_023"
)

NODES_PATH = (
    SUP /
    "nodes.csv"
)

OUT = (
    SUP /
    "decoder_hs_float32.npy"
)


nodes = pd.read_csv(
    NODES_PATH
)

print("=" * 100)
print("ABSENT111 DECODER-HS CONSOLIDATION")
print("=" * 100)

print("Nodes:", len(nodes))
print("Columns:", list(nodes.columns))

required = {
    "source_shard",
    "shard_embedding_index",
    "global_node_id",
}

missing = (
    required
    -
    set(nodes.columns)
)

if missing:
    raise RuntimeError(
        f"Missing node columns: {sorted(missing)}"
    )


# ------------------------------------------------------------
# global_node_id must describe exact final row ordering.
# ------------------------------------------------------------

gid = (
    nodes["global_node_id"]
    .to_numpy(
        dtype=np.int64
    )
)

assert np.array_equal(
    gid,
    np.arange(
        len(nodes),
        dtype=np.int64,
    ),
), "nodes.csv is not ordered by global_node_id"


out = np.lib.format.open_memmap(
    OUT,
    mode="w+",
    dtype=np.float32,
    shape=(
        len(nodes),
        256,
    ),
)


for shard_name, g in nodes.groupby(
    "source_shard",
    sort=False,
):

    emb_path = (
        FEATURE /
        f"{shard_name}_embeddings.npy"
    )

    if not emb_path.exists():
        raise FileNotFoundError(
            emb_path
        )

    emb = np.load(
        emb_path,
        mmap_mode="r",
    )

    if (
        emb.ndim != 2
        or
        emb.shape[1] != 256
    ):
        raise RuntimeError(
            f"Bad embedding shape: "
            f"{emb_path} -> {emb.shape}"
        )

    src_idx = (
        g[
            "shard_embedding_index"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    dst_idx = (
        g[
            "global_node_id"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    if src_idx.min() < 0:
        raise RuntimeError(
            f"Negative shard index in {shard_name}"
        )

    if src_idx.max() >= len(emb):
        raise RuntimeError(
            f"Embedding index OOB in {shard_name}: "
            f"{src_idx.max()} >= {len(emb)}"
        )

    out[
        dst_idx
    ] = (
        emb[
            src_idx
        ]
        .astype(
            np.float32,
            copy=False,
        )
    )

    print(
        f"{shard_name:24s} "
        f"nodes={len(g):5d} "
        f"embedding_rows={len(emb):5d}"
    )


out.flush()

check = np.load(
    OUT,
    mmap_mode="r",
)

assert check.shape == (
    6940,
    256,
)

assert np.isfinite(
    check
).all()

print()
print("Output:", OUT)
print("Shape :", check.shape)
print("Finite:", bool(np.isfinite(check).all()))

print()
print(
    "ABSENT111 DECODER-HS CACHE: PASS"
)
