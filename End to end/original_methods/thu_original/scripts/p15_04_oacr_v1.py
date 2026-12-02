#!/usr/bin/env python3
"""P15-04 OACR-V1: TRAIN-only fitting, internal holdout, final VAL audit."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader


ROOT = Path(__file__).resolve().parents[1]

SUP = ROOT / "generated/fsc147_instance_set_supervision"

OUT = (
    ROOT / "outputs/joint_semantic_counting_v1/"
    "p15_04_oacr_v1_trainonly_pilot"
)

BASE = (
    ROOT / "outputs/joint_semantic_counting_v1/"
    "joint_v3_p12_locked_transfer_v1/"
    "p12_fsc_val_predictions.csv"
)

NODE_COLS = [
    "score", "content_score", "rest_score",
    "cx_norm", "cy_norm", "w_norm", "h_norm",
    "raw_query_index",
]

SEED = 1504


def paths(split):
    p = SUP / split
    return {
        "graphs": p / "relation_graph_images.csv",
        "nodes": p / "nodes.csv",
        "hidden": p / "decoder_hs_float32.npy",
        "members": p / "node_membership_csr.npz",
        "edges": p / "relation_graph_iou_gt0.npz",
    }


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True))
    os.replace(tmp, path)


def save_checkpoint(path, obj):
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def preflight():
    print("=" * 75, flush=True)
    print("P15-04 PREFLIGHT — TRAIN / VAL ONLY", flush=True)
    print("=" * 75, flush=True)

    info = {}

    for split in ("train", "val"):
        p = paths(split)

        for name, f in p.items():
            assert f.is_file(), (
                f"MISSING {split}/{name}: {f}"
            )

        g = pd.read_csv(p["graphs"])
        n = pd.read_csv(p["nodes"])

        required_g = {
            "graph_id", "file_name", "gt_count",
            "covered_gt_count", "unreachable_gt_count",
            "num_nodes",
        }

        required_n = {
            "global_node_id", "dataset_index",
            "inside_gt_count",
        } | set(NODE_COLS)

        assert required_g.issubset(g.columns), (
            f"{split} missing graph columns: "
            f"{required_g - set(g.columns)}"
        )

        assert required_n.issubset(n.columns), (
            f"{split} missing node columns: "
            f"{required_n - set(n.columns)}"
        )

        G, N = len(g), len(n)

        assert np.array_equal(
            g["graph_id"].to_numpy(int),
            np.arange(G),
        )

        assert np.array_equal(
            n["global_node_id"].to_numpy(int),
            np.arange(N),
        )

        node_graph = n["dataset_index"].to_numpy(int)

        assert np.array_equal(
            node_graph,
            np.repeat(
                np.arange(G),
                g["num_nodes"].to_numpy(int),
            ),
        ), "Node/graph ordering mismatch"

        hs = np.load(p["hidden"], mmap_mode="r")

        assert hs.shape == (N, 256), (
            split, hs.shape
        )

        with np.load(
            p["members"], allow_pickle=False
        ) as z:
            assert {
                "offsets", "gt_members"
            }.issubset(z.files)

            offsets = z["offsets"]
            members = z["gt_members"]

            assert len(offsets) == N + 1
            assert offsets[0] == 0
            assert offsets[-1] == len(members)

            assert np.array_equal(
                np.diff(offsets),
                n["inside_gt_count"].to_numpy(int),
            )

        with np.load(
            p["edges"], allow_pickle=False
        ) as z:
            assert {
                "edge_index", "edge_features",
                "node_graph_id",
            }.issubset(z.files)

            edge_index = z["edge_index"]
            edge_features = z["edge_features"]
            edge_graph = z["node_graph_id"]

            assert edge_index.shape == (
                2, len(edge_features)
            )

            assert edge_features.shape[1] == 7

            assert np.array_equal(
                edge_graph, node_graph
            )

            if edge_index.size:
                assert edge_index.min() >= 0
                assert edge_index.max() < N

            assert np.isfinite(edge_features).all()

        print(
            f"[{split.upper()}] PASS | "
            f"graphs={G} nodes={N} "
            f"edges={len(edge_features)}",
            flush=True,
        )

        print(
            f"[{split.upper()}] Hashing input files...",
            flush=True,
        )

        info[split] = {
            name: sha256(f)
            for name, f in p.items()
        }

    assert BASE.is_file(), (
        f"Missing frozen Joint VAL baseline: {BASE}"
    )

    info["baseline_val_sha256"] = sha256(BASE)

    print("P15-04 PREFLIGHT PASS", flush=True)

    return info


def split_train_files(g):
    filenames = (
        g["file_name"].astype(str).to_numpy()
    )

    unique = np.unique(filenames)

    rng = np.random.default_rng(SEED)

    shuffled = rng.permutation(unique)

    n_hold = max(
        1, round(len(unique) * 0.15)
    )

    hold_files = shuffled[:n_hold]

    hold = np.flatnonzero(
        np.isin(filenames, hold_files)
    )

    fit = np.flatnonzero(
        ~np.isin(filenames, hold_files)
    )

    assert len(fit) > 0
    assert len(hold) > 0

    assert not (
        set(filenames[fit]) &
        set(filenames[hold])
    ), "Train/holdout image leakage"

    return fit, hold


def load_split(split, fit_ids=None, norm=None):
    p = paths(split)

    g = pd.read_csv(p["graphs"])
    n = pd.read_csv(p["nodes"])

    N, G = len(n), len(g)

    ids = n["dataset_index"].to_numpy(
        np.int64
    )

    lengths = g["num_nodes"].to_numpy(
        np.int64
    )

    assert np.array_equal(
        ids,
        np.repeat(np.arange(G), lengths),
    )

    hs = np.load(
        p["hidden"], mmap_mode="r"
    )

    assert hs.shape == (N, 256)

    # Edge geometric features:
    # 0 = IoU
    # 1 = intersection_over_min
    # No GT-derived edge supervision is used.
    with np.load(
        p["edges"], allow_pickle=False
    ) as z:
        edge = z["edge_index"].astype(
            np.int64
        )

        ef = z["edge_features"].astype(
            np.float32
        )

    degree = np.zeros(N, np.float64)
    iou_sum = np.zeros(N, np.float64)
    iom_sum = np.zeros(N, np.float64)
    iou_max = np.zeros(N, np.float64)

    if edge.shape[1]:
        a, b = edge

        both = np.r_[a, b]

        degree = np.bincount(
            both, minlength=N
        ).astype(np.float64)

        iou_sum = np.bincount(
            both,
            weights=np.r_[ef[:, 0], ef[:, 0]],
            minlength=N,
        )

        iom_sum = np.bincount(
            both,
            weights=np.r_[ef[:, 1], ef[:, 1]],
            minlength=N,
        )

        np.maximum.at(
            iou_max, a, ef[:, 0]
        )

        np.maximum.at(
            iou_max, b, ef[:, 0]
        )

    f = n[NODE_COLS].to_numpy(
        np.float32
    )

    w = np.maximum(f[:, 5], 1e-6)
    h = np.maximum(f[:, 6], 1e-6)

    mean_score = (
        np.bincount(
            ids,
            weights=f[:, 0],
            minlength=G,
        )[ids]
        / np.maximum(lengths[ids], 1)
    )

    # Inference features: model outputs
    # and geometry only, no GT.
    extra = np.column_stack([
        f[:, :7],
        f[:, 7] / 899.0,
        np.log1p(lengths[ids]),
        np.log1p(degree),
        iou_sum / np.maximum(degree, 1),
        iom_sum / np.maximum(degree, 1),
        iou_max,
        w * h,
        np.log(w / h),
        mean_score,
    ]).astype(np.float32)

    assert np.isfinite(extra).all()

    # Normalization statistics fitted using
    # TRAIN-fit only, not TRAIN-holdout / VAL.
    if norm is None:
        assert split == "train"
        assert fit_ids is not None

        fit_mask = np.isin(
            ids,
            np.asarray(fit_ids, np.int64),
        )

        assert fit_mask.any()

        mu = extra[fit_mask].mean(axis=0)

        std = np.maximum(
            extra[fit_mask].std(axis=0),
            1e-3,
        )

        norm = {
            "mean": mu.tolist(),
            "std": std.tolist(),
        }

    x = np.clip(
        (
            extra -
            np.asarray(
                norm["mean"], np.float32
            )
        ) /
        np.asarray(
            norm["std"], np.float32
        ),
        -10,
        10,
    )

    # GT membership is used ONLY to create
    # fractional targets for training/audit.
    # It is NOT part of model inputs.
    with np.load(
        p["members"], allow_pickle=False
    ) as z:
        offsets = z["offsets"].astype(
            np.int64
        )

        members = z["gt_members"].astype(
            np.int64
        )

    cardinality = np.diff(offsets)

    assert np.array_equal(
        cardinality,
        n["inside_gt_count"].to_numpy(int),
    )

    node_ids = np.repeat(
        np.arange(N),
        cardinality,
    )

    gt = g["gt_count"].to_numpy(
        np.int64
    )

    gt_offsets = np.r_[
        0, np.cumsum(gt)
    ]

    member_graph = ids[node_ids]

    if len(members):
        assert (members >= 0).all()

        assert (
            members < gt[member_graph]
        ).all()

    global_gt = (
        gt_offsets[member_graph] +
        members
    )

    multiplicity = np.bincount(
        global_gt,
        minlength=int(gt.sum()),
    )

    responsibility = np.bincount(
        node_ids,
        weights=(
            1.0 / multiplicity[global_gt]
        ),
        minlength=N,
    ).astype(np.float32)

    covered = (
        g["covered_gt_count"]
        .to_numpy(np.float32)
    )

    allocated = np.bincount(
        ids,
        weights=responsibility,
        minlength=G,
    )

    assert np.allclose(
        allocated, covered, atol=1e-3
    ), "Fractional target conservation failed"

    assert np.allclose(
        gt.astype(float),
        covered + g[
            "unreachable_gt_count"
        ].to_numpy(float),
        atol=1e-5,
    )

    print(
        f"[LOAD {split}] "
        f"graphs={G} nodes={N} "
        f"targets>1="
        f"{int((responsibility > 1.00001).sum())}",
        flush=True,
    )

    return {
        "graphs": g,
        "hs": hs,
        "x": x,
        "y": responsibility,
        "gt": gt.astype(np.float32),
        "covered": covered,
        "counts": lengths,
        "norm": norm,
    }


class Graphs(Dataset):
    def __init__(self, data, indices):
        self.data = data

        self.indices = np.asarray(
            indices, dtype=int
        )

        self.offsets = np.r_[
            0,
            np.cumsum(data["counts"]),
        ]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        i = int(self.indices[idx])

        a = int(self.offsets[i])
        b = int(self.offsets[i + 1])

        d = self.data

        return (
            np.asarray(
                d["hs"][a:b],
                dtype=np.float32,
            ),
            d["x"][a:b],
            d["y"][a:b],
            d["gt"][i],
            d["covered"][i],
            i,
        )


def collate(items):
    return (
        torch.from_numpy(
            np.concatenate([
                p[0] for p in items
            ])
        ),
        torch.from_numpy(
            np.concatenate([
                p[1] for p in items
            ])
        ),
        torch.from_numpy(
            np.concatenate([
                p[2] for p in items
            ])
        ),
        torch.from_numpy(
            np.concatenate([
                np.full(
                    len(p[2]), j, np.int64
                )
                for j, p in enumerate(items)
            ])
        ),
        torch.tensor(
            [p[4] for p in items],
            dtype=torch.float32,
        ),
        np.array(
            [p[5] for p in items],
            dtype=np.int64,
        ),
    )


class OACR(nn.Module):
    def __init__(self, n_extra):
        super().__init__()

        self.h = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 64),
            nn.GELU(),
        )

        self.head = nn.Sequential(
            nn.Linear(64 + n_extra, 96),
            nn.GELU(),
            nn.Linear(96, 48),
            nn.GELU(),
            nn.Linear(48, 1),
        )

    def forward(self, hs, x):
        h = self.h(hs)

        z = torch.cat(
            [h, x], dim=1
        )

        return F.softplus(
            self.head(z)
        ).flatten()


def make_loader(
    data, indices, batch_size,
    shuffle=False, seed=SEED,
):
    gen = torch.Generator().manual_seed(
        seed
    )

    return DataLoader(
        Graphs(data, indices),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=gen,
        num_workers=0,
        collate_fn=collate,
    )


def predict(
    model, data, indices,
    device, batch_size,
):
    model.eval()

    graph_indices = []
    predictions = []

    dl = make_loader(
        data, indices, batch_size
    )

    with torch.inference_mode():
        for (
            hs, x, target,
            group, covered, orig
        ) in dl:

            values = model(
                hs.to(device),
                x.to(device),
            )

            counts = torch.zeros(
                len(orig),
                device=device,
            ).index_add_(
                0,
                group.to(device),
                values,
            )

            predictions.extend(
                counts.cpu().numpy().tolist()
            )

            graph_indices.extend(
                orig.tolist()
            )

    return (
        np.asarray(
            graph_indices, dtype=int
        ),
        np.asarray(
            predictions, dtype=float
        ),
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--preflight",
        action="store_true",
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    assert args.epochs > 0
    assert args.batch_size > 0

    files = preflight()

    if args.preflight:
        return

    assert torch.cuda.is_available(), (
        "CUDA unavailable. "
        "Preflight can still run on CPU."
    )

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    device = torch.device("cuda")

    graph_meta = pd.read_csv(
        paths("train")["graphs"]
    )

    fit, hold = split_train_files(
        graph_meta
    )

    if args.smoke:
        fit = fit[:32]
        hold = hold[:16]

    data = load_split(
        "train", fit_ids=fit
    )

    assert np.array_equal(
        graph_meta["graph_id"].to_numpy(int),
        data["graphs"]["graph_id"].to_numpy(int),
    )

    print(
        f"[SPLIT] TRAIN-fit={len(fit)} "
        f"TRAIN-holdout={len(hold)} "
        f"image-disjoint=PASS",
        flush=True,
    )

    config = {
        "seed": SEED,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "smoke": args.smoke,
        "input_hashes": files,
        "split_hash": hashlib.sha256(
            fit.tobytes() + hold.tobytes()
        ).hexdigest(),
    }

    target = OUT / (
        "smoke" if args.smoke else "full"
    )

    contract_path = (
        target / "contract.json"
    )

    if target.exists():
        assert args.resume, (
            f"Output already exists. "
            f"Use --resume: {target}"
        )

        assert contract_path.is_file()

        assert (
            json.loads(
                contract_path.read_text()
            ) == config
        ), "Resume contract mismatch"

    else:
        target.mkdir(
            parents=True,
            exist_ok=False,
        )

        write_json(
            contract_path, config
        )

        write_json(
            target / "fit_normalization.json",
            data["norm"],
        )

    model = OACR(
        data["x"].shape[1]
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        weight_decay=1e-4,
    )

    last_path = target / "last.pt"
    best_path = target / "best.pt"

    start_epoch = 0
    best_mae = float("inf")

    if last_path.is_file():
        ckpt = torch.load(
            last_path,
            map_location="cpu",
            weights_only=False,
        )

        model.load_state_dict(
            ckpt["model"]
        )

        optimizer.load_state_dict(
            ckpt["optimizer"]
        )

        start_epoch = int(
            ckpt["epoch"]
        )

        best_mae = float(
            ckpt["best_mae"]
        )

        print(
            f"[RESUME] epoch={start_epoch} "
            f"best_holdout_MAE={best_mae:.6f}",
            flush=True,
        )

    for epoch in range(
        start_epoch, args.epochs
    ):
        model.train()

        losses = []

        dl = make_loader(
            data,
            fit,
            args.batch_size,
            shuffle=True,
            seed=SEED + epoch,
        )

        for (
            hs, x, target,
            group, covered, orig
        ) in dl:

            hs = hs.to(device)
            x = x.to(device)
            target = target.to(device)
            group = group.to(device)
            covered = covered.to(device)

            values = model(hs, x)

            count = torch.zeros(
                len(orig),
                device=device,
            ).index_add_(
                0, group, values
            )

            node_loss = F.smooth_l1_loss(
                torch.log1p(values),
                torch.log1p(target),
                beta=0.2,
            )

            graph_loss = F.smooth_l1_loss(
                torch.log1p(count),
                torch.log1p(covered),
                beta=0.2,
            )

            loss = (
                node_loss +
                0.8 * graph_loss
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(), 5.0
            )

            optimizer.step()

            losses.append(
                float(loss.detach().cpu())
            )

        idx, pred = predict(
            model,
            data,
            hold,
            device,
            args.batch_size,
        )

        holdout_mae = float(
            np.mean(
                np.abs(
                    pred - data["gt"][idx]
                )
            )
        )

        print(
            f"EPOCH {epoch+1:02d}/"
            f"{args.epochs} "
            f"loss={np.mean(losses):.5f} "
            f"TRAIN-holdout_MAE="
            f"{holdout_mae:.6f}",
            flush=True,
        )

        if holdout_mae < best_mae:
            best_mae = holdout_mae

            save_checkpoint(
                best_path,
                {
                    "model": {
                        k: v.detach()
                        .cpu().clone()
                        for k, v in
                        model.state_dict().items()
                    },
                    "epoch": epoch + 1,
                    "holdout_mae": holdout_mae,
                    "norm": data["norm"],
                    "contract": config,
                },
            )

        save_checkpoint(
            last_path,
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "best_mae": best_mae,
            },
        )

    if args.smoke:
        print(
            "P15-04 SMOKE PASS — "
            "TRAIN only, no VAL evaluation",
            flush=True,
        )
        return

    # Restore output directory after training-loop Tensor shadowing.
    target = contract_path.parent

    final_path = (
        target / "val_predictions.csv"
    )

    if final_path.is_file():
        assert args.resume

        print(
            "VAL predictions already exist. "
            "Skipping repeat evaluation.",
            flush=True,
        )
        return

    assert best_path.is_file()

    ckpt = torch.load(
        best_path,
        map_location="cpu",
        weights_only=False,
    )

    model.load_state_dict(
        ckpt["model"]
    )

    val = load_split(
        "val",
        norm=data["norm"],
    )

    idx, pred = predict(
        model,
        val,
        np.arange(len(val["gt"])),
        device,
        args.batch_size,
    )

    assert np.array_equal(
        idx,
        np.arange(len(val["gt"])),
    )

    ref = pd.read_csv(
        BASE
    ).sort_values(
        "graph_id"
    ).reset_index(drop=True)

    assert np.array_equal(
        ref["graph_id"].to_numpy(int),
        idx,
    )

    gt = val["gt"].astype(float)

    assert np.allclose(
        ref["gt_count"].to_numpy(float),
        gt,
        rtol=0,
        atol=1e-6,
    )

    v4 = ref[
        "v4_count"
    ].to_numpy(float)

    joint = ref[
        "p11_joint_semrisk_count"
    ].to_numpy(float)

    assert np.isfinite(pred).all()
    assert (pred >= 0).all()

    print("\n" + "=" * 75)
    print("P15-04 — FSC147 VAL RESULTS")
    print("=" * 75)

    for name, values in [
        ("V4", v4),
        ("Joint V3.2", joint),
        ("OACR V1", pred),
    ]:
        error = values - gt

        mae = np.mean(
            np.abs(error)
        )

        rmse = np.sqrt(
            np.mean(error ** 2)
        )

        print(
            f"{name:15s} "
            f"MAE={mae:.6f} "
            f"RMSE={rmse:.6f}",
            flush=True,
        )

    result = pd.DataFrame({
        "graph_id": idx,
        "gt_count": gt,
        "v4": v4,
        "joint_v32": joint,
        "oacr_v1": pred,
    })

    tmp = final_path.with_name(
        final_path.name + ".tmp"
    )

    result.to_csv(
        tmp, index=False
    )

    os.replace(
        tmp, final_path
    )

    write_json(
        target / "audit.json",
        {
            "best_train_holdout_mae": best_mae,
            "oacr_val_mae": float(
                np.mean(
                    np.abs(pred - gt)
                )
            ),
            "joint_val_mae": float(
                np.mean(
                    np.abs(joint - gt)
                )
            ),
            "test_used": False,
            "selection_split": (
                "internal TRAIN holdout"
            ),
        },
    )

    print(
        "\nP15-04 COMPLETE",
        flush=True,
    )


if __name__ == "__main__":
    main()
