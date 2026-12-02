import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from train_instance_relation_encoder_v1 import (
    GraphBundle, seed_everything
)
from train_instance_relation_encoder_v3 import (
    attach_targets, GraphDatasetV3, collate_v3
)
from train_instance_relation_encoder_v4 import (
    InstanceRelationEncoderV4,
    binary_pos_weight,
    train_epoch,
    evaluate,
)

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / (
    "generated/joint_semantic_counting_v2/"
    "p3_oof_v4_query_folds_v1/fold_assignment.csv"
)
OUT_ROOT = ROOT / (
    "outputs/joint_semantic_counting_v1/"
    "p3_oof_v4_v1"
)
ORIGINAL_CK = ROOT / (
    "outputs/instance_relation_encoder_v4/best_count.pt"
)

SEED = 42
MAX_EPOCHS = 20


def loader(bundle, ids, batch_size, shuffle=False):
    return DataLoader(
        GraphDatasetV3(bundle, ids),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_v3,
    )


def fold_statistics(bundle, ids, batch_size):
    """
    Fit normalization and loss weights only on selected
    training graphs. Restore raw edges from current
    normalized representation.
    """
    old_mean = np.asarray(bundle.edge_mean, dtype=np.float64)
    old_std = np.asarray(bundle.edge_std, dtype=np.float64)

    edge_sum = np.zeros(7, dtype=np.float64)
    edge_sum2 = np.zeros(7, dtype=np.float64)
    edge_n = 0

    actions = []
    edge_targets = []

    for batch in loader(bundle, ids, batch_size):
        e = batch["edge_features"].cpu().numpy()
        raw = e.astype(np.float64) * old_std + old_mean

        edge_sum += raw.sum(axis=0)
        edge_sum2 += (raw * raw).sum(axis=0)
        edge_n += len(raw)

        actions.append(
            batch["action_target"].cpu().numpy()
        )
        edge_targets.append(
            batch["edge_target"].cpu().numpy()
        )

    assert edge_n > 0
    actions = np.concatenate(actions)
    edge_targets = np.concatenate(edge_targets)

    mean = edge_sum / edge_n
    std = np.sqrt(
        np.maximum(edge_sum2 / edge_n - mean**2, 0)
    )
    std = np.maximum(std, 1e-6)

    _, _, reduce_w = binary_pos_weight(actions, 0)
    _, _, expand_w = binary_pos_weight(actions, 2)

    valid = edge_targets >= 0
    counts = np.bincount(
        edge_targets[valid].astype(np.int64),
        minlength=3,
    ).astype(np.float64)

    edge_w = np.sqrt(
        counts.sum() / (3.0 * np.maximum(counts, 1.0))
    )
    edge_w /= edge_w.mean()

    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "reduce_w": float(reduce_w),
        "expand_w": float(expand_w),
        "edge_w": edge_w.astype(np.float32),
        "edge_count": int(edge_n),
    }


def apply_statistics(bundle, stats):
    bundle.edge_mean = stats["mean"]
    bundle.edge_std = stats["std"]

    bundle.edge_features = (
        (bundle.edge_features_raw - stats["mean"])
        / stats["std"]
    ).astype(np.float32)


def make_model(args, bundle, device):
    return InstanceRelationEncoderV4(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        edge_input_dim=bundle.edge_features.shape[1],
    ).to(device)


def train_model(bundle, train_ids, dev_ids,
                args, epochs, device, seed):
    seed_everything(seed)

    stats = fold_statistics(
        bundle, train_ids, args.batch_size
    )
    apply_statistics(bundle, stats)

    tr_loader = loader(
        bundle, train_ids, args.batch_size, True
    )

    dev_loader = (
        loader(bundle, dev_ids, args.batch_size)
        if dev_ids is not None else None
    )

    model = make_model(args, bundle, device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=1e-4,
    )

    rw = torch.tensor(
        stats["reduce_w"], device=device
    )
    ew = torch.tensor(
        stats["expand_w"], device=device
    )
    edge_w = torch.tensor(
        stats["edge_w"], device=device
    )

    best_epoch = None
    best_mae = float("inf")

    for epoch in range(1, epochs + 1):
        train_epoch(
            model, tr_loader, optimizer, device,
            rw, ew, edge_w, args
        )

        if dev_loader is not None:
            metrics, _ = evaluate(
                model, dev_loader, device
            )
            mae = float(metrics["gt_mae"])

            if mae < best_mae:
                best_mae = mae
                best_epoch = epoch

            if epoch == 1 or epoch % 5 == 0:
                print(
                    f"epoch={epoch:02d} "
                    f"inner_MAE={mae:.6f} "
                    f"best_epoch={best_epoch}",
                    flush=True,
                )

        elif epoch == 1 or epoch % 5 == 0:
            print(
                f"refit epoch={epoch:02d}/{epochs}",
                flush=True,
            )

    return model, stats, best_epoch, best_mae


@torch.inference_mode()
def extract_holdout(model, bundle, ids, batch_size, device):
    model.eval()

    all_node_ids = []
    all_contrib = []
    graph_rows = []

    ds_loader = loader(bundle, ids, batch_size)
    offset = 0

    for batch in ds_loader:
        ngraphs = int(batch["gt_count"].numel())
        graph_ids = ids[offset:offset + ngraphs]

        output = model(
            batch["hs"].to(device),
            batch["edge_features"].to(device),
            batch["edge_index"].to(device),
        )

        r = (
            output["contribution"]
            .reshape(-1)
            .detach()
            .cpu()
            .numpy()
        )

        node_ids = np.concatenate([
            bundle.node_order[
                int(bundle.node_offsets[g]):
                int(bundle.node_offsets[g + 1])
            ]
            for g in graph_ids
        ]).astype(np.int64)

        assert len(node_ids) == len(r)

        all_node_ids.append(node_ids)
        all_contrib.append(r)

        for g in graph_ids:
            graph_rows.append(int(g))

        offset += ngraphs

    assert offset == len(ids)

    node_ids = np.concatenate(all_node_ids)
    r = np.concatenate(all_contrib).astype(np.float32)

    assert len(np.unique(node_ids)) == len(node_ids)
    assert np.isfinite(r).all()
    assert (r >= 0).all()

    graph_ids = np.array(graph_rows, dtype=np.int64)
    node_gids = np.asarray(
        bundle.node_graph_id, dtype=np.int64
    )[node_ids]

    predicted = np.bincount(
        node_gids, weights=r, minlength=bundle.num_graphs
    )

    return node_ids, r, pd.DataFrame({
        "graph_id": graph_ids,
        "oof_v4_count": predicted[graph_ids],
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fold", type=int, required=True)
    opts = p.parse_args()

    fold = opts.fold
    assert 0 <= fold < 5

    out = OUT_ROOT / f"fold_{fold}"
    if out.exists():
        raise SystemExit(
            f"STOP: output already exists: {out}"
        )

    print("=" * 65)
    print(f"P3 — OOF V4 FOLD {fold}")
    print("=" * 65, flush=True)

    assignment = pd.read_csv(
        MANIFEST
    ).sort_values("graph_id").reset_index(drop=True)

    assert len(assignment) == 3659
    assert np.array_equal(
        assignment["graph_id"].to_numpy(),
        np.arange(3659)
    )

    outer_tr = assignment.loc[
        assignment.oof_fold != fold, "graph_id"
    ].to_numpy(np.int64)

    outer_ho = assignment.loc[
        assignment.oof_fold == fold, "graph_id"
    ].to_numpy(np.int64)

    queries = (
        assignment["query"]
        .astype(str).str.strip().str.casefold().to_numpy()
    )

    files = assignment["file_name"].astype(str).to_numpy()

    assert not (
        set(queries[outer_tr]) & set(queries[outer_ho])
    )
    assert not (
        set(files[outer_tr]) & set(files[outer_ho])
    )

    ck = torch.load(
        ORIGINAL_CK, map_location="cpu", weights_only=False
    )
    stored = ck["args"]
    args = (
        SimpleNamespace(**stored)
        if isinstance(stored, dict)
        else stored
    )

    print("Original V4 batch_size:", args.batch_size)
    print("Original V4 lr:", args.lr)
    print("Training budget:", MAX_EPOCHS)

    bundle = GraphBundle("train")
    attach_targets(bundle)

    assert bundle.num_graphs == 3659
    assert len(bundle.nodes) == 190353

    if {"file_name", "query"}.issubset(
        bundle.graph_info.columns
    ):
        bi = bundle.graph_info.sort_values("graph_id")
        assert np.array_equal(
            bi["file_name"].astype(str).to_numpy(),
            files
        )

    inner_split = GroupShuffleSplit(
        n_splits=1, test_size=0.2,
        random_state=SEED + fold
    )

    it, iv = next(
        inner_split.split(
            outer_tr,
            groups=queries[outer_tr],
        )
    )

    inner_tr = outer_tr[it]
    inner_dev = outer_tr[iv]

    assert not (
        set(queries[inner_tr])
        & set(queries[inner_dev])
    )
    assert not (
        set(files[inner_tr])
        & set(files[inner_dev])
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(
        "outer_train:", len(outer_tr),
        "| outer_holdout:", len(outer_ho),
        "| inner_train:", len(inner_tr),
        "| inner_dev:", len(inner_dev),
        "| device:", device,
        flush=True,
    )

    print("\n[1] INNER EPOCH SELECTION", flush=True)

    _, _, selected_epoch, inner_mae = train_model(
        bundle, inner_tr, inner_dev,
        args, MAX_EPOCHS, device, SEED + fold
    )

    assert selected_epoch is not None

    print(
        "Selected epoch:", selected_epoch,
        "Inner MAE:", inner_mae,
        flush=True,
    )

    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n[2] REFIT OUTER TRAIN", flush=True)

    model, stats, _, _ = train_model(
        bundle, outer_tr, None,
        args, selected_epoch, device,
        SEED + fold
    )

    print("\n[3] OUTER HOLDOUT INFERENCE", flush=True)

    ids, contributions, graph_pred = extract_holdout(
        model, bundle, outer_ho,
        args.batch_size, device
    )

    assert len(graph_pred) == len(outer_ho)
    assert np.array_equal(
        graph_pred.graph_id.to_numpy(), outer_ho
    )

    expected_nodes = int(
        np.isin(bundle.node_graph_id, outer_ho).sum()
    )

    assert len(ids) == expected_nodes

    # The following GT-based metric is only an audit.
    # No outer-holdout metrics are used for model selection.
    gt = bundle.graph_info.sort_values(
        "graph_id"
    )["gt_count"].to_numpy(np.float64)

    mae = np.abs(
        graph_pred.oof_v4_count.to_numpy()
        - gt[outer_ho]
    ).mean()

    out.mkdir(parents=True, exist_ok=False)

    np.savez_compressed(
        out / "oof_node_contributions.npz",
        global_node_id=ids,
        structural_contribution=contributions,
    )

    graph_pred.to_csv(
        out / "oof_graph_predictions.csv", index=False
    )

    torch.save({
        "state_dict": model.cpu().state_dict(),
        "edge_mean": stats["mean"],
        "edge_std": stats["std"],
        "selected_epoch": selected_epoch,
        "fold": fold,
        "source_checkpoint": str(ORIGINAL_CK),
    }, out / "oof_v4_model.pt")

    (out / "protocol.json").write_text(
        json.dumps({
            "fold": fold,
            "outer_train_graphs": len(outer_tr),
            "outer_holdout_graphs": len(outer_ho),
            "inner_train_graphs": len(inner_tr),
            "inner_dev_graphs": len(inner_dev),
            "selected_epoch": selected_epoch,
            "inner_dev_mae": inner_mae,
            "outer_holdout_mae_audit": float(mae),
            "normalization": "fold_training_only",
            "loss_weights": "fold_training_only",
            "checkpoint_selection": "inner_train_holdout",
            "official_test_used": False,
        }, indent=2)
    )

    print("\n[4] INTEGRITY")
    print("OOF graphs:", len(outer_ho))
    print("OOF nodes:", len(ids))
    print("Outer holdout MAE (audit only):", round(float(mae), 6))
    print("Saved:", out)
    print("FOLD COMPLETE — NO FSC VAL/TEST")


if __name__ == "__main__":
    main()
