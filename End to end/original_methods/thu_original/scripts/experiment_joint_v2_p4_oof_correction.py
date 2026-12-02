import json
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch import nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "outputs/joint_semantic_counting_v1"

TRAIN_DIR = BASE / "joint_v2_fsc_train_features_v1"
VAL_DIR = BASE / "joint_v1_fsc_val_failure_audit_v1"
OUT = BASE / "joint_v2_p4_oof_node_correction_v1"

SEED = 42
CAP = 0.15
LR = 0.001
WEIGHT_DECAY = 0.001
MAX_EPOCHS = 50
PATIENCE = 10
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

if OUT.exists():
    raise SystemExit(f"STOP: output exists: {OUT}")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if DEVICE.type == "cuda":
    torch.cuda.manual_seed_all(SEED)


def load_split(split):
    if split == "train":
        folder = TRAIN_DIR
        csv_name = "frozen_train_graph_predictions.csv"
        npz_name = "frozen_train_node_scores.npz"
    else:
        folder = VAL_DIR
        csv_name = "development_graph_diagnostics.csv"
        npz_name = "frozen_node_scores.npz"

    graph = pd.read_csv(
        folder / csv_name
    ).sort_values("graph_id").reset_index(drop=True)

    with np.load(folder / npz_name) as z:
        gid = z["node_graph_id"].astype(np.int64)
        ids = z["global_node_id"].astype(np.int64)
        raw = z["raw_query_index"].astype(np.int64)
        s = z["semantic_score"].astype(np.float32)
        r = z["structural_contribution"].astype(np.float32)

    G = len(graph)
    N = len(gid)

    assert np.array_equal(
        graph["graph_id"].to_numpy(), np.arange(G)
    )
    assert np.array_equal(ids, np.arange(N))
    assert ((gid >= 0) & (gid < G)).all()
    assert ((raw >= 0) & (raw < 900)).all()
    assert np.isfinite(s).all()
    assert np.isfinite(r).all()

    if split == "train":
        native = graph["baseline_count"].to_numpy(float)
        v4 = graph["v4_frozen_count"].to_numpy(float)
        gt = graph["gt_count"].to_numpy(float)
    else:
        native = graph["native"].to_numpy(float)
        v4 = graph["v4"].to_numpy(float)
        gt = graph["gt"].to_numpy(float)


    # P4: replace TRAIN-only structural contributions with
    # P3 cross-fitted, query-disjoint OOF predictions.
    # Validation continues to use full-train frozen V4.
    if split == "train":
        oof_dir = BASE / "p3_oof_v4_v1/assembled_oof_v1"

        oof_graph = pd.read_csv(
            oof_dir / "oof_train_graph_predictions.csv"
        ).sort_values("graph_id").reset_index(drop=True)

        with np.load(
            oof_dir / "oof_train_node_contributions.npz",
            allow_pickle=False
        ) as z:
            oof_ids = z["global_node_id"].astype(np.int64)
            oof_gid = z["node_graph_id"].astype(np.int64)
            oof_raw = z["raw_query_index"].astype(np.int64)
            oof_fold = z["oof_fold"].astype(np.int64)
            oof_r = z["oof_structural_contribution"].astype(
                np.float32
            )

        assert len(oof_graph) == G == 3659
        assert len(oof_r) == N == 190353

        assert np.array_equal(
            oof_graph["graph_id"].to_numpy(), np.arange(G)
        )
        assert np.array_equal(oof_ids, ids)
        assert np.array_equal(oof_gid, gid)
        assert np.array_equal(oof_raw, raw)

        assert np.array_equal(
            oof_fold,
            oof_graph["oof_fold"].to_numpy(np.int64)[gid]
        )

        assert np.allclose(
            oof_graph["gt_count"].to_numpy(float),
            gt, rtol=0, atol=0
        )
        assert np.allclose(
            oof_graph["baseline_count"].to_numpy(float),
            native, rtol=0, atol=0
        )
        assert np.allclose(
            oof_graph["v4_frozen_count"].to_numpy(float),
            v4, rtol=0, atol=1e-3
        )

        assert np.isfinite(oof_r).all()
        assert (oof_r >= 0).all()

        oof_v4 = oof_graph[
            "oof_v4_count"
        ].to_numpy(np.float64)

        reconstruction = np.bincount(
            gid, weights=oof_r, minlength=G
        )

        assert np.max(
            np.abs(reconstruction - oof_v4)
        ) < 1e-3

        print(
            "P4 TRAIN SOURCE: OOF V4",
            "graphs=", G,
            "nodes=", N,
            "folds=", len(np.unique(oof_fold)),
            flush=True,
        )

        # Both structural-only and joint feature builders below
        # now use the OOF structural predictions.
        r = oof_r
        v4 = oof_v4
    else:
        print(
            "P4 VAL SOURCE: original frozen full-train V4",
            flush=True,
        )

    assert np.array_equal(
        np.bincount(gid, minlength=G),
        native.astype(np.int64)
    )
    assert np.max(np.abs(
        np.bincount(gid, weights=r, minlength=G) - v4
    )) < 0.001

    node_file = (
        ROOT
        / "generated/fsc147_instance_set_supervision"
        / split
        / "nodes.csv"
    )

    cols = [
        "global_node_id", "raw_query_index",
        "score", "content_score", "rest_score",
        "x0", "y0", "x1", "y1",
    ]

    nodes = pd.read_csv(
        node_file, usecols=cols
    ).sort_values("global_node_id").reset_index(drop=True)

    assert len(nodes) == N
    assert np.array_equal(nodes["global_node_id"], ids)
    assert np.array_equal(nodes["raw_query_index"], raw)

    score = nodes["score"].to_numpy(float)
    content = nodes["content_score"].to_numpy(float)
    rest = nodes["rest_score"].to_numpy(float)

    width = np.maximum(
        nodes["x1"].to_numpy(float)
        - nodes["x0"].to_numpy(float),
        1e-6
    )
    height = np.maximum(
        nodes["y1"].to_numpy(float)
        - nodes["y0"].to_numpy(float),
        1e-6
    )

    # All features are prediction-derived.
    # No GT memberships or structural target labels.
    structural = np.column_stack([
        r,
        score,
        content,
        rest,
        score - rest,
        np.log1p(width * height),
        np.log(width / height),
        np.log1p(native[gid]),
        np.log1p(np.maximum(v4[gid], 0)),
        r / (1 + np.maximum(v4[gid], 0)),
    ])

    count = np.bincount(gid, minlength=G)
    sum_s = np.bincount(gid, weights=s, minlength=G)
    sum_sr = np.bincount(gid, weights=s*r, minlength=G)
    sum_r = np.bincount(gid, weights=r, minlength=G)

    mean_s = sum_s / np.maximum(count, 1)
    weighted_s = sum_sr / np.maximum(sum_r, 1e-8)

    frac_low = np.bincount(
        gid,
        weights=(s < 0.5).astype(float),
        minlength=G
    ) / np.maximum(count, 1)

    semantic = np.column_stack([
        s,
        1 - s,
        s * r,
        mean_s[gid],
        weighted_s[gid],
        frac_low[gid],
    ])

    assert np.isfinite(structural).all()
    assert np.isfinite(semantic).all()

    groups = (
        graph["query"]
        .astype(str)
        .str.strip()
        .str.casefold()
        .to_numpy()
    )

    return {
        "graph": graph,
        "gid": gid,
        "r": r,
        "gt": gt,
        "v4": v4,
        "native": native,
        "groups": groups,
        "structural": structural,
        "joint": np.column_stack([structural, semantic]),
    }


class NodeCorrection(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # Initial prediction equals frozen V4.
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, r, gid, baseline, cap):
        correction = (
            cap
            * r
            * torch.tanh(self.net(x).squeeze(-1))
        )

        graph_delta = torch.zeros_like(baseline)
        graph_delta.index_add_(0, gid, correction)

        return torch.clamp(
            baseline + graph_delta,
            min=0
        )


def make_tensors(data, scaler, branch):
    x = scaler.transform(
        data[branch]
    ).astype(np.float32)

    return {
        "x": torch.from_numpy(x).to(DEVICE),
        "r": torch.from_numpy(
            data["r"]
        ).to(DEVICE),
        "gid": torch.from_numpy(
            data["gid"]
        ).to(DEVICE),
        "v4": torch.tensor(
            data["v4"], dtype=torch.float32,
            device=DEVICE
        ),
        "gt": torch.tensor(
            data["gt"], dtype=torch.float32,
            device=DEVICE
        ),
    }


def predict(model, t):
    return model(
        t["x"],
        t["r"],
        t["gid"],
        t["v4"],
        CAP
    )


def loss_function(pred, t, selected):
    error = pred[selected] - t["gt"][selected]

    # Robust count error, moderated for large counts.
    robust = (
        torch.sqrt(error.square() + 1.0) - 1.0
    ) / torch.sqrt(t["gt"][selected] + 1.0)

    relative_change = (
        torch.abs(pred[selected] - t["v4"][selected])
        / (1.0 + t["v4"][selected])
    )

    return (
        robust.mean()
        + 0.02 * relative_change.mean()
    )


def fit_branch(train, val, branch, inner_tr, inner_dev):
    print(f"\n[{branch.upper()}]")

    # Inner-split normalization only uses training queries.
    node_train = np.isin(
        train["gid"], inner_tr
    )

    inner_scaler = StandardScaler()
    inner_scaler.fit(
        train[branch][node_train]
    )

    t = make_tensors(train, inner_scaler, branch)

    torch.manual_seed(SEED)

    model = NodeCorrection(
        train[branch].shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    best_mae = float("inf")
    best_epoch = 1
    epochs_without_improvement = 0

    print("Selecting epoch on inner held-out queries")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        pred = predict(model, t)
        loss = loss_function(pred, t, inner_tr)

        loss.backward()
        optimizer.step()

        model.eval()

        with torch.inference_mode():
            dev_pred = predict(model, t)

            dev_mae = torch.mean(
                torch.abs(
                    dev_pred[inner_dev]
                    - t["gt"][inner_dev]
                )
            ).item()

        if dev_mae < best_mae - 1e-6:
            best_mae = dev_mae
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % 10 == 0:
            print(
                f" epoch={epoch:2d}"
                f" train_loss={loss.item():.5f}"
                f" inner_val_MAE={dev_mae:.5f}"
            )

        if epochs_without_improvement >= PATIENCE:
            break

    print(
        "Selected epoch:", best_epoch,
        "| inner validation MAE:", round(best_mae, 6)
    )

    # Refit from scratch with the selected epoch count,
    # using all FSC TRAIN graphs.
    full_scaler = StandardScaler()
    full_scaler.fit(train[branch])

    full_t = make_tensors(train, full_scaler, branch)

    torch.manual_seed(SEED)
    model = NodeCorrection(
        train[branch].shape[1]
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY,
    )

    all_graphs = np.arange(len(train["gt"]))

    print("Refitting on full FSC TRAIN")

    for epoch in range(1, best_epoch + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)

        pred = predict(model, full_t)
        loss = loss_function(pred, full_t, all_graphs)

        loss.backward()
        optimizer.step()

    # Evaluate FSC VAL only after training is fixed.
    val_t = make_tensors(val, full_scaler, branch)

    model.eval()

    with torch.inference_mode():
        predictions = (
            predict(model, val_t)
            .cpu()
            .numpy()
            .astype(np.float64)
        )

    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()

    state = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
    }

    return predictions, {
        "state": state,
        "scaler_mean": full_scaler.mean_,
        "scaler_scale": full_scaler.scale_,
        "best_epoch": best_epoch,
        "inner_dev_mae": best_mae,
        "input_dim": train[branch].shape[1],
    }


def report(name, pred, gt):
    e = pred - gt

    mae = np.mean(np.abs(e))
    rmse = np.sqrt(np.mean(e * e))
    bias = np.mean(e)

    print(
        f"{name:24s}"
        f" MAE={mae:.6f}"
        f" RMSE={rmse:.6f}"
        f" Bias={bias:+.6f}"
    )


def bootstrap_by_query(delta, groups):
    unique, inverse = np.unique(
        groups, return_inverse=True
    )

    k = len(unique)
    sums = np.bincount(
        inverse, weights=delta, minlength=k
    )
    counts = np.bincount(
        inverse, minlength=k
    )

    rng = np.random.default_rng(SEED)
    samples = rng.integers(
        0, k, size=(3000, k)
    )

    boot = (
        sums[samples].sum(axis=1)
        / counts[samples].sum(axis=1)
    )

    return np.quantile(boot, [0.025, 0.975])


def main():
    print("=" * 70)
    print("JOINT V2-P4 — NODE-LEVEL SEMANTIC CORRECTION")
    print("Device:", DEVICE)
    print("=" * 70)

    train = load_split("train")
    val = load_split("val")

    assert len(train["gt"]) == 3659
    assert len(val["gt"]) == 1286
    assert train["structural"].shape[1] == 10
    assert train["joint"].shape[1] == 16

    train_queries = set(train["groups"])
    val_queries = set(val["groups"])

    assert not train_queries.intersection(val_queries), (
        "TRAIN/VAL query overlap detected"
    )

    print("TRAIN graphs:", len(train["gt"]))
    print("VAL graphs:", len(val["gt"]))
    print("TRAIN queries:", len(train_queries))
    print("VAL queries:", len(val_queries))

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEED
    )

    inner_tr, inner_dev = next(
        splitter.split(
            np.arange(len(train["gt"])),
            groups=train["groups"]
            # Note: rows must correspond to graph IDs.
        )
    )

    # GroupShuffleSplit above must operate on graphs,
    # not node-level feature rows.
    assert len(train["groups"]) == len(train["gt"])
    assert not (
        set(train["groups"][inner_tr])
        & set(train["groups"][inner_dev])
    )

    print(
        "Inner train/dev graphs:",
        len(inner_tr), "/", len(inner_dev)
    )

    struct_pred, struct_ck = fit_branch(
        train, val, "structural",
        inner_tr, inner_dev
    )

    joint_pred, joint_ck = fit_branch(
        train, val, "joint",
        inner_tr, inner_dev
    )

    gt = val["gt"]
    v4 = val["v4"]

    print("\n" + "=" * 70)
    print("P4 — FSC VAL DEVELOPMENT RESULTS")
    print("=" * 70)

    report("CountGD native", val["native"], gt)
    report("Frozen V4", v4, gt)
    report("Structural-only P2", struct_pred, gt)
    report("Structural+A3 P2", joint_pred, gt)

    ae_v4 = np.abs(v4 - gt)
    ae_struct = np.abs(struct_pred - gt)
    ae_joint = np.abs(joint_pred - gt)

    print("\n[INCREMENTAL COMPARISON]")

    for name, delta in [
        ("Joint minus Structural", ae_joint - ae_struct),
        ("Joint minus V4", ae_joint - ae_v4),
    ]:
        lo, hi = bootstrap_by_query(
            delta, val["groups"]
        )

        print(
            f"{name}:"
            f" deltaMAE={delta.mean():+.6f}"
            f" CI=[{lo:+.6f}, {hi:+.6f}]"
        )

    print("\n[COUNT RANGES]")

    for name, mask in [
        ("1-10", (gt >= 1) & (gt <= 10)),
        ("11-50", (gt > 10) & (gt <= 50)),
        ("51-100", (gt > 50) & (gt <= 100)),
        (">100", gt > 100),
    ]:
        print(
            f"{name:7s} n={mask.sum():4d}"
            f" V4={ae_v4[mask].mean():.4f}"
            f" Struct={ae_struct[mask].mean():.4f}"
            f" Joint={ae_joint[mask].mean():.4f}"
        )

    OUT.mkdir(parents=True, exist_ok=False)

    predictions = val["graph"][[
        "graph_id", "file_name", "query"
    ]].copy()

    predictions["gt_count"] = gt
    predictions["native_count"] = val["native"]
    predictions["v4_count"] = v4
    predictions["p4_struct_count"] = struct_pred
    predictions["p4_joint_count"] = joint_pred

    predictions.to_csv(
        OUT / "p4_fsc_val_predictions.csv",
        index=False
    )

    torch.save(
        {
            "structural": struct_ck,
            "joint": joint_ck,
            "cap": CAP,
            "seed": SEED,
            "architecture": "node_residual_mlp_64_32",
        },
        OUT / "p4_models.pt"
    )

    protocol = {
        "name": "joint_v2_p4_oof",
        "status": "exploratory_development",
        "train_graphs": 3659,
        "val_graphs": 1286,
        "seed": SEED,
        "cap": CAP,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "model_selection": "inner_FSC_TRAIN_query_group_holdout",
        "outer_evaluation": "FSC_VAL_development",
        "frozen_v4_train_predictions_in_sample": False,
        "train_structural_source": "P3_five_fold_OOF_V4",
        "val_structural_source": "full_train_frozen_V4",
        "inner_selection_limitation":
            "OOF base models can have trained on inner-dev labels",
        "evaluation_limitation":
            "FSC VAL previously used in V4 selection and research development",
        "official_test_accessed_by_this_script": False,
    }

    (OUT / "protocol.json").write_text(
        json.dumps(protocol, indent=2)
    )

    print("\nSAVED:", OUT)
    print("P4 COMPLETE — NO OFFICIAL TEST")


if __name__ == "__main__":
    main()
