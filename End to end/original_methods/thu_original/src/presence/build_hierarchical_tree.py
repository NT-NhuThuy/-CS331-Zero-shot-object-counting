import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import open_clip


# ------------------------------------------------------------
# Utils
# ------------------------------------------------------------

def normalize(x, axis=-1, eps=1e-12):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.clip(n, eps, None)


def centroid(X):
    c = X.mean(axis=0)
    return normalize(c)


def avg_pairwise_cosine(X):
    if len(X) <= 1:
        return 1.0

    S = X @ X.T
    mask = ~np.eye(len(X), dtype=bool)
    return float(S[mask].mean())


def fallback_pca_split(indices, features):
    """
    Fallback nếu cosine 2-means bị collapse thành một group.
    Split bằng projection lên principal direction rồi cắt median.
    """
    X = features[indices]
    Xc = X - X.mean(axis=0, keepdims=True)

    _, _, vh = np.linalg.svd(Xc, full_matrices=False)
    direction = vh[0]

    proj = Xc @ direction
    order = np.argsort(proj)

    cut = len(order) // 2

    left_local = order[:cut]
    right_local = order[cut:]

    left = [indices[i] for i in left_local]
    right = [indices[i] for i in right_local]

    return left, right


def binary_cosine_split(indices, features, max_iter=100):
    """
    Deterministic spherical 2-means.

    Initialization:
      chọn cặp label xa nhau nhất trong node làm 2 seed.
    """
    if len(indices) == 2:
        return [indices[0]], [indices[1]]

    X = features[indices]

    S = X @ X.T
    np.fill_diagonal(S, np.inf)

    seed_a, seed_b = np.unravel_index(
        np.argmin(S),
        S.shape
    )

    c1 = X[seed_a].copy()
    c2 = X[seed_b].copy()

    old_assign = None

    for _ in range(max_iter):
        s1 = X @ c1
        s2 = X @ c2

        assign = s1 >= s2

        # collapse
        if assign.all() or (~assign).all():
            return fallback_pca_split(
                indices,
                features
            )

        if old_assign is not None and np.array_equal(
            assign,
            old_assign
        ):
            break

        old_assign = assign.copy()

        c1 = centroid(X[assign])
        c2 = centroid(X[~assign])

    left = [
        indices[i]
        for i in range(len(indices))
        if assign[i]
    ]

    right = [
        indices[i]
        for i in range(len(indices))
        if not assign[i]
    ]

    if not left or not right:
        return fallback_pca_split(
            indices,
            features
        )

    return left, right


# ------------------------------------------------------------
# Tree
# ------------------------------------------------------------

class TreeBuilder:
    def __init__(self, labels, features):
        self.labels = labels
        self.features = features
        self.node_counter = 0

    def build(self, indices, depth=0):
        node_id = self.node_counter
        self.node_counter += 1

        X = self.features[indices]

        node = {
            "id": node_id,
            "depth": depth,
            "size": len(indices),
            "labels": [
                self.labels[i]
                for i in indices
            ],
            "cohesion": avg_pairwise_cosine(X),
        }

        # Leaf
        if len(indices) == 1:
            node["leaf"] = True
            node["label"] = self.labels[indices[0]]
            return node

        node["leaf"] = False

        left_idx, right_idx = binary_cosine_split(
            indices,
            self.features
        )

        c_left = centroid(
            self.features[left_idx]
        )
        c_right = centroid(
            self.features[right_idx]
        )

        node["split_centroid_similarity"] = float(
            c_left @ c_right
        )

        node["left"] = self.build(
            left_idx,
            depth + 1
        )

        node["right"] = self.build(
            right_idx,
            depth + 1
        )

        return node


def tree_to_text(node, prefix="", branch="ROOT"):
    lines = []

    if node["leaf"]:
        lines.append(
            f"{prefix}{branch}── {node['label']}"
        )
        return lines

    labels_preview = ", ".join(node["labels"][:5])

    if len(node["labels"]) > 5:
        labels_preview += ", ..."

    lines.append(
        f"{prefix}{branch}── "
        f"Node {node['id']} "
        f"[n={node['size']}, "
        f"cohesion={node['cohesion']:.3f}] "
        f"{{{labels_preview}}}"
    )

    lines += tree_to_text(
        node["left"],
        prefix + "    ",
        "L"
    )

    lines += tree_to_text(
        node["right"],
        prefix + "    ",
        "R"
    )

    return lines


def collect_leaf_paths(node, path=None, ancestors=None, out=None):
    if path is None:
        path = []
    if ancestors is None:
        ancestors = []
    if out is None:
        out = {}

    if node["leaf"]:
        out[node["label"]] = {
            "path": path.copy(),
            "ancestors": ancestors.copy(),
        }
        return out

    collect_leaf_paths(
        node["left"],
        path + ["L"],
        ancestors + [{
            "node_id": node["id"],
            "side": "L",
            "sibling_labels": node["right"]["labels"],
        }],
        out
    )

    collect_leaf_paths(
        node["right"],
        path + ["R"],
        ancestors + [{
            "node_id": node["id"],
            "side": "R",
            "sibling_labels": node["left"]["labels"],
        }],
        out
    )

    return out


def build_hierarchical_neighbors(tree, labels, features):
    """
    Với mỗi leaf:
      Level 1 = sibling subtree gần leaf nhất
      Level 2 = sibling subtree của parent kế tiếp
      ...
    Trong cùng level, xếp label theo cosine similarity với target.
    """
    paths = collect_leaf_paths(tree)

    label_to_idx = {
        x: i
        for i, x in enumerate(labels)
    }

    rows = []
    exported = {}

    for target in labels:
        target_idx = label_to_idx[target]
        target_feat = features[target_idx]

        ancestors = paths[target]["ancestors"]

        levels = []

        # ancestors đang root -> leaf
        # reverse để level 1 là gần leaf nhất
        for level, info in enumerate(
            reversed(ancestors),
            start=1
        ):
            sibling_labels = info["sibling_labels"]

            scored = []

            for c in sibling_labels:
                score = float(
                    target_feat
                    @ features[label_to_idx[c]]
                )

                scored.append((c, score))

            scored.sort(
                key=lambda x: x[1],
                reverse=True
            )

            level_info = {
                "level": level,
                "node_id": info["node_id"],
                "confounders": [
                    {
                        "label": c,
                        "similarity": s,
                    }
                    for c, s in scored
                ],
            }

            levels.append(level_info)

            for rank, (c, s) in enumerate(
                scored,
                start=1
            ):
                rows.append({
                    "target": target,
                    "level": level,
                    "rank_in_level": rank,
                    "confounder": c,
                    "cosine_similarity": s,
                })

        exported[target] = {
            "path": paths[target]["path"],
            "levels": levels,
        }

    return exported, rows


# ------------------------------------------------------------
# OpenCLIP text features
# ------------------------------------------------------------

def encode_labels(labels, device):
    available = set(open_clip.list_models())

    if "ViT-B-32-quickgelu" in available:
        model_name = "ViT-B-32-quickgelu"
    else:
        model_name = "ViT-B-32"

    print("OpenCLIP model:", model_name)
    print("Pretrained    : openai")

    model, _, _ = open_clip.create_model_and_transforms(
        model_name,
        pretrained="openai",
        device=device,
    )

    tokenizer = open_clip.get_tokenizer(
        model_name
    )

    model.eval()

    # Prompt ensemble cho ổn định hơn dùng raw label đơn lẻ
    templates = [
        "a photo of a {}",
        "a close-up photo of a {}",
        "an image of a {}",
        "the object {}",
    ]

    all_features = []

    with torch.no_grad():
        for label in labels:
            prompts = [
                t.format(label)
                for t in templates
            ]

            tokens = tokenizer(
                prompts
            ).to(device)

            feat = model.encode_text(tokens)
            feat = feat / feat.norm(
                dim=-1,
                keepdim=True
            )

            feat = feat.mean(dim=0)
            feat = feat / feat.norm()

            all_features.append(
                feat.cpu().numpy()
            )

    features = np.stack(all_features)
    features = normalize(features)

    return model_name, features


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main(args):
    with open(args.ann) as f:
        data = json.load(f)

    categories = sorted(
        data["categories"],
        key=lambda x: int(x["id"])
    )

    labels = [
        c["name"]
        for c in categories
    ]

    print("Number of labels:", len(labels))
    print("Labels:")
    print(", ".join(labels))
    print()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model_name, features = encode_labels(
        labels,
        device
    )

    builder = TreeBuilder(
        labels,
        features
    )

    tree = builder.build(
        list(range(len(labels)))
    )

    neighbors, rows = build_hierarchical_neighbors(
        tree,
        labels,
        features
    )

    output = {
        "metadata": {
            "num_labels": len(labels),
            "embedding_model": model_name,
            "pretrained": "openai",
            "algorithm": "recursive spherical 2-means",
            "source_annotation": args.ann,
        },
        "tree": tree,
        "targets": neighbors,
    }

    out_json = Path(args.out_json)
    out_txt = Path(args.out_txt)
    out_csv = Path(args.out_csv)

    out_json.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(out_json, "w") as f:
        json.dump(
            output,
            f,
            indent=2
        )

    lines = tree_to_text(tree)

    with open(out_txt, "w") as f:
        f.write("\n".join(lines))

    with open(
        out_csv,
        "w",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "target",
                "level",
                "rank_in_level",
                "confounder",
                "cosine_similarity",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("=" * 80)
    print("BINARY LABEL TREE")
    print("=" * 80)

    print("\n".join(lines))

    print()
    print("=" * 80)
    print("OUTPUT")
    print("=" * 80)

    print("Tree JSON :", out_json)
    print("Tree TXT  :", out_txt)
    print("Pairs CSV :", out_csv)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--ann",
        required=True
    )

    p.add_argument(
        "--out-json",
        default="generated/presence/val_label_tree.json"
    )

    p.add_argument(
        "--out-txt",
        default="generated/presence/val_label_tree.txt"
    )

    p.add_argument(
        "--out-csv",
        default="generated/presence/val_tree_confounders.csv"
    )

    main(p.parse_args())
