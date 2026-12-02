import argparse
import json
from pathlib import Path

import numpy as np
import torch
import open_clip


# ============================================================
# ATTRIBUTE BANK
# ============================================================

ATTRIBUTES = [
    # semantic / function
    "an animal",
    "a bird",
    "a living creature",
    "a plant or plant-related object",
    "food",
    "fruit",
    "meat or animal food",
    "a man-made object",
    "furniture",
    "clothing",
    "a container",
    "packaging",
    "medicine",
    "a vehicle or riding object",

    # shape
    "round or circular",
    "cylindrical",
    "long and narrow",
    "flat",
    "box-shaped",
    "irregular organic shape",

    # material / appearance
    "made of paper or cardboard",
    "made of plastic",
    "made of metal",
    "soft or fabric-like",
    "organic or biological material",
    "has a shell",
    "has feathers",

    # size / usage
    "usually small enough to hold in one hand",
    "usually larger than a human hand",
    "commonly found indoors",
    "commonly found outdoors",
]


def normalize(x, axis=-1, eps=1e-12):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.clip(n, eps, None)


def encode_texts(model, tokenizer, texts, device):
    """
    Prompt ensemble for semantic stability.
    """
    templates = [
        "{}",
        "this concept is {}",
        "this object is {}",
        "a visual example of something that is {}",
    ]

    feats = []

    with torch.no_grad():
        for text in texts:
            prompts = [
                t.format(text)
                for t in templates
            ]

            tokens = tokenizer(prompts).to(device)

            f = model.encode_text(tokens)
            f = f / f.norm(dim=-1, keepdim=True)

            f = f.mean(dim=0)
            f = f / f.norm()

            feats.append(f.cpu().numpy())

    return normalize(np.stack(feats))


class AttributeTreeBuilder:

    def __init__(
        self,
        labels,
        label_features,
        attribute_features,
        attribute_names,
    ):
        self.labels = labels
        self.label_features = label_features
        self.attribute_features = attribute_features
        self.attribute_names = attribute_names

        # similarity[label, attribute]
        self.attr_scores = (
            label_features @ attribute_features.T
        )

        self.counter = 0

    def choose_split(self, indices, used_attributes):
        """
        Chọn attribute tạo separation tốt và tránh split quá lệch.

        score =
            separation
            *
            balance

        separation:
            difference giữa mean của 2 nhóm.

        balance:
            ưu tiên split tương đối cân bằng.
        """

        best = None

        n = len(indices)

        for attr_idx, attr_name in enumerate(
            self.attribute_names
        ):
            if attr_idx in used_attributes:
                continue

            values = self.attr_scores[
                indices,
                attr_idx
            ]

            # thử threshold median
            threshold = float(
                np.median(values)
            )

            left_mask = values >= threshold
            right_mask = ~left_mask

            n_left = int(left_mask.sum())
            n_right = int(right_mask.sum())

            if n_left == 0 or n_right == 0:
                continue

            left_values = values[left_mask]
            right_values = values[right_mask]

            separation = abs(
                float(left_values.mean())
                - float(right_values.mean())
            )

            balance = (
                2.0
                * min(n_left, n_right)
                / n
            )

            quality = (
                separation
                * balance
            )

            candidate = {
                "attr_idx": attr_idx,
                "attribute": attr_name,
                "threshold": threshold,
                "quality": quality,
                "separation": separation,
                "balance": balance,
                "left_mask": left_mask,
                "right_mask": right_mask,
            }

            if (
                best is None
                or quality > best["quality"]
            ):
                best = candidate

        return best

    def fallback_split(self, indices):
        """
        Fallback deterministic split nếu hết attribute.
        """
        half = len(indices) // 2

        return (
            indices[:half],
            indices[half:]
        )

    def build(
        self,
        indices,
        depth=0,
        used_attributes=None,
    ):

        if used_attributes is None:
            used_attributes = set()

        node_id = self.counter
        self.counter += 1

        node = {
            "id": node_id,
            "depth": depth,
            "size": len(indices),
            "labels": [
                self.labels[i]
                for i in indices
            ],
        }

        if len(indices) == 1:
            node["leaf"] = True
            node["label"] = self.labels[
                indices[0]
            ]
            return node

        node["leaf"] = False

        split = self.choose_split(
            indices,
            used_attributes,
        )

        if split is None:

            left_idx, right_idx = (
                self.fallback_split(indices)
            )

            node["split_attribute"] = "fallback"
            node["split_quality"] = 0.0

            next_used = set(
                used_attributes
            )

        else:

            values = self.attr_scores[
                indices,
                split["attr_idx"]
            ]

            left_idx = [
                indices[i]
                for i in range(len(indices))
                if split["left_mask"][i]
            ]

            right_idx = [
                indices[i]
                for i in range(len(indices))
                if split["right_mask"][i]
            ]

            node["split_attribute"] = (
                split["attribute"]
            )

            node["threshold"] = float(
                split["threshold"]
            )

            node["split_quality"] = float(
                split["quality"]
            )

            node["separation"] = float(
                split["separation"]
            )

            node["balance"] = float(
                split["balance"]
            )

            next_used = set(
                used_attributes
            )

            next_used.add(
                split["attr_idx"]
            )

        node["left"] = self.build(
            left_idx,
            depth + 1,
            next_used,
        )

        node["right"] = self.build(
            right_idx,
            depth + 1,
            next_used,
        )

        return node


def tree_text(
    node,
    prefix="",
    branch="ROOT",
):

    lines = []

    if node["leaf"]:

        lines.append(
            f"{prefix}{branch}── "
            f"{node['label']}"
        )

        return lines

    attr = node.get(
        "split_attribute",
        "?"
    )

    q = node.get(
        "split_quality",
        0.0
    )

    lines.append(
        f"{prefix}{branch}── "
        f"Node {node['id']} "
        f"[n={node['size']}] "
        f"SPLIT BY: {attr} "
        f"(q={q:.4f})"
    )

    lines += tree_text(
        node["left"],
        prefix + "    ",
        "YES"
    )

    lines += tree_text(
        node["right"],
        prefix + "    ",
        "NO"
    )

    return lines


def collect_paths(
    node,
    path=None,
    out=None,
):

    if path is None:
        path = []

    if out is None:
        out = {}

    if node["leaf"]:

        out[node["label"]] = (
            path.copy()
        )

        return out

    split = node.get(
        "split_attribute"
    )

    collect_paths(
        node["left"],
        path + [{
            "attribute": split,
            "decision": "YES",
            "sibling_labels":
                node["right"]["labels"],
        }],
        out,
    )

    collect_paths(
        node["right"],
        path + [{
            "attribute": split,
            "decision": "NO",
            "sibling_labels":
                node["left"]["labels"],
        }],
        out,
    )

    return out


def main(args):

    # --------------------------------------------------------
    # Read labels
    # --------------------------------------------------------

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

    print("Labels:", len(labels))
    print(", ".join(labels))
    print()

    # --------------------------------------------------------
    # OpenCLIP
    # --------------------------------------------------------

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    model_name = (
        "ViT-B-32-quickgelu"
    )

    model, _, _ = (
        open_clip.create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = (
        open_clip.get_tokenizer(
            model_name
        )
    )

    model.eval()

    print("Encoding labels...")

    label_features = encode_texts(
        model,
        tokenizer,
        labels,
        device,
    )

    print(
        "Encoding attributes:",
        len(ATTRIBUTES)
    )

    attribute_features = encode_texts(
        model,
        tokenizer,
        ATTRIBUTES,
        device,
    )

    # --------------------------------------------------------
    # Tree
    # --------------------------------------------------------

    builder = AttributeTreeBuilder(
        labels,
        label_features,
        attribute_features,
        ATTRIBUTES,
    )

    tree = builder.build(
        list(range(len(labels)))
    )

    paths = collect_paths(tree)

    output = {
        "metadata": {
            "num_labels": len(labels),
            "model": model_name,
            "pretrained": "openai",
            "tree_type":
                "interpretable_attribute_binary_tree",
            "num_attributes":
                len(ATTRIBUTES),
        },

        "attributes": ATTRIBUTES,

        "tree": tree,

        "paths": paths,
    }

    out_json = Path(
        args.out_json
    )

    out_txt = Path(
        args.out_txt
    )

    out_json.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        out_json,
        "w"
    ) as f:

        json.dump(
            output,
            f,
            indent=2
        )

    lines = tree_text(tree)

    with open(
        out_txt,
        "w"
    ) as f:

        f.write(
            "\n".join(lines)
        )

    print()
    print("=" * 90)
    print("ATTRIBUTE-BASED BINARY TREE")
    print("=" * 90)

    print(
        "\n".join(lines)
    )

    print()
    print("Saved JSON:", out_json)
    print("Saved TXT :", out_txt)


if __name__ == "__main__":

    p = argparse.ArgumentParser()

    p.add_argument(
        "--ann",
        required=True
    )

    p.add_argument(
        "--out-json",
        default=(
            "generated/presence/"
            "val_attribute_tree.json"
        )
    )

    p.add_argument(
        "--out-txt",
        default=(
            "generated/presence/"
            "val_attribute_tree.txt"
        )
    )

    main(p.parse_args())
