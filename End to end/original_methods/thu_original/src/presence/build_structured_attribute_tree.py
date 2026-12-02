import argparse
import json
from pathlib import Path


# ============================================================
# Structured semantic / visual attributes
#
# Đây là prototype ontology cho 30 VAL labels.
# Không dùng ảnh VAL để định nghĩa profile.
# ============================================================

PROFILES = {
    "ant": {
        "domain": "animal",
        "subtype": "insect",
        "form": "organic",
        "shape": "elongated",
        "size": "tiny",
        "material": "biological",
    },

    "bird": {
        "domain": "animal",
        "subtype": "bird",
        "form": "organic",
        "shape": "irregular",
        "size": "medium",
        "material": "biological",
    },

    "book": {
        "domain": "manmade",
        "subtype": "paper_object",
        "form": "object",
        "shape": "rectangular_flat",
        "size": "medium",
        "material": "paper",
    },

    "bottle cap": {
        "domain": "manmade",
        "subtype": "container_part",
        "form": "object",
        "shape": "round",
        "size": "small",
        "material": "metal_or_plastic",
    },

    "bullet": {
        "domain": "manmade",
        "subtype": "small_tool_object",
        "form": "object",
        "shape": "cylindrical",
        "size": "small",
        "material": "metal",
    },

    "camel": {
        "domain": "animal",
        "subtype": "mammal",
        "form": "organic",
        "shape": "quadruped",
        "size": "large",
        "material": "biological",
    },

    "chair": {
        "domain": "manmade",
        "subtype": "furniture",
        "form": "object",
        "shape": "structured",
        "size": "large",
        "material": "mixed",
    },

    "chicken wing": {
        "domain": "food",
        "subtype": "meat",
        "form": "organic_food",
        "shape": "irregular",
        "size": "small",
        "material": "biological",
    },

    "donut": {
        "domain": "food",
        "subtype": "snack",
        "form": "prepared_food",
        "shape": "ring",
        "size": "small",
        "material": "food",
    },

    "donut holder": {
        "domain": "manmade",
        "subtype": "food_accessory",
        "form": "object",
        "shape": "structured",
        "size": "medium",
        "material": "mixed",
    },

    "flamingo": {
        "domain": "animal",
        "subtype": "bird",
        "form": "organic",
        "shape": "long_legged_bird",
        "size": "large",
        "material": "biological",
    },

    "flower": {
        "domain": "plant",
        "subtype": "flower",
        "form": "organic",
        "shape": "radial",
        "size": "small",
        "material": "biological",
    },

    "flower pot": {
        "domain": "manmade",
        "subtype": "container",
        "form": "object",
        "shape": "pot",
        "size": "medium",
        "material": "rigid",
    },

    "grape": {
        "domain": "food",
        "subtype": "fruit",
        "form": "organic_food",
        "shape": "small_round",
        "size": "small",
        "material": "biological",
    },

    "horse": {
        "domain": "animal",
        "subtype": "mammal",
        "form": "organic",
        "shape": "quadruped",
        "size": "large",
        "material": "biological",
    },

    "kiwi": {
        "domain": "food",
        "subtype": "fruit",
        "form": "organic_food",
        "shape": "oval",
        "size": "small",
        "material": "biological",
    },

    "milk carton": {
        "domain": "manmade",
        "subtype": "container",
        "form": "packaging",
        "shape": "box",
        "size": "medium",
        "material": "paper",
    },

    "oyster": {
        "domain": "animal",
        "subtype": "shellfish",
        "form": "organic",
        "shape": "shell",
        "size": "small",
        "material": "biological_shell",
    },

    "oyster shell": {
        "domain": "natural_object",
        "subtype": "shell",
        "form": "natural_object",
        "shape": "shell",
        "size": "small",
        "material": "shell",
    },

    "package of fresh cut fruit": {
        "domain": "food",
        "subtype": "fruit_package",
        "form": "packaged_food",
        "shape": "container",
        "size": "medium",
        "material": "mixed",
    },

    "peach": {
        "domain": "food",
        "subtype": "fruit",
        "form": "organic_food",
        "shape": "round",
        "size": "small",
        "material": "biological",
    },

    "pill": {
        "domain": "manmade",
        "subtype": "medicine",
        "form": "object",
        "shape": "round_or_capsule",
        "size": "tiny",
        "material": "pharmaceutical",
    },

    "polka dot": {
        "domain": "pattern",
        "subtype": "visual_pattern",
        "form": "pattern",
        "shape": "repeated_round",
        "size": "variable",
        "material": "none",
    },

    "prawn cracker": {
        "domain": "food",
        "subtype": "snack",
        "form": "prepared_food",
        "shape": "round_or_irregular",
        "size": "small",
        "material": "food",
    },

    "sausage": {
        "domain": "food",
        "subtype": "meat",
        "form": "prepared_food",
        "shape": "cylindrical",
        "size": "small",
        "material": "food",
    },

    "seagull": {
        "domain": "animal",
        "subtype": "bird",
        "form": "organic",
        "shape": "bird",
        "size": "medium",
        "material": "biological",
    },

    "shallot": {
        "domain": "food",
        "subtype": "vegetable",
        "form": "organic_food",
        "shape": "bulb",
        "size": "small",
        "material": "biological",
    },

    "shirt": {
        "domain": "manmade",
        "subtype": "clothing",
        "form": "object",
        "shape": "flat_flexible",
        "size": "medium",
        "material": "fabric",
    },

    "skateboard": {
        "domain": "manmade",
        "subtype": "riding_object",
        "form": "object",
        "shape": "long_flat",
        "size": "large",
        "material": "mixed",
    },

    "toilet paper roll": {
        "domain": "manmade",
        "subtype": "household_paper",
        "form": "object",
        "shape": "cylindrical",
        "size": "medium",
        "material": "paper",
    },
}


# Feature priority:
# Semantic concepts trước, appearance sau.
FEATURE_PRIORITY = {
    "domain": 5.0,
    "subtype": 4.0,
    "form": 3.0,
    "shape": 2.0,
    "material": 1.5,
    "size": 1.0,
}


class TreeBuilder:
    def __init__(self, labels):
        self.labels = labels
        self.node_id = 0

    def candidate_splits(self, labels, used):
        candidates = []

        for feature, priority in FEATURE_PRIORITY.items():
            values = sorted({
                PROFILES[label][feature]
                for label in labels
            })

            if len(values) <= 1:
                continue

            for value in values:
                key = (feature, value)

                if key in used:
                    continue

                yes = [
                    x for x in labels
                    if PROFILES[x][feature] == value
                ]

                no = [
                    x for x in labels
                    if PROFILES[x][feature] != value
                ]

                if not yes or not no:
                    continue

                n = len(labels)

                balance = (
                    2.0 * min(len(yes), len(no)) / n
                )

                # Preference semantic hierarchy + balanced split.
                score = priority * balance

                candidates.append({
                    "feature": feature,
                    "value": value,
                    "yes": yes,
                    "no": no,
                    "balance": balance,
                    "priority": priority,
                    "score": score,
                })

        return candidates

    def build(self, labels, depth=0, used=None):
        if used is None:
            used = set()

        nid = self.node_id
        self.node_id += 1

        node = {
            "id": nid,
            "depth": depth,
            "size": len(labels),
            "labels": labels.copy(),
        }

        if len(labels) == 1:
            node["leaf"] = True
            node["label"] = labels[0]
            return node

        candidates = self.candidate_splits(
            labels,
            used,
        )

        if not candidates:
            # Should rarely happen.
            mid = len(labels) // 2

            node["leaf"] = False
            node["feature"] = "fallback"
            node["value"] = "fallback"

            node["yes"] = self.build(
                labels[:mid],
                depth + 1,
                used,
            )

            node["no"] = self.build(
                labels[mid:],
                depth + 1,
                used,
            )

            return node

        # highest score
        split = max(
            candidates,
            key=lambda x: (
                x["score"],
                x["balance"],
            )
        )

        node["leaf"] = False
        node["feature"] = split["feature"]
        node["value"] = split["value"]
        node["split_score"] = split["score"]
        node["balance"] = split["balance"]

        next_used = set(used)
        next_used.add(
            (
                split["feature"],
                split["value"],
            )
        )

        node["yes"] = self.build(
            split["yes"],
            depth + 1,
            next_used,
        )

        node["no"] = self.build(
            split["no"],
            depth + 1,
            next_used,
        )

        return node


def pretty(node, prefix="", branch="ROOT"):
    if node["leaf"]:
        return [
            f"{prefix}{branch}── {node['label']}"
        ]

    if node["feature"] == "fallback":
        title = "fallback split"
    else:
        title = (
            f"{node['feature']} == {node['value']}"
        )

    lines = [
        f"{prefix}{branch}── "
        f"Node {node['id']} "
        f"[n={node['size']}] "
        f"SPLIT: {title}"
    ]

    lines += pretty(
        node["yes"],
        prefix + "    ",
        "YES",
    )

    lines += pretty(
        node["no"],
        prefix + "    ",
        "NO",
    )

    return lines


def collect_paths(node, path=None, out=None):
    if path is None:
        path = []

    if out is None:
        out = {}

    if node["leaf"]:
        out[node["label"]] = path.copy()
        return out

    predicate = {
        "node_id": node["id"],
        "feature": node["feature"],
        "value": node["value"],
    }

    collect_paths(
        node["yes"],
        path + [{
            **predicate,
            "decision": "YES",
            "sibling_labels":
                node["no"]["labels"],
        }],
        out,
    )

    collect_paths(
        node["no"],
        path + [{
            **predicate,
            "decision": "NO",
            "sibling_labels":
                node["yes"]["labels"],
        }],
        out,
    )

    return out


def main(args):
    with open(args.ann) as f:
        ann = json.load(f)

    labels = [
        x["name"]
        for x in sorted(
            ann["categories"],
            key=lambda x: int(x["id"]),
        )
    ]

    print("Annotation labels:", len(labels))

    missing = [
        x for x in labels
        if x not in PROFILES
    ]

    extra = [
        x for x in PROFILES
        if x not in labels
    ]

    if missing:
        raise RuntimeError(
            f"Missing profiles: {missing}"
        )

    if extra:
        print(
            "WARNING extra profiles:",
            extra
        )

    builder = TreeBuilder(labels)

    tree = builder.build(labels)

    paths = collect_paths(tree)

    output = {
        "metadata": {
            "tree_type":
                "structured_attribute_binary_tree",
            "num_labels": len(labels),
            "manual_attribute_prototype": True,
        },
        "feature_priority":
            FEATURE_PRIORITY,
        "profiles":
            PROFILES,
        "tree":
            tree,
        "paths":
            paths,
    }

    out_json = Path(args.out_json)
    out_txt = Path(args.out_txt)

    out_json.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(out_json, "w") as f:
        json.dump(
            output,
            f,
            indent=2,
        )

    lines = pretty(tree)

    with open(out_txt, "w") as f:
        f.write(
            "\n".join(lines)
        )

    print()
    print("=" * 90)
    print("STRUCTURED ATTRIBUTE TREE")
    print("=" * 90)

    print("\n".join(lines))

    print()
    print("Saved JSON:", out_json)
    print("Saved TXT :", out_txt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--ann",
        required=True,
    )

    p.add_argument(
        "--out-json",
        default=(
            "generated/presence/"
            "val_structured_tree.json"
        ),
    )

    p.add_argument(
        "--out-txt",
        default=(
            "generated/presence/"
            "val_structured_tree.txt"
        ),
    )

    main(p.parse_args())
