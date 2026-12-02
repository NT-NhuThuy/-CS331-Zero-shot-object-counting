import argparse
import json
import pandas as pd


def weighted_attribute_similarity(a, b, profiles, weights):
    pa = profiles[a]
    pb = profiles[b]

    same = 0.0
    total = 0.0

    for feature, weight in weights.items():
        total += weight

        if pa.get(feature) == pb.get(feature):
            same += weight

    if total == 0:
        return 0.0

    return same / total


def get_hierarchical_confounders(
    target,
    tree_data,
    k=3,
):
    paths = tree_data["paths"]
    profiles = tree_data["profiles"]

    weights = tree_data.get(
        "feature_priority",
        {
            "domain": 5.0,
            "subtype": 4.0,
            "form": 3.0,
            "shape": 2.0,
            "material": 1.5,
            "size": 1.0,
        }
    )

    if target not in paths:
        raise KeyError(
            f"Target '{target}' not found in tree."
        )

    path = paths[target]

    candidates = []
    seen = set()

    # path is ROOT -> LEAF
    # reverse it so level 1 = nearest sibling
    for level, step in enumerate(
        reversed(path),
        start=1,
    ):
        sibling_labels = step["sibling_labels"]

        level_candidates = []

        for label in sibling_labels:
            if label == target:
                continue

            if label in seen:
                continue

            sim = weighted_attribute_similarity(
                target,
                label,
                profiles,
                weights,
            )

            level_candidates.append({
                "label": label,
                "tree_level": level,
                "attribute_similarity": sim,
                "split_feature": step["feature"],
                "split_value": step["value"],
            })

        # within same tree level:
        # more attribute-similar = more likely confounder
        level_candidates.sort(
            key=lambda x: x["attribute_similarity"],
            reverse=True,
        )

        for item in level_candidates:
            seen.add(item["label"])
            candidates.append(item)

    return candidates[:k]


def main(args):
    df = pd.read_csv(args.pairs)

    with open(args.tree) as f:
        tree_data = json.load(f)

    new_rows = []

    for _, row in df.iterrows():
        target = row["target"]

        conf = get_hierarchical_confounders(
            target,
            tree_data,
            k=args.k,
        )

        conf_names = [
            x["label"]
            for x in conf
        ]

        conf_levels = [
            str(x["tree_level"])
            for x in conf
        ]

        conf_sims = [
            f"{x['attribute_similarity']:.4f}"
            for x in conf
        ]

        r = row.to_dict()

        r["confounders"] = "|".join(
            conf_names
        )

        r["confounder_levels"] = "|".join(
            conf_levels
        )

        r["confounder_attribute_similarity"] = "|".join(
            conf_sims
        )

        new_rows.append(r)

    out = pd.DataFrame(new_rows)
    out.to_csv(args.out, index=False)

    # ----------------------------------------------------
    # Confounder Recall@K for hard negatives
    # ----------------------------------------------------

    neg = out[
        out["gt_presence"] == 0
    ].copy()

    neg["scene_retrieved"] = neg.apply(
        lambda r:
            r["scene_class"]
            in str(r["confounders"]).split("|"),
        axis=1,
    )

    recall = (
        neg["scene_retrieved"].mean()
        if len(neg)
        else 0.0
    )

    print("=" * 70)
    print("HIERARCHICAL CONFOUNDER RETRIEVAL")
    print("=" * 70)

    print("Pairs:", len(out))
    print("Hard negatives:", len(neg))
    print(
        f"Confounder Recall@{args.k}:",
        round(recall, 4),
    )

    print()
    print("Examples:")

    print(
        neg[[
            "scene_class",
            "target",
            "confounders",
            "confounder_levels",
        ]]
        .head(20)
        .to_string(index=False)
    )

    print()
    print("Saved:", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument(
        "--pairs",
        required=True,
    )

    p.add_argument(
        "--tree",
        required=True,
    )

    p.add_argument(
        "--out",
        required=True,
    )

    p.add_argument(
        "--k",
        type=int,
        default=3,
    )

    main(p.parse_args())
