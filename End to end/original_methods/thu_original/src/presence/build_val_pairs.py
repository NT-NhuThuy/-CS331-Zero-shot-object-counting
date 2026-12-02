import argparse
import csv
import json
import random
from collections import Counter, defaultdict

import torch
import open_clip


def main(args):
    random.seed(args.seed)

    with open(args.ann) as f:
        data = json.load(f)

    id_to_name = {
        int(c["id"]): c["name"]
        for c in data["categories"]
    }

    image_info = {
        int(x["id"]): x
        for x in data["images"]
    }

    # Determine scene/main class of each image
    image_categories = defaultdict(list)

    for ann in data["annotations"]:
        image_categories[int(ann["image_id"])].append(
            int(ann["category_id"])
        )

    scene_class = {}
    multi_category = 0

    for image_id, cats in image_categories.items():
        counts = Counter(cats)

        if len(counts) > 1:
            multi_category += 1

        cid = counts.most_common(1)[0][0]
        scene_class[image_id] = id_to_name[cid]

    print("Images:", len(image_info))
    print("Categories:", len(id_to_name))
    print("Multi-category images:", multi_category)

    # ---------------------------------------------------------
    # Build semantic neighbor graph using frozen OpenCLIP text
    # ---------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Loading OpenCLIP on", device)

    model, _, _ = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai",
        device=device,
    )

    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()

    classes = [
        id_to_name[k]
        for k in sorted(id_to_name)
    ]

    prompts = [
        f"a photo of {c}"
        for c in classes
    ]

    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)

        text_features = model.encode_text(tokens)
        text_features /= text_features.norm(
            dim=-1,
            keepdim=True,
        )

        sim = text_features @ text_features.T

    neighbors = {}

    for i, cls in enumerate(classes):
        scores = sim[i].clone()
        scores[i] = -999

        vals, inds = torch.topk(
            scores,
            k=min(args.neighbor_pool, len(classes) - 1),
        )

        neighbors[cls] = [
            classes[j]
            for j in inds.tolist()
        ]

    print()
    print("Example semantic neighborhoods:")

    for cls in classes[:10]:
        print(
            f"{cls:20s} -> "
            + ", ".join(neighbors[cls][:5])
        )

    # ---------------------------------------------------------
    # Stratified image sampling
    # ---------------------------------------------------------
    by_class = defaultdict(list)

    for image_id, cls in scene_class.items():
        if image_id in image_info:
            by_class[cls].append(image_id)

    selected = []

    for cls in sorted(by_class):
        ids = by_class[cls]
        random.shuffle(ids)
        selected.extend(ids[:args.per_class])

    rows = []

    for image_id in selected:
        cls = scene_class[image_id]
        filename = image_info[image_id]["file_name"]

        positive_confounders = neighbors[cls][
            :args.num_confounders
        ]

        rows.append({
            "image_id": image_id,
            "file_name": filename,
            "scene_class": cls,
            "target": cls,
            "confounders": "|".join(
                positive_confounders
            ),
            "gt_presence": 1,
            "pair_type": "positive",
        })

        # Hard negative = semantically nearest other class
        neg_target = neighbors[cls][0]

        # NON-ORACLE:
        # confounders are retrieved ONLY from the queried target.
        # We do NOT inject the ground-truth scene class.
        neg_conf = []

        for c in neighbors[neg_target]:
            if (
                c != neg_target
                and c not in neg_conf
            ):
                neg_conf.append(c)

            if len(neg_conf) >= args.num_confounders:
                break

        rows.append({
            "image_id": image_id,
            "file_name": filename,
            "scene_class": cls,
            "target": neg_target,
            "confounders": "|".join(neg_conf),
            "gt_presence": 0,
            "pair_type": "semantic_hard_negative",
        })

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image_id",
                "file_name",
                "scene_class",
                "target",
                "confounders",
                "gt_presence",
                "pair_type",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print()
    print("Selected images:", len(selected))
    print("Generated pairs :", len(rows))
    print("Saved:", args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()

    p.add_argument("--ann", required=True)
    p.add_argument("--out", required=True)

    p.add_argument(
        "--per-class",
        type=int,
        default=4,
    )

    p.add_argument(
        "--num-confounders",
        type=int,
        default=3,
    )

    p.add_argument(
        "--neighbor-pool",
        type=int,
        default=8,
    )

    p.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    main(p.parse_args())
