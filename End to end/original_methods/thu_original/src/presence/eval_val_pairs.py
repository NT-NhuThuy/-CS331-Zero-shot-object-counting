import argparse
import csv
from collections import defaultdict

import numpy as np
import torch
import open_clip

from PIL import Image
from scipy.stats import rankdata


def make_patches(image, grids=(1, 2, 3)):
    patches = []

    W, H = image.size

    for g in grids:
        for row in range(g):
            for col in range(g):

                x0 = int(col * W / g)
                y0 = int(row * H / g)

                x1 = int((col + 1) * W / g)
                y1 = int((row + 1) * H / g)

                patches.append(
                    image.crop(
                        (x0, y0, x1, y1)
                    )
                )

    return patches


def compute_auc(labels, scores):
    labels = np.asarray(labels)
    scores = np.asarray(scores)

    pos = labels == 1
    neg = labels == 0

    n_pos = pos.sum()
    n_neg = neg.sum()

    if n_pos == 0 or n_neg == 0:
        return float("nan")

    ranks = rankdata(scores)

    pos_rank_sum = ranks[pos].sum()

    auc = (
        pos_rank_sum
        - n_pos * (n_pos + 1) / 2
    ) / (n_pos * n_neg)

    return float(auc)


def main(args):
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    with open(args.pairs) as f:
        rows = list(csv.DictReader(f))

    print("Pairs :", len(rows))

    model, _, preprocess = (
        open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = open_clip.get_tokenizer(
        "ViT-B-32"
    )

    model.eval()

    # ------------------------------------
    # Cache text features
    # ------------------------------------
    labels = set()

    for r in rows:
        labels.add(r["target"])

        for c in r["confounders"].split("|"):
            if c:
                labels.add(c)

    labels = sorted(labels)

    prompts = [
        f"a photo of {x}"
        for x in labels
    ]

    with torch.no_grad():
        tokens = tokenizer(prompts).to(device)

        text_features = model.encode_text(tokens)
        text_features /= text_features.norm(
            dim=-1,
            keepdim=True,
        )

    text_map = {
        label: text_features[i]
        for i, label in enumerate(labels)
    }

    # ------------------------------------
    # Group pairs by image
    # ------------------------------------
    grouped = defaultdict(list)

    for r in rows:
        grouped[r["file_name"]].append(r)

    results = []

    with torch.no_grad():

        for index, (filename, image_rows) in enumerate(
            grouped.items(),
            1,
        ):

            image_path = (
                args.image_dir.rstrip("/")
                + "/"
                + filename
            )

            image = Image.open(
                image_path
            ).convert("RGB")

            patches = make_patches(
                image,
                grids=(1, 2, 3),
            )

            batch = torch.stack([
                preprocess(p)
                for p in patches
            ]).to(device)

            image_features = model.encode_image(
                batch
            )

            image_features /= (
                image_features.norm(
                    dim=-1,
                    keepdim=True,
                )
            )

            for row in image_rows:

                target = row["target"]

                confounders = [
                    c
                    for c in row[
                        "confounders"
                    ].split("|")
                    if c
                ]

                target_scores = (
                    image_features
                    @ text_map[target]
                )

                conf_matrix = torch.stack([
                    image_features
                    @ text_map[c]
                    for c in confounders
                ], dim=1)

                conf_scores, conf_idx = (
                    conf_matrix.max(dim=1)
                )

                margins = (
                    target_scores
                    - conf_scores
                )

                k = min(
                    args.topk,
                    len(margins),
                )

                top_vals, top_indices = (
                    torch.topk(
                        margins,
                        k=k,
                    )
                )

                presence_score = (
                    top_vals.mean().item()
                )

                max_margin = (
                    margins.max().item()
                )

                whole_image_margin = (
                    margins[0].item()
                )

                best_idx = (
                    top_indices[0].item()
                )

                best_conf_idx = (
                    conf_idx[best_idx].item()
                )

                best_conf = (
                    confounders[
                        best_conf_idx
                    ]
                )

                out = dict(row)

                out.update({
                    "presence_score":
                        presence_score,

                    "max_margin":
                        max_margin,

                    "whole_image_margin":
                        whole_image_margin,

                    "best_confounder":
                        best_conf,
                })

                results.append(out)

            if (
                index % 10 == 0
                or index == len(grouped)
            ):
                print(
                    f"{index}/{len(grouped)} images"
                )

    # ------------------------------------
    # Save scores
    # ------------------------------------
    fields = list(results[0].keys())

    with open(
        args.out,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()
        writer.writerows(results)

    # ------------------------------------
    # Summary
    # ------------------------------------
    positive = [
        float(r["presence_score"])
        for r in results
        if int(r["gt_presence"]) == 1
    ]

    negative = [
        float(r["presence_score"])
        for r in results
        if int(r["gt_presence"]) == 0
    ]

    print()
    print("=" * 60)
    print("MVP RESULT")
    print("=" * 60)

    def stats(name, values):
        a = np.asarray(values)

        print(
            f"{name:10s}",
            "n=", len(a),
            "mean=", round(a.mean(), 4),
            "median=", round(
                np.median(a), 4
            ),
            "q25=", round(
                np.quantile(a, .25), 4
            ),
            "q75=", round(
                np.quantile(a, .75), 4
            ),
        )

    stats("PRESENT", positive)
    stats("ABSENT", negative)

    labels_auc = [
        int(r["gt_presence"])
        for r in results
    ]

    scores_auc = [
        float(r["presence_score"])
        for r in results
    ]

    auc = compute_auc(
        labels_auc,
        scores_auc,
    )

    print()
    print("Presence ROC-AUC:", round(auc, 4))

    # paired comparison:
    # positive & hard negative from same image
    by_id = defaultdict(dict)

    for r in results:
        by_id[r["image_id"]][
            r["pair_type"]
        ] = float(
            r["presence_score"]
        )

    wins = 0
    total = 0

    for _, pair in by_id.items():

        if (
            "positive" in pair
            and
            "semantic_hard_negative"
            in pair
        ):
            total += 1

            if (
                pair["positive"]
                >
                pair[
                    "semantic_hard_negative"
                ]
            ):
                wins += 1

    print(
        "Paired separation:",
        f"{wins}/{total}",
        "=",
        round(
            wins / total,
            4,
        )
        if total else "N/A"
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
        "--image-dir",
        required=True,
    )

    p.add_argument(
        "--out",
        required=True,
    )

    p.add_argument(
        "--topk",
        type=int,
        default=3,
    )

    main(p.parse_args())
