import argparse
import csv
import json
from collections import Counter, defaultdict

import numpy as np
import torch
import open_clip

from PIL import Image
from scipy.stats import rankdata


# ============================================================
# PATCHES
# ============================================================

def make_patches(image, grids=(1, 2, 3)):
    patches = []
    meta = []

    W, H = image.size

    for g in grids:
        for row in range(g):
            for col in range(g):

                x0 = int(col * W / g)
                y0 = int(row * H / g)
                x1 = int((col + 1) * W / g)
                y1 = int((row + 1) * H / g)

                patches.append(
                    image.crop((x0, y0, x1, y1))
                )

                meta.append({
                    "grid": g,
                    "row": row,
                    "col": col,
                    "box": [x0, y0, x1, y1],
                })

    return patches, meta


# ============================================================
# METRICS
# ============================================================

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


def paired_separation(results, score_key):
    by_image = defaultdict(dict)

    for r in results:
        gt = int(r["gt_presence"])

        if gt == 1:
            key = "positive"
        elif gt == 0:
            key = "negative"
        else:
            continue

        by_image[str(r["image_id"])][key] = float(
            r[score_key]
        )

    wins = 0
    total = 0

    for pair in by_image.values():
        if "positive" in pair and "negative" in pair:
            total += 1

            if pair["positive"] > pair["negative"]:
                wins += 1

    return wins, total


# ============================================================
# MAIN
# ============================================================

def main(args):

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    # --------------------------------------------------------
    # Load pair list
    # --------------------------------------------------------

    with open(args.pairs) as f:
        rows = list(csv.DictReader(f))

    print("Pairs:", len(rows))

    # --------------------------------------------------------
    # Load all labels from validation annotation
    # --------------------------------------------------------

    with open(args.ann) as f:
        ann = json.load(f)

    labels = [
        c["name"]
        for c in sorted(
            ann["categories"],
            key=lambda x: int(x["id"])
        )
    ]

    label_to_idx = {
        label: i
        for i, label in enumerate(labels)
    }

    print("Candidate labels:", len(labels))
    print(", ".join(labels))

    # --------------------------------------------------------
    # Same OpenCLIP setup as previous flat evaluator
    # IMPORTANT:
    # keep this identical for clean ablation.
    # --------------------------------------------------------

    model_name = "ViT-B-32"

    print()
    print("OpenCLIP:", model_name)
    print("Pretrained: openai")

    model, _, preprocess = (
        open_clip.create_model_and_transforms(
            model_name,
            pretrained="openai",
            device=device,
        )
    )

    tokenizer = open_clip.get_tokenizer(
        model_name
    )

    model.eval()

    # --------------------------------------------------------
    # Text features for ALL labels
    # --------------------------------------------------------

    prompts = [
        f"a photo of {label}"
        for label in labels
    ]

    with torch.no_grad():

        tokens = tokenizer(
            prompts
        ).to(device)

        text_features = model.encode_text(
            tokens
        )

        text_features /= text_features.norm(
            dim=-1,
            keepdim=True,
        )

    # --------------------------------------------------------
    # Group pairs so each image is encoded only once
    # --------------------------------------------------------

    grouped = defaultdict(list)

    for row in rows:
        grouped[row["file_name"]].append(row)

    results = []

    # --------------------------------------------------------
    # Evaluate
    # --------------------------------------------------------

    with torch.no_grad():

        for image_index, (
            filename,
            image_rows,
        ) in enumerate(
            grouped.items(),
            start=1,
        ):

            image_path = (
                args.image_dir.rstrip("/")
                + "/"
                + filename
            )

            image = Image.open(
                image_path
            ).convert("RGB")

            patches, patch_meta = make_patches(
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

            image_features /= image_features.norm(
                dim=-1,
                keepdim=True,
            )

            # [num_patches, num_labels]
            similarity = (
                image_features
                @ text_features.T
            )

            for row in image_rows:

                target = row["target"]

                if target not in label_to_idx:
                    raise RuntimeError(
                        f"Target not in label set: {target}"
                    )

                target_idx = label_to_idx[target]

                target_scores = similarity[
                    :,
                    target_idx
                ]

                # --------------------------------------------
                # competitor = best NON-TARGET class
                # independently for each patch
                # --------------------------------------------

                competitor_scores = (
                    similarity.clone()
                )

                competitor_scores[
                    :,
                    target_idx
                ] = -999.0

                best_conf_scores, best_conf_indices = (
                    competitor_scores.max(dim=1)
                )

                margins = (
                    target_scores
                    - best_conf_scores
                )

                # --------------------------------------------
                # Image-conditioned presence score
                # --------------------------------------------

                k = min(
                    args.topk,
                    len(margins),
                )

                top_margin_values, top_margin_indices = (
                    torch.topk(
                        margins,
                        k=k,
                    )
                )

                presence_score = float(
                    top_margin_values.mean().item()
                )

                # --------------------------------------------
                # Target-only baseline
                #
                # Same patches, but no competitor.
                # --------------------------------------------

                top_target_values, _ = torch.topk(
                    target_scores,
                    k=k,
                )

                target_only_score = float(
                    top_target_values.mean().item()
                )

                # --------------------------------------------
                # Additional diagnostics
                # --------------------------------------------

                predicted_labels = (
                    similarity.argmax(dim=1)
                )

                target_win_rate = float(
                    (
                        predicted_labels == target_idx
                    )
                    .float()
                    .mean()
                    .item()
                )

                competitor_names = [
                    labels[i]
                    for i
                    in best_conf_indices.tolist()
                ]

                competitor_counter = Counter(
                    competitor_names
                )

                dominant_competitor, dominant_count = (
                    competitor_counter.most_common(1)[0]
                )

                competitor_consistency = (
                    dominant_count
                    / len(competitor_names)
                )

                best_patch_idx = int(
                    top_margin_indices[0].item()
                )

                best_patch_competitor = labels[
                    int(
                        best_conf_indices[
                            best_patch_idx
                        ].item()
                    )
                ]

                best_patch_margin = float(
                    margins[
                        best_patch_idx
                    ].item()
                )

                whole_image_margin = float(
                    margins[0].item()
                )

                out = dict(row)

                out.update({
                    "target_only_score":
                        target_only_score,

                    "presence_score":
                        presence_score,

                    "whole_image_margin":
                        whole_image_margin,

                    "best_patch_margin":
                        best_patch_margin,

                    "best_patch_competitor":
                        best_patch_competitor,

                    "dominant_competitor":
                        dominant_competitor,

                    "competitor_consistency":
                        competitor_consistency,

                    "target_win_rate":
                        target_win_rate,
                })

                results.append(out)

            if (
                image_index % 10 == 0
                or image_index == len(grouped)
            ):
                print(
                    f"{image_index}/"
                    f"{len(grouped)} images"
                )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    fieldnames = list(
        results[0].keys()
    )

    with open(
        args.out,
        "w",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(results)

    # ========================================================
    # REPORT
    # ========================================================

    gt = np.array([
        int(r["gt_presence"])
        for r in results
    ])

    margin_scores = np.array([
        float(r["presence_score"])
        for r in results
    ])

    target_only_scores = np.array([
        float(r["target_only_score"])
        for r in results
    ])

    positive = margin_scores[
        gt == 1
    ]

    negative = margin_scores[
        gt == 0
    ]

    def stats(name, arr):
        print(
            f"{name:12s}",
            "n=", len(arr),
            "mean=", round(float(arr.mean()), 4),
            "median=", round(float(np.median(arr)), 4),
            "q25=", round(float(np.quantile(arr, .25)), 4),
            "q75=", round(float(np.quantile(arr, .75)), 4),
        )

    print()
    print("=" * 72)
    print("IMAGE-CONDITIONED ALL-LABEL COMPETITION")
    print("=" * 72)

    stats(
        "PRESENT",
        positive,
    )

    stats(
        "ABSENT",
        negative,
    )

    target_only_auc = compute_auc(
        gt,
        target_only_scores,
    )

    margin_auc = compute_auc(
        gt,
        margin_scores,
    )

    print()
    print(
        "Target-only ROC-AUC      :",
        round(target_only_auc, 4)
    )

    print(
        "Image-conditioned ROC-AUC:",
        round(margin_auc, 4)
    )

    wins, total = paired_separation(
        results,
        "presence_score",
    )

    print(
        "Paired separation       :",
        f"{wins}/{total}",
        "=",
        round(wins / total, 4)
        if total
        else "N/A"
    )

    # --------------------------------------------------------
    # Positive vs negative target-win behavior
    # --------------------------------------------------------

    pos_win_rate = [
        float(r["target_win_rate"])
        for r in results
        if int(r["gt_presence"]) == 1
    ]

    neg_win_rate = [
        float(r["target_win_rate"])
        for r in results
        if int(r["gt_presence"]) == 0
    ]

    print()
    print(
        "Target win-rate PRESENT :",
        round(
            float(np.mean(pos_win_rate)),
            4
        )
    )

    print(
        "Target win-rate ABSENT  :",
        round(
            float(np.mean(neg_win_rate)),
            4
        )
    )

    # --------------------------------------------------------
    # Does dominant competitor recover scene class?
    # Only meaningful for negative examples.
    # --------------------------------------------------------

    negatives = [
        r for r in results
        if int(r["gt_presence"]) == 0
    ]

    scene_hits = sum(
        1
        for r in negatives
        if r["dominant_competitor"]
        == r["scene_class"]
    )

    scene_hit_rate = (
        scene_hits / len(negatives)
        if negatives
        else 0
    )

    print()
    print(
        "Dominant competitor == scene class:",
        f"{scene_hits}/{len(negatives)}",
        "=",
        round(scene_hit_rate, 4)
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
        "--ann",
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
