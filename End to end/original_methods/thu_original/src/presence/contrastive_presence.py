import argparse
from pathlib import Path

import torch
import open_clip
from PIL import Image


def make_patches(image, grids=(1, 2, 3, 4)):
    """
    grid=1: whole image
    grid=2: 2x2
    grid=3: 3x3
    ...
    """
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

                crop = image.crop((x0, y0, x1, y1))

                patches.append(crop)
                meta.append({
                    "grid": g,
                    "row": row,
                    "col": col,
                    "box": [x0, y0, x1, y1],
                })

    return patches, meta


@torch.no_grad()
def main(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Device:", device)

    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32",
        pretrained="openai",
        device=device,
    )

    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    model.eval()

    image = Image.open(args.image).convert("RGB")

    patches, meta = make_patches(
        image,
        grids=(1, 2, 3, 4),
    )

    labels = [args.target] + args.confounders

    prompts = [
        f"a photo of {label}"
        for label in labels
    ]

    print()
    print("Target     :", args.target)
    print("Confounders:", args.confounders)
    print("Patches    :", len(patches))
    print()

    text_tokens = tokenizer(prompts).to(device)

    text_features = model.encode_text(text_tokens)
    text_features /= text_features.norm(dim=-1, keepdim=True)

    batch = torch.stack([
        preprocess(patch)
        for patch in patches
    ]).to(device)

    image_features = model.encode_image(batch)
    image_features /= image_features.norm(dim=-1, keepdim=True)

    similarity = image_features @ text_features.T

    target_scores = similarity[:, 0]

    if len(args.confounders) > 0:
        conf_scores, conf_indices = similarity[:, 1:].max(dim=1)
        margins = target_scores - conf_scores
    else:
        conf_scores = torch.zeros_like(target_scores)
        conf_indices = torch.zeros_like(target_scores, dtype=torch.long)
        margins = target_scores

    # Top evidence regions
    k = min(args.topk, len(patches))
    values, indices = torch.topk(margins, k=k)

    print("=" * 80)
    print("TOP REGIONS")
    print("=" * 80)

    for rank, idx in enumerate(indices.tolist(), 1):
        m = meta[idx]

        best_conf = (
            args.confounders[conf_indices[idx].item()]
            if args.confounders
            else "NONE"
        )

        print(
            f"#{rank:02d} "
            f"grid={m['grid']} "
            f"box={m['box']} "
            f"target={target_scores[idx].item():.4f} "
            f"conf={conf_scores[idx].item():.4f} "
            f"({best_conf}) "
            f"margin={margins[idx].item():+.4f}"
        )

    # robust aggregation:
    # don't trust just one patch
    top_margins = values[: min(5, len(values))]
    presence_score = top_margins.mean().item()

    print()
    print("=" * 80)
    print("IMAGE LEVEL")
    print("=" * 80)

    print("Presence score:", round(presence_score, 5))

    if presence_score >= args.present_threshold:
        decision = "PRESENT"
    elif presence_score <= args.absent_threshold:
        decision = "ABSENT"
    else:
        decision = "UNCERTAIN"

    print("Decision      :", decision)

    print()
    print("NOTE: thresholds are provisional; do NOT use these as final test thresholds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        required=True,
    )

    parser.add_argument(
        "--target",
        required=True,
    )

    parser.add_argument(
        "--confounders",
        nargs="*",
        default=[],
    )

    parser.add_argument(
        "--topk",
        type=int,
        default=10,
    )

    # temporary thresholds only for qualitative MVP
    parser.add_argument(
        "--present-threshold",
        type=float,
        default=0.02,
    )

    parser.add_argument(
        "--absent-threshold",
        type=float,
        default=-0.02,
    )

    args = parser.parse_args()

    main(args)
