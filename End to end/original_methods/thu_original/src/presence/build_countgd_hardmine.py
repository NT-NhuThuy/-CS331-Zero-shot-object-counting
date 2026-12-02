import copy
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
import open_clip


ROOT = Path("/mlcv1/WorkingSpace/Personal/core_baotg/thu/xamxi")
REPO = ROOT / "third_party/CountGDPlusPlus"

ANN = ROOT / "data/fscd147/countgd_val_fscd147.json"
PAIRS = ROOT / "generated/presence/val_pairs_v4_clean.csv"

OUT_ANN = ROOT / "generated/presence/countgd_hardmine_k5.json"
OUT_META = ROOT / "generated/presence/countgd_hardmine_k5_meta.csv"

CFG_TEMPLATE = REPO / "config/cfg_fscd147_test.py"
CFG_OUT = REPO / "config/cfg_hardmine_val.py"

DATASET_TEMPLATE = REPO / "config/datasets_fscd147_test.json"
DATASET_OUT = REPO / "config/datasets_hardmine_val.json"

IMAGE_ROOT = (
    ROOT
    / "data/fscd147/FSC147_384_V2/images_384_VarV2"
)

K = 5


# ------------------------------------------------------------
# Semantic-overlap relationships that are NOT clean negatives
# ------------------------------------------------------------

AMBIGUOUS = {
    frozenset(("bird", "seagull")),
    frozenset(("bird", "flamingo")),

    frozenset(("oyster", "oyster shell")),

    frozenset(("donut", "donut holder")),

    frozenset(("flower", "flower pot")),

    frozenset((
        "package of fresh cut fruit",
        "grape"
    )),
    frozenset((
        "package of fresh cut fruit",
        "kiwi"
    )),
    frozenset((
        "package of fresh cut fruit",
        "peach"
    )),
}


def clean_pair(a, b):
    if a == b:
        return False

    if frozenset((a, b)) in AMBIGUOUS:
        return False

    return True


# ------------------------------------------------------------
# Load FSC-147 VAL
# ------------------------------------------------------------

with open(ANN) as f:
    coco = json.load(f)

categories = sorted(
    coco["categories"],
    key=lambda x: int(x["id"])
)

labels = [
    c["name"]
    for c in categories
]

name_to_catid = {
    c["name"]: int(c["id"])
    for c in categories
}

images_by_id = {
    int(x["id"]): x
    for x in coco["images"]
}

anns_by_image = defaultdict(list)

for ann in coco["annotations"]:
    anns_by_image[int(ann["image_id"])].append(ann)


# ------------------------------------------------------------
# Only the 113 sampled VAL images
# ------------------------------------------------------------

pairs = pd.read_csv(PAIRS)

positive = (
    pairs[pairs["gt_presence"] == 1]
    .drop_duplicates("image_id")
    .copy()
)

print("Sampled images:", len(positive))
print("Candidate labels:", len(labels))


# ------------------------------------------------------------
# Text-semantic candidate pool
# This only proposes 5 candidates.
# CountGD++ decides which one is actually hard.
# ------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "ViT-B-32-quickgelu"

print("Candidate miner:", model_name)

model, _, _ = open_clip.create_model_and_transforms(
    model_name,
    pretrained="openai",
    device=device,
)

tokenizer = open_clip.get_tokenizer(model_name)

prompts = [
    f"a photo of {x}"
    for x in labels
]

with torch.no_grad():
    tokens = tokenizer(prompts).to(device)

    features = model.encode_text(tokens)
    features /= features.norm(
        dim=-1,
        keepdim=True
    )

    similarity = features @ features.T


label_to_idx = {
    label: i
    for i, label in enumerate(labels)
}


# ------------------------------------------------------------
# Create duplicated pseudo-images.
#
# Same physical image, different query/category.
# Unique image_id lets CountGD++ evaluate each query separately.
# ------------------------------------------------------------

new_images = []
new_annotations = []
meta_rows = []

new_image_id = 1
new_ann_id = 1

for _, row in positive.iterrows():

    original_image_id = int(row["image_id"])
    scene_class = row["scene_class"]

    if original_image_id not in images_by_id:
        raise RuntimeError(
            f"Missing original image id {original_image_id}"
        )

    original_image = images_by_id[original_image_id]
    original_anns = anns_by_image[original_image_id]

    if not original_anns:
        raise RuntimeError(
            f"No annotations for {original_image_id}"
        )

    gt_count = len(original_anns)

    scene_idx = label_to_idx[scene_class]

    ranked = torch.argsort(
        similarity[scene_idx],
        descending=True
    ).tolist()

    candidates = []

    for idx in ranked:
        query = labels[idx]

        if not clean_pair(scene_class, query):
            continue

        candidates.append({
            "query": query,
            "similarity": float(
                similarity[scene_idx, idx].item()
            )
        })

        if len(candidates) >= K:
            break

    if len(candidates) < K:
        raise RuntimeError(
            f"Only {len(candidates)} candidates for {scene_class}"
        )

    for rank, candidate in enumerate(
        candidates,
        start=1
    ):
        query = candidate["query"]
        query_catid = name_to_catid[query]

        img = copy.deepcopy(original_image)
        img["id"] = new_image_id

        new_images.append(img)

        # Preserve GT number of objects, but relabel all
        # annotations to the wrong query class.
        #
        # This makes CountGD++ receive the desired text query.
        for ann in original_anns:
            a = copy.deepcopy(ann)

            a["id"] = new_ann_id
            a["image_id"] = new_image_id
            a["category_id"] = query_catid

            new_annotations.append(a)

            new_ann_id += 1

        meta_rows.append({
            "mining_image_id": new_image_id,
            "original_image_id": original_image_id,
            "file_name": original_image["file_name"],
            "scene_class": scene_class,
            "query": query,
            "semantic_rank": rank,
            "semantic_similarity": candidate["similarity"],
            "gt_scene_count": gt_count,
        })

        new_image_id += 1


hardmine_coco = {
    "images": new_images,
    "annotations": new_annotations,
    "categories": coco["categories"],
}

OUT_ANN.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUT_ANN, "w") as f:
    json.dump(hardmine_coco, f)

pd.DataFrame(meta_rows).to_csv(
    OUT_META,
    index=False
)


# ------------------------------------------------------------
# Create CountGD++ dataset config
# ------------------------------------------------------------

with open(DATASET_TEMPLATE) as f:
    dataset_cfg = json.load(f)

dataset_cfg["val"][0]["anno"] = str(
    OUT_ANN.resolve()
)

dataset_cfg["val"][0]["root"] = str(
    IMAGE_ROOT.resolve()
)

with open(DATASET_OUT, "w") as f:
    json.dump(
        dataset_cfg,
        f,
        indent=2
    )


# ------------------------------------------------------------
# Create model config with correct 30 VAL label vocabulary.
#
# cfg_fscd147_test.py contains TEST val_label_list,
# so we must replace it.
# ------------------------------------------------------------

cfg_text = CFG_TEMPLATE.read_text()

replacement = (
    "val_label_list = "
    + repr(labels)
)

cfg_text, n = re.subn(
    r"val_label_list\s*=\s*\[[^\]]*\]",
    replacement,
    cfg_text,
    count=1,
)

if n != 1:
    raise RuntimeError(
        "Could not replace val_label_list "
        "in cfg_fscd147_test.py"
    )

CFG_OUT.write_text(cfg_text)


print()
print("=" * 72)
print("COUNTGD++ HARD-NEGATIVE MINING DATASET")
print("=" * 72)

print("Original images :", len(positive))
print("Queries/image   :", K)
print("Mining samples  :", len(new_images))
print("Annotations     :", len(new_annotations))

print()
print("COCO :", OUT_ANN)
print("META :", OUT_META)
print("CFG  :", CFG_OUT)
print("DATA :", DATASET_OUT)

print()
print("Example candidates:")
print(
    pd.DataFrame(meta_rows)[[
        "scene_class",
        "query",
        "semantic_rank",
    ]]
    .drop_duplicates()
    .head(30)
    .to_string(index=False)
)
