import json
import pandas as pd
import torch
import open_clip


INPUT = "generated/presence/val_pairs_v2_nonoracle.csv"
ANN = "data/fscd147/countgd_val_fscd147.json"
OUTPUT = "generated/presence/val_pairs_v4_clean.csv"


# ------------------------------------------------------------
# Pairs we do NOT consider reliable absence relationships.
#
# Symmetric: if A/B is excluded, B/A is excluded too.
# ------------------------------------------------------------

AMBIGUOUS = {
    frozenset(("bird", "seagull")),
    frozenset(("bird", "flamingo")),

    frozenset(("oyster", "oyster shell")),

    frozenset(("donut", "donut holder")),

    frozenset(("flower", "flower pot")),

    # package can visibly contain these fruits
    frozenset(("package of fresh cut fruit", "grape")),
    frozenset(("package of fresh cut fruit", "kiwi")),
    frozenset(("package of fresh cut fruit", "peach")),
}


def allowed(scene, target):
    if scene == target:
        return False

    if frozenset((scene, target)) in AMBIGUOUS:
        return False

    return True


# ------------------------------------------------------------
# Load sampled images
# ------------------------------------------------------------

df = pd.read_csv(INPUT)

# one positive row per sampled image
positive = (
    df[df["gt_presence"] == 1]
    .drop_duplicates("image_id")
    .copy()
)

with open(ANN) as f:
    ann = json.load(f)

labels = [
    c["name"]
    for c in sorted(
        ann["categories"],
        key=lambda x: int(x["id"])
    )
]

print("Images :", len(positive))
print("Labels :", len(labels))


# ------------------------------------------------------------
# Same CLIP text space used by the original MVP
# ------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"

model_name = "ViT-B-32"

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

    feat = model.encode_text(tokens)
    feat = feat / feat.norm(
        dim=-1,
        keepdim=True
    )

    sim = feat @ feat.T

label_to_idx = {
    x: i for i, x in enumerate(labels)
}


# ------------------------------------------------------------
# Build pairs
# ------------------------------------------------------------

rows = []

chosen_map = {}

for _, row in positive.iterrows():

    scene = row["scene_class"]

    # positive
    pos = row.to_dict()

    pos["target"] = scene
    pos["gt_presence"] = 1
    pos["pair_type"] = "positive_clean"
    pos["confounders"] = ""

    rows.append(pos)

    # semantic ranking around scene class
    scene_idx = label_to_idx[scene]

    order = torch.argsort(
        sim[scene_idx],
        descending=True
    ).tolist()

    neg_target = None
    neg_similarity = None

    for j in order:
        candidate = labels[j]

        if allowed(scene, candidate):
            neg_target = candidate
            neg_similarity = float(
                sim[scene_idx, j].item()
            )
            break

    if neg_target is None:
        raise RuntimeError(
            f"No clean negative for {scene}"
        )

    neg = row.to_dict()

    neg["target"] = neg_target
    neg["gt_presence"] = 0
    neg["pair_type"] = "clean_hard_negative"
    neg["confounders"] = ""
    neg["semantic_similarity"] = neg_similarity

    rows.append(neg)

    chosen_map.setdefault(
        scene,
        neg_target
    )


out = pd.DataFrame(rows)
out.to_csv(OUTPUT, index=False)


print()
print("=" * 70)
print("CLEAN HARD-NEGATIVE MAPPING")
print("=" * 70)

for scene in sorted(chosen_map):
    print(
        f"{scene:30s} -> {chosen_map[scene]}"
    )

print()
print("Images :", len(positive))
print("Pairs  :", len(out))
print("Saved  :", OUTPUT)
