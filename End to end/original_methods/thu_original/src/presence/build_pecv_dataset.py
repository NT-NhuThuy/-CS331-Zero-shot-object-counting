import json
import pandas as pd
from pathlib import Path


ROOT = Path(".")


PAIR_FILE = (
    ROOT /
    "generated/presence/"
    "val_pairs_v5_countgd_errors.csv"
)

ANN_FILE = (
    ROOT /
    "data/fscd147/"
    "countgd_val_fscd147.json"
)

OUT_DIR = ROOT / "generated/presence"
OUT_DIR.mkdir(parents=True, exist_ok=True)


with open(ANN_FILE) as f:
    coco = json.load(f)


images_by_id = {
    x["id"]: x
    for x in coco["images"]
}


cats = {
    x["name"]: x["id"]
    for x in coco["categories"]
}


pairs = pd.read_csv(PAIR_FILE)


# giữ những query gây false count
pairs = pairs[
    pairs["countgd_false_count"] > 0
].copy()


print("Hard negative pairs:", len(pairs))


new_images = []
new_annotations = []
meta = []


img_id = 0
ann_id = 0


for _, r in pairs.iterrows():

    img = images_by_id[int(r["image_id"])]

    img_id += 1

    new_images.append(
        {
            "id": img_id,
            "file_name": img["file_name"],
            "width": img["width"],
            "height": img["height"]
        }
    )


    new_annotations.append(
        {
            "id": ann_id,
            "image_id": img_id,
            "category_id": cats[r["target"]],
            "bbox": [0,0,1,1],
            "area": 1,
            "iscrowd": 0
        }
    )

    ann_id += 1


    meta.append(
        {
            "pecv_image_id": img_id,
            "original_image_id": int(r["image_id"]),
            "file_name": r["file_name"],
            "scene_class": r["scene_class"],
            "query": r["target"],
            "gt_presence": int(r["gt_presence"]),
            "countgd_false_count": int(r["countgd_false_count"]),
            "countgd_false_ratio": float(r["countgd_false_ratio"])
        }
    )


out_json = {
    "images": new_images,
    "annotations": new_annotations,
    "categories": coco["categories"]
}


json_out = OUT_DIR / "pecv_val154.json"
csv_out = OUT_DIR / "pecv_val154_meta.csv"


with open(json_out, "w") as f:
    json.dump(out_json, f)


pd.DataFrame(meta).to_csv(
    csv_out,
    index=False
)


print("="*70)
print("PECV DATASET")
print("="*70)

print("Images       :", len(new_images))
print("Annotations  :", len(new_annotations))

print(
    "Positive     :",
    sum(x["gt_presence"] == 1 for x in meta)
)

print(
    "Negative     :",
    sum(x["gt_presence"] == 0 for x in meta)
)

print()
print("Saved:", json_out)
print("Saved:", csv_out)
