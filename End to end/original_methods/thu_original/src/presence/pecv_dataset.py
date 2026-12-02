import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image


class PECVDataset(Dataset):
    """
    Presence Existence Classification Verification Dataset

    Format:
        image
        query text
        label

    label:
        1 -> object exists
        0 -> object absent
    """

    def __init__(
        self,
        json_path,
        image_root,
        transform=None,
    ):

        self.image_root = Path(image_root)
        self.transform = transform

        with open(json_path, "r") as f:
            data = json.load(f)


        self.images = {
            x["id"]: x
            for x in data["images"]
        }


        categories = {
            x["id"]: x["name"]
            for x in data["categories"]
        }


        self.samples = []


        for ann in data["annotations"]:

            img = self.images[
                ann["image_id"]
            ]

            query = categories[
                ann["category_id"]
            ]


            # PECV construction:
            # annotation = queried object exists
            self.samples.append(
                {
                    "image":
                        img["file_name"],

                    "query":
                        query,

                    "label":
                        1,
                }
            )


        # Add hard negatives from CountGD hallucination pairs

        import pandas as pd

        meta_path = Path(
            "generated/presence/val_pairs_v5_countgd_errors.csv"
        )

        if meta_path.exists():

            df = pd.read_csv(meta_path)

            df = df[
                df["pair_type"]
                ==
                "countgd_error_hard_negative"
            ]


            for _, row in df.iterrows():

                self.samples.append(
                    {
                        "image":
                            row["file_name"],

                        "query":
                            row["target"],

                        "label":
                            0,
                    }
                )


        print("="*60)
        print("PECV DATASET")
        print("="*60)
        print("Samples :", len(self.samples))

        pos = sum(
            x["label"] == 1
            for x in self.samples
        )

        neg = sum(
            x["label"] == 0
            for x in self.samples
        )

        print("Positive:", pos)
        print("Negative:", neg)


    def __len__(self):
        return len(self.samples)


    def __getitem__(self, idx):

        item = self.samples[idx]


        img_path = (
            self.image_root /
            item["image"]
        )


        image = Image.open(
            img_path
        ).convert("RGB")


        if self.transform:
            image = self.transform(image)


        return {
            "image":
                image,

            "caption":
                item["query"],

            "label":
                torch.tensor(
                    item["label"],
                    dtype=torch.float32
                ),

            "file_name":
                item["image"]
        }
