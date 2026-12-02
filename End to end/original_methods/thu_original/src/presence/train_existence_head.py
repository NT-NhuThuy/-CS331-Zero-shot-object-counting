import os
import sys

ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

COUNTGD_ROOT = os.path.join(
    ROOT,
    "third_party",
    "CountGDPlusPlus"
)

sys.path.insert(0, ROOT)
sys.path.insert(0, COUNTGD_ROOT)


import torch
import torch.nn as nn

from torchvision.transforms import functional as TF

from src.presence.pecv_dataset import PECVDataset

from util.slconfig import SLConfig
from main_inference import build_model_main
from util.misc import (
    clean_state_dict,
    nested_tensor_from_tensor_list,
)


DEVICE = "cuda"


CFG = (
    "third_party/CountGDPlusPlus/config/"
    "cfg_pecv_test.py"
)

CKPT = (
    "third_party/CountGDPlusPlus/checkpoints/"
    "countgd_plusplus.pth"
)

DATA_JSON = (
    "generated/presence/pecv_val154.json"
)

IMAGE_DIR = (
    "data/fscd147/FSC147_384_V2/"
    "images_384_VarV2"
)

FEATURE_CACHE = (
    "outputs/presence_countgd_errors/"
    "existence_features.pt"
)

SAVE = (
    "outputs/presence_countgd_errors/"
    "existence_head.pth"
)


EPOCHS = 30
LR = 1e-4
BATCH_SIZE = 16


def load_countgd():

    print("=" * 60)
    print("Loading CountGD++")
    print("=" * 60)

    args = SLConfig.fromfile(CFG)

    args.device = DEVICE

    model, _, _ = build_model_main(args)

    checkpoint = torch.load(
        CKPT,
        map_location="cpu"
    )

    load_result = model.load_state_dict(
        clean_state_dict(
            checkpoint["model"]
        ),
        strict=False
    )

    print(
        "Missing keys:",
        len(load_result.missing_keys)
    )

    print(
        "Unexpected keys:",
        len(load_result.unexpected_keys)
    )

    model.to(DEVICE)

    # CountGD++ is frozen.
    for p in model.parameters():
        p.requires_grad = False

    # Disable activation checkpointing during
    # feature extraction. This does not change
    # the mathematical forward computation.
    if hasattr(model.transformer, "use_checkpoint"):
        model.transformer.use_checkpoint = False

    if hasattr(model.transformer, "use_transformer_ckpt"):
        model.transformer.use_transformer_ckpt = False

    model.eval()

    print("Model loaded")

    return model


def make_inputs(sample):

    image_tensor = TF.to_tensor(
        sample["image"]
    )

    # --------------------------------------------------
    # Main image
    # --------------------------------------------------

    input_images = nested_tensor_from_tensor_list(
        [image_tensor]
    )

    input_images = input_images.to(
        DEVICE
    )

    # --------------------------------------------------
    # Positive exemplar
    #
    # Same setup as the successful smoke test:
    # use the whole image as one exemplar.
    # --------------------------------------------------

    input_image_pos_exemplars = (
        nested_tensor_from_tensor_list(
            [image_tensor]
        )
    )

    input_image_pos_exemplars = (
        input_image_pos_exemplars.to(
            DEVICE
        )
    )

    _, _, height, width = (
        input_images.tensors.shape
    )

    pos_exemplars = [
        torch.tensor(
            [
                [
                    0.0,
                    0.0,
                    float(width),
                    float(height),
                ]
            ],
            dtype=torch.float32,
            device=DEVICE,
        )
    ]

    # --------------------------------------------------
    # No negative exemplars
    # --------------------------------------------------

    input_images_neg_exemplars = []
    neg_exemplars = []

    # The period is important for the
    # special-token parser used by CountGD++.
    caption = (
        sample["caption"].strip()
        + " ."
    )

    return (
        input_images,
        input_image_pos_exemplars,
        pos_exemplars,
        input_images_neg_exemplars,
        neg_exemplars,
        [caption],
    )


def extract_features(
    model,
    dataset,
):

    print("=" * 60)
    print("Extracting existence features")
    print("=" * 60)

    features = []
    labels = []
    file_names = []
    captions = []

    model.eval()

    with torch.no_grad():

        for index in range(len(dataset)):

            sample = dataset[index]

            (
                input_images,
                input_image_pos_exemplars,
                pos_exemplars,
                input_images_neg_exemplars,
                neg_exemplars,
                model_captions,
            ) = make_inputs(sample)

            outputs = model(
                input_images,
                input_image_pos_exemplars,
                pos_exemplars,
                input_images_neg_exemplars,
                neg_exemplars,
                captions=model_captions,
            )

            if "exist_feat" not in outputs:
                raise RuntimeError(
                    "Model output does not contain "
                    "'exist_feat'. Check groundingdino_app.py"
                )

            feat = outputs["exist_feat"]

            # Expected:
            # [1, 512]
            if feat.ndim == 2:
                feat = feat[0]

            feat = feat.detach().float().cpu()

            features.append(feat)

            labels.append(
                float(sample["label"].item())
            )

            file_names.append(
                sample["file_name"]
            )

            captions.append(
                sample["caption"]
            )

            if (
                (index + 1) % 10 == 0
                or index == 0
                or index + 1 == len(dataset)
            ):
                print(
                    f"[{index + 1:3d}/{len(dataset)}]"
                    f"  {sample['file_name']}"
                    f"  label={int(sample['label'].item())}"
                    f"  feat_shape={tuple(feat.shape)}"
                )

    features = torch.stack(
        features,
        dim=0
    )

    labels = torch.tensor(
        labels,
        dtype=torch.float32
    )

    cache = {
        "features": features,
        "labels": labels,
        "file_names": file_names,
        "captions": captions,
    }

    os.makedirs(
        os.path.dirname(FEATURE_CACHE),
        exist_ok=True
    )

    torch.save(
        cache,
        FEATURE_CACHE
    )

    print("=" * 60)
    print("Feature extraction complete")
    print("=" * 60)

    print(
        "features:",
        tuple(features.shape)
    )

    print(
        "labels:",
        tuple(labels.shape)
    )

    print(
        "positive:",
        int((labels == 1).sum())
    )

    print(
        "negative:",
        int((labels == 0).sum())
    )

    print(
        "Saved:",
        FEATURE_CACHE
    )

    return features, labels


def train_head(
    model,
    features,
    labels,
):

    print("=" * 60)
    print("Training existence head")
    print("=" * 60)

    features = features.to(
        DEVICE
    )

    labels = labels.to(
        DEVICE
    )

    head = model.existence_head

    head.train()

    for p in head.parameters():
        p.requires_grad = True

    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=LR,
        weight_decay=1e-4,
    )

    criterion = nn.BCEWithLogitsLoss()

    n = features.shape[0]

    print(
        "Features:",
        tuple(features.shape)
    )

    print(
        "Labels:",
        tuple(labels.shape)
    )

    print(
        "Epochs:",
        EPOCHS
    )

    print(
        "Batch size:",
        BATCH_SIZE
    )

    print(
        "Learning rate:",
        LR
    )

    for epoch in range(EPOCHS):

        permutation = torch.randperm(
            n,
            device=DEVICE
        )

        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for start in range(
            0,
            n,
            BATCH_SIZE
        ):

            indices = permutation[
                start:start + BATCH_SIZE
            ]

            batch_features = features[
                indices
            ]

            batch_labels = labels[
                indices
            ].unsqueeze(1)

            optimizer.zero_grad(
                set_to_none=True
            )

            logits = head(
                batch_features
            )

            loss = criterion(
                logits,
                batch_labels
            )

            loss.backward()

            optimizer.step()

            batch_size = (
                batch_labels.shape[0]
            )

            total_loss += (
                loss.item()
                * batch_size
            )

            probs = torch.sigmoid(
                logits
            )

            predictions = (
                probs >= 0.5
            ).float()

            total_correct += int(
                (
                    predictions
                    == batch_labels
                ).sum().item()
            )

            total_samples += batch_size

        epoch_loss = (
            total_loss
            / total_samples
        )

        epoch_acc = (
            total_correct
            / total_samples
        )

        print(
            f"epoch {epoch + 1:02d}/{EPOCHS}"
            f"  loss={epoch_loss:.6f}"
            f"  acc={epoch_acc:.4f}"
        )

    os.makedirs(
        os.path.dirname(SAVE),
        exist_ok=True
    )

    torch.save(
        head.state_dict(),
        SAVE
    )

    print("=" * 60)
    print("Existence head saved")
    print("=" * 60)

    print(
        "Saved:",
        SAVE
    )

    # --------------------------------------------------
    # Final train-set sanity check
    # --------------------------------------------------

    head.eval()

    with torch.no_grad():

        logits = head(
            features
        )

        probs = torch.sigmoid(
            logits
        ).squeeze(1)

        predictions = (
            probs >= 0.5
        ).float()

        accuracy = (
            predictions
            == labels
        ).float().mean().item()

        positive_mask = (
            labels == 1
        )

        negative_mask = (
            labels == 0
        )

        print("=" * 60)
        print("TRAIN-SET SANITY CHECK")
        print("=" * 60)

        print(
            "accuracy:",
            f"{accuracy:.4f}"
        )

        if positive_mask.any():
            print(
                "positive probability mean:",
                f"{probs[positive_mask].mean().item():.4f}"
            )

        if negative_mask.any():
            print(
                "negative probability mean:",
                f"{probs[negative_mask].mean().item():.4f}"
            )

        print(
            "prob min:",
            f"{probs.min().item():.4f}"
        )

        print(
            "prob max:",
            f"{probs.max().item():.4f}"
        )


def main():

    print("=" * 60)
    print("PECV EXISTENCE HEAD TRAINING")
    print("=" * 60)

    dataset = PECVDataset(
        DATA_JSON,
        IMAGE_DIR
    )

    print(
        "Samples:",
        len(dataset)
    )

    model = load_countgd()

    features, labels = extract_features(
        model,
        dataset
    )

    train_head(
        model,
        features,
        labels
    )


if __name__ == "__main__":
    main()
