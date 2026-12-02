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
from torchvision.transforms import functional as TF

from util.slconfig import SLConfig
from util.misc import nested_tensor_from_tensor_list

from main_inference import build_model_main

from src.presence.pecv_dataset import PECVDataset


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


def load_model():

    cfg = SLConfig.fromfile(CFG)

    cfg.device = DEVICE

    model, _, _ = build_model_main(cfg)

    checkpoint = torch.load(
        CKPT,
        map_location="cpu"
    )

    load_result = model.load_state_dict(
        checkpoint["model"],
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
    model.eval()

    return model


def main():

    dataset = PECVDataset(
        DATA_JSON,
        IMAGE_DIR
    )

    sample = dataset[0]

    print("=" * 60)
    print("Sample")
    print("=" * 60)

    print(
        "file:",
        sample["file_name"]
    )

    print(
        "caption:",
        sample["caption"]
    )

    print(
        "label:",
        sample["label"]
    )

    print("=" * 60)
    print("Loading model")
    print("=" * 60)

    model = load_model()

    print("Model ready")

    print(
        "existence_head:",
        hasattr(model, "existence_head")
    )

    # --------------------------------------------------
    # Image
    # --------------------------------------------------

    image_tensor = TF.to_tensor(
        sample["image"]
    )

    print(
        "image tensor:",
        tuple(image_tensor.shape)
    )

    # --------------------------------------------------
    # Main input image
    # --------------------------------------------------

    input_images = nested_tensor_from_tensor_list(
        [image_tensor]
    )

    input_images = input_images.to(DEVICE)

    # --------------------------------------------------
    # Positive exemplar image
    #
    # For this smoke test we use the whole image
    # as one valid exemplar.
    # This only checks that the forward path works.
    # --------------------------------------------------

    input_image_pos_exemplars = (
        nested_tensor_from_tensor_list(
            [image_tensor]
        )
    )

    input_image_pos_exemplars = (
        input_image_pos_exemplars.to(DEVICE)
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
                    float(height)
                ]
            ],
            dtype=torch.float32,
            device=DEVICE
        )
    ]

    # --------------------------------------------------
    # No negative exemplars for this smoke test
    # --------------------------------------------------

    input_images_neg_exemplars = []

    neg_exemplars = []

    # --------------------------------------------------
    # Caption
    #
    # CountGD++ tokenizer requires the separator "."
    # --------------------------------------------------

    caption = sample["caption"].strip()

    if not caption.endswith("."):
        caption = caption + " ."

    captions = [caption]

    print("=" * 60)
    print("Forward")
    print("=" * 60)

    print("caption:", captions)
    print(
        "positive exemplar:",
        pos_exemplars[0]
    )

    with torch.no_grad():

        outputs = model(
            input_images,
            input_image_pos_exemplars,
            pos_exemplars,
            input_images_neg_exemplars,
            neg_exemplars,
            captions=captions
        )

    print("=" * 60)
    print("Forward successful")
    print("=" * 60)

    print(
        "output keys:",
        list(outputs.keys())
    )

    exist_logit = outputs["exist_logit"]

    exist_prob = torch.sigmoid(
        exist_logit
    )

    print(
        "exist_logit shape:",
        tuple(exist_logit.shape)
    )

    print(
        "exist_logit:",
        exist_logit.detach().cpu()
    )

    print(
        "exist_prob:",
        exist_prob.detach().cpu()
    )

    print(
        "pred_logits shape:",
        tuple(outputs["pred_logits"].shape)
    )

    print(
        "pred_boxes shape:",
        tuple(outputs["pred_boxes"].shape)
    )

    print("=" * 60)
    print("TEST PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()
