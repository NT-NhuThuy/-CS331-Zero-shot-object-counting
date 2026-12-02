"""Inactive native VQ-SAM2 boundary for a future, separately authorized smoke run.

No model is loaded here. The caller must supply the official VQ_SAM2 instance and
model image-generation runtime. Dry-run never calls these functions.
"""
from __future__ import annotations

import time

from capability_parser import native_region_token, parse_native_mask_tokens, pixel_bounds_from_xyxy


def generate_native_message(model, processor, messages: list[dict],
                            max_new_tokens: int, max_input_tokens: int = 8192) -> dict:
    """Use the official Qwen3VL chat/generate/decode boundary with supplied models.

    Does not load checkpoints or run unless explicitly called by a later smoke
    runner. No structured-JSON or joint-ownership behavior is assumed.
    """
    if not (0 < max_new_tokens <= 512 and 0 < max_input_tokens <= 8192):
        raise ValueError("generation budget exceeds bounded smoke plan")
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_dict=True, return_tensors="pt",
    )
    input_tokens = int(inputs.input_ids.shape[-1])
    if input_tokens > max_input_tokens:
        raise ValueError(f"input token budget exceeded: {input_tokens}")
    inputs = inputs.to(model.device)
    started = time.monotonic()
    generated_ids = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                   do_sample=False)
    generation_seconds = time.monotonic() - started
    trimmed = [out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True,
                                     clean_up_tokenization_spaces=False)
    if len(decoded) != 1:
        raise ValueError("single-image smoke expects one response")
    return {"raw_response": decoded[0], "input_tokens": input_tokens,
            "output_tokens": int(trimmed[0].numel()),
            "generation_seconds": generation_seconds,
            "semantic_correctness": "unverified"}


def encode_rectangle_region_native(image_path: str, box_xyxy: list[float], vq_sam2,
                                   save_input_mask_path: str | None = None) -> dict:
    """Encode an adapter-chosen rectangle MASK, not raw xyxy as a language prompt.

    Mirrors official evaluation/gar/qwen3vl_gar_vqa_infer.py:113-148. The
    rectangle is an adapter choice; it is not an object segmentation mask.
    """
    import numpy as np
    import torch
    import torchvision
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    # Half-open pixel rectangle. Save this rasterization policy with every run.
    left, top, right, bottom = pixel_bounds_from_xyxy(box_xyxy, width, height)
    mask_np = np.zeros((height, width), dtype=np.uint8)
    mask_np[top:bottom, left:right] = 1
    if save_input_mask_path is not None:
        from pathlib import Path
        mask_path = Path(save_input_mask_path)
        mask_path.parent.mkdir(parents=True, exist_ok=True)
        if mask_path.exists():
            raise FileExistsError(f"refusing overwrite input mask: {mask_path}")
        Image.fromarray(mask_np * 255, mode="L").save(mask_path)
    mask = torch.from_numpy(mask_np.copy()).unsqueeze(0)
    boxes = torchvision.ops.masks_to_boxes(mask)
    whwh = torch.tensor([[width, height, width, height]], dtype=torch.float32)
    normalized_boxes = (boxes / whwh).to(vq_sam2.device)
    # DirectResize(1024) in the official GAR region VQA script resizes the
    # image to a square; the mask and normalized box remain in original coords.
    resized = np.asarray(image.resize((1024, 1024)))
    pixels = torch.from_numpy(resized.copy()).permute(2, 0, 1).contiguous()
    pixels = pixels.unsqueeze(0).to(vq_sam2.dtype).to(vq_sam2.device)
    masks = [mask[0].unsqueeze(0).to(vq_sam2.device)]
    with torch.no_grad():
        out = vq_sam2(pixels, masks, normalized_boxes, reconstruct_mask=False)
    codes = out.quant_codes.reshape(-1).detach().cpu().tolist()
    if len(codes) != 2:
        raise ValueError("native encoder returned unexpected codebook depth")
    return {"mask_tokens": native_region_token(int(codes[0]), int(codes[1])),
            "mask_origin": "adapter_rectangle_from_raw_box_not_object_mask",
            "rasterization": "floor_xy0_ceil_xy1_half_open_pixels",
            "source_box_xyxy": box_xyxy, "source_image_size_wh": [width, height],
            "input_mask_path": save_input_mask_path}


def decode_grounding_tokens_native(image_path: str, generated_text: str, vq_sam2,
                                   save_mask_dir: str | None = None) -> dict:
    """Decode native two-code spans; no span/empty mask is UNKNOWN, not absent.

    Follows official evaluation/groundingsuite/qwen3vl_groundingsuite_infer.py:
    350-395, but intentionally rejects malformed spans instead of repairing
    them or replacing them with a zero detection.
    """
    parsed = parse_native_mask_tokens(generated_text)
    if parsed["status"] != "mask_tokens_valid":
        return parsed
    import numpy as np
    import torch
    from PIL import Image
    from pathlib import Path

    image = Image.open(image_path).convert("RGB")
    width, height = image.size
    resized = np.asarray(image.resize((1024, 1024)))
    pixels = torch.from_numpy(resized.copy()).permute(2, 0, 1).contiguous()
    pixels = pixels.unsqueeze(0).to(vq_sam2.dtype).to(vq_sam2.device)
    pixels = pixels.repeat(len(parsed["codes"]), 1, 1, 1)
    codes = torch.tensor(parsed["codes"], dtype=torch.long, device=vq_sam2.device)
    with torch.no_grad():
        masks = vq_sam2.forward_with_codes(pixels, codes)
        masks = torch.nn.functional.interpolate(masks, size=(height, width), mode="bilinear")
        masks = masks[:, 0] > 0.5
    localized = []
    mask_dir = Path(save_mask_dir) if save_mask_dir else None
    if mask_dir is not None:
        mask_dir.mkdir(parents=True, exist_ok=True)
    for index, m in enumerate(masks.detach().cpu()):
        mask_path = None
        if mask_dir is not None:
            mask_path = mask_dir / f"mask_{index:03d}.png"
            if mask_path.exists():
                raise FileExistsError(f"refusing overwrite decoded mask: {mask_path}")
            Image.fromarray((m.numpy().astype(np.uint8) * 255), mode="L").save(mask_path)
        ys, xs = torch.where(m)
        if len(xs) == 0:
            localized.append({"status": "unknown", "reason": "decoded_empty_mask",
                              "mask_path": str(mask_path) if mask_path else None})
        else:
            localized.append({"status": "localized", "bbox_xyxy":
                              [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                              "mask_pixels": int(m.sum()),
                              "mask_path": str(mask_path) if mask_path else None})
    return {"status": "decoded", "raw_response": generated_text,
            "localizations": localized, "semantic_correctness": "unverified"}
