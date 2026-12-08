"""SAMTok rectangle-region encoding (not segmentation)."""
import math
def pixel_bounds_from_xyxy(box_xyxy: list[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Half-open rectangle-mask policy shared by visual audit and VQ adapter."""
    if len(box_xyxy) != 4 or not all(type(x) in (int, float) and math.isfinite(x) for x in box_xyxy):
        raise ValueError("finite xyxy box required")
    x0, y0, x1, y1 = box_xyxy
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("source-image box out of range")
    return math.floor(x0), math.floor(y0), min(width, math.ceil(x1)), min(height, math.ceil(y1))

def _fail(message: str) -> None:
    raise ValueError(message)

def native_region_token(code0: int, code1: int) -> str:
    """Serialize two *native-encoder* codes; never derive them from a box.

    Native codebook depth is two, size 256; book 1 is offset by 256.
    Source: evaluation/gar/qwen3vl_gar_vqa_infer.py:138-148.
    """
    if type(code0) is not int or type(code1) is not int or not (0 <= code0 < 256 and 0 <= code1 < 256):
        _fail("native encoder must return exactly two integer codes in [0,255]")
    return f"<|mt_start|><|mt_{code0:04d}|><|mt_{code1 + 256:04d}|><|mt_end|>"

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
