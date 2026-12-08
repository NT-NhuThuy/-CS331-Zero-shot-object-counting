"""Native box coordinate adapter."""
def normalized_box_to_xyxy(box: list[float], width: int, height: int,
                           offset: tuple[float, float] = (0., 0.)) -> list[float] | None:
    """cxcywh normalized -> original-image xyxy, clip at image boundary."""
    cx, cy, bw, bh = map(float, box)
    if any(not __import__('math').isfinite(x) for x in (cx, cy, bw, bh)):
        raise ValueError("nonfinite model box")
    x0, y0 = max(0., (cx - bw/2) * width), max(0., (cy - bh/2) * height)
    x1, y1 = min(float(width), (cx + bw/2) * width), min(float(height), (cy + bh/2) * height)
    if x1 <= x0 or y1 <= y0:
        return None
    return [x0 + offset[0], y0 + offset[1], x1 + offset[0], y1 + offset[1]]
