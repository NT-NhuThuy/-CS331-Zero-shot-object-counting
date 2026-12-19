"""Transform a completed RC1 detector capture. No file access, no inference.

The capture must come from the six original detector forwards, before bounded_pool.
This adapter cannot recover proposals from a truncated historical pool.
"""
from math import isfinite


def make_views(first, tiles, completed, width, height, threshold):
    expected = {f"g2_r{r}_c{c}" for r in (0, 1) for c in (0, 1)}
    completed = list(completed)
    if set(completed) != expected or len(completed) != 4:
        raise ValueError("incomplete or duplicate tile captures")
    if width < 2 or height < 2 or not (0 <= threshold <= 1):
        raise ValueError("invalid detector configuration")
    views = ({}, {})
    seen = set()
    for side, entries in enumerate((first, tiles)):
        for c in entries:
            key = c["candidate_id"]
            source = key.split(":", 1)[0]
            if key in seen or (source not in expected if side else source != "baseline"):
                raise ValueError("invalid source or duplicate candidate")
            seen.add(key)
            score = float(c["confidence"])
            if not (0 <= score <= 1) or type(c["text_pass"]) is not bool:
                raise ValueError("invalid confidence or text flag")
            # Pass 1 uses score_pass exactly as emitted by pseudo3.unpack.
            passed = c["score_pass"] if not side else score > threshold
            if type(passed) is not bool or passed != (score > threshold):
                raise ValueError("inconsistent native score flag")
            if not (c["text_pass"] and passed):
                continue
            x, y, r, b = box = list(map(float, c["box_xyxy"]))
            if not all(map(isfinite, box)) or not (0 <= x < r <= width and 0 <= y < b <= height):
                raise ValueError("invalid box or incorrect coordinate system")
            if side:
                # Unpadded quadrants in the original frame. Midline goes right/down.
                owner = f"g2_r{int(y+b >= height)}_c{int(x+r >= width)}"
                if source != owner:
                    continue
            views[side][("tile:" if side else "first:") + key] = box
    return views
