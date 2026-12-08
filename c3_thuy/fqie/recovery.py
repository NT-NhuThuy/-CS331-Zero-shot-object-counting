"""Frozen original-coordinate recovery and shortlist."""
from .policy import candidate, pool_validate, select
def tile_bounds(width: int, height: int, *, grids: tuple[int, ...]=(2,), overlap: float=.20,
                max_tiles: int=64) -> list[tuple[str, tuple[int,int,int,int]]]:
    if width < 2 or height < 2 or not 0 <= overlap < .5:
        raise ValueError("invalid image dimensions or overlap")
    boxes = []
    for grid in grids:
        if not isinstance(grid, int) or not 1 <= grid <= 12:
            raise ValueError("grid must be in [1,12]")
        for row in range(grid):
            for col in range(grid):
                cell_w, cell_h = width/grid, height/grid
                x0 = max(0, round((col - overlap) * cell_w))
                y0 = max(0, round((row - overlap) * cell_h))
                x1 = min(width, round((col + 1 + overlap) * cell_w))
                y1 = min(height, round((row + 1 + overlap) * cell_h))
                if x1 <= x0 or y1 <= y0:
                    raise ValueError("invalid tile region")
                boxes.append((f"g{grid}_r{row}_c{col}", (x0, y0, x1, y1)))
    if len(boxes) > max_tiles:
        raise ValueError("tile budget exceeded; change frozen protocol")
    return boxes

def canonical_pool(first,second,tiles):
    out=[]
    for c in second:
        if c['score_pass'] and c['text_pass']:
            z=candidate(c,'baseline');z['id']='p3:'+z['id'];out.append(z)
        elif c['text_pass']:
            z=candidate(c,'rescue');z['id']='p3raw:'+z['id'];out.append(z)
    for c in first:
        if c['text_pass']:
            z=candidate(c,'rescue');z['id']='first:'+z['id'];out.append(z)
    for c in tiles:
        if c['text_pass']:
            z=candidate(c,'rescue');z['id']='tile:'+z['id'];out.append(z)
    pool_validate(out);return out

def bounded_pool(cs,budget):
    # Retain ALL native boxes, only the predeclared resource-budget rescue shortlist.
    # This avoids serializing millions of raw decoder slots on the shared server.
    selected=set(select(cs,budget,0)['selected'])
    return [c for c in cs if c['role']=='baseline' or c['id'] in selected]
