"""Execute only pinned notebook utility cells (not notebook install/data/GT cells)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from .contracts import V7_SHA, V75_SHA

V7_REL = 'legacy/loc/notebooks/02_joint_test/V7_Auto_Run_Remaining_944.ipynb'
V75_REL = 'legacy/loc/notebooks/04_validation/V7_5_Replication_240.ipynb'


def read_cells(repo: Path, relative: str, digest: str):
    candidates = [Path(repo) / relative,
                  Path(repo) / 'End to end' / 'original_methods' / 'loc_shared'
                  / relative.removeprefix('legacy/loc/')]
    found = []
    for path in candidates:
        if path.is_file():
            raw = path.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha == digest:
                return json.loads(raw)['cells']
            found.append(f'{path}:{sha}')
    raise ValueError('Historical notebook SHA mismatch (no source substitution): '
                     + relative + ' expected=' + digest + ' observed=' + repr(found))


def original_namespace(repo: Path, which: str):
    import torch
    from PIL import Image, ImageDraw, ImageOps
    import numpy as np
    import pandas as pd
    import re, math, json
    from qwen_vl_utils import process_vision_info
    if which == 'v7':
        cells = read_cells(repo, V7_REL, V7_SHA)
        ns = dict(__name__='c2_original_v7', torch=torch, Image=Image,
                  CROP_PADDING_FRAC=0.30, PANEL_SIZE=224,
                  CONTACT_SHEET_SIZE=12, MAX_POS_BOXES_TO_VERIFY_PER_IMAGE=80,
                  DISCOVERY_REJECTED_CROPS=6, MAX_KEEP_CROPS=6, MAX_REJECT_CROPS=6,
                  MIN_KEEP_BOXES_FOR_TARGET_CONSENSUS=5, RETENTION_THRESHOLD=0.50,
                  KEEP_ON_PARSE_FAILURE=True, COUNTGD_THRESH=0.23,
                  process_vision_info=process_vision_info)
        indices = (9, 10, 11, 12, 13, 14)
    elif which == 'v75':
        cells = read_cells(repo, V75_REL, V75_SHA)
        ns = dict(__name__='c2_original_v75', torch=torch, Image=Image,
                  ImageDraw=ImageDraw, ImageOps=ImageOps,
                  np=np, pd=pd, re=re, math=math, json=json,
                  NMS_IOU=0.50, TILE_OVERLAP_FRAC=0.20, COUNTGD_THRESH=0.23,
                  N_SAMPLE=6, MIN_LOCAL_YES=5, CONTEXT_MULTIPLIER=6.0,
                  PANEL_SIZE=336, MIN_TILED=6, MAX_SCALE_RATIO=2.5,
                  process_vision_info=process_vision_info)
        indices = (9, 15, 16)
    else:
        raise ValueError('which must be v7 or v75')
    for index in indices:
        code = ''.join(cells[index]['source'])
        exec(compile(code, f'{which}_locked_cell_{index}', 'exec'), ns)
    return ns
