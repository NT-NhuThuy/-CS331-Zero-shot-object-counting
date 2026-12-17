"""Read-only frozen B0 query lookup (no annotations)."""
from __future__ import annotations
import json
from pathlib import Path
from .contracts import no_gt, sha256, validate_instances

# File-level locks from CS331_SHARED_B0_V1_20261208T114452Z run plan.
CANONICAL_B0_SHA256 = {
    'FSC1301': '2aa5bb076887f5fb77a7483bea3d5075054157e6b4511459d774471d49ac8c2b',
    'MUCCA510': 'f5df61f639f798bc4cad79b0d6eaf81760179cce1bc7c774ec97c2200bf08979',
    'LVIS128': 'c9744788680bfcbd7c465676ccd81ad098f268d1b6309b39126acd429229f6d3',
}



def load_frozen_b0(directory: Path, query_id: str, image_path: Path, query: str) -> list[dict]:
    directory = Path(directory)
    if 'eval_only' in directory.parts:
        raise ValueError('Never point inference to eval_only directory')
    public_path = directory / 'public.json'
    b0_path = directory / 'B0.json'
    if not public_path.is_file() or not b0_path.is_file():
        raise FileNotFoundError('Provide extracted cohort directory with public.json and B0.json')
    expected = CANONICAL_B0_SHA256.get(directory.name)
    if expected and sha256(b0_path) != expected:
        raise ValueError('Canonical B0.json file SHA256 differs from frozen dataset lock')
    roster = json.loads(public_path.read_text(encoding='utf-8'))
    rows = [r for r in roster if r.get('query_id') == query_id]
    if len(rows) != 1:
        raise ValueError(f'Expected one public query for {query_id}, got {len(rows)}')
    row = rows[0]
    if row.get('query') != query or row.get('image_sha256') != sha256(image_path):
        raise ValueError('Frozen B0 query or image SHA does not match requested image/query')
    data = json.loads(b0_path.read_text(encoding='utf-8'))
    item = data.get(query_id)
    if not isinstance(item, dict):
        raise ValueError('Query has no B0 candidate record')
    no_gt(item)
    if item.get('image_sha256') != row['image_sha256']:
        raise ValueError('Frozen B0 image checksum differs from public manifest')
    output = [{
        'candidate_id': str(x['id']),
        'box_xyxy': [float(v) for v in x['box']],
        'confidence': float(x['confidence'])
    } for x in item['instances']]
    if len(output) != item['count']:
        raise ValueError('Frozen B0 count does not match instance count')
    return validate_instances(output)
