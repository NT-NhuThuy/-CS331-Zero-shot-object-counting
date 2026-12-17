"""GT-free runtime contracts and deterministic V7/V7.5 decisions."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

V7_SHA = '2d66bf59ca1c42bd503aac3fd944f095af3d3c0bae0508e2fd0c7c92971c49f3'
V75_SHA = 'acd1bd498df4e13d0d266a865df74a2925b0560954c36df33da409e656d6bc00'
V7_PARAMS = dict(panel=224, batch=12, max_verify=80, max_evidence=6,
                 consensus_min=5, min_retention=0.5, crop_padding=0.30)
V75_PARAMS = dict(trigger_le=3, grids=[4, 8, 12], overlap=0.20, threshold=0.23,
                  nms=0.50, min_tiled=6, local_yes=5, ratio_max=2.5, sample=6,
                  context=6.0, panel=336)


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def no_gt(data):
    """Fail closed: don't accidentally feed evaluation annotations into inference."""
    prohibited = {'gt', 'ground_truth', 'ground_truth_count', 'label_count', 'true_count', 'target_count'}
    if isinstance(data, dict):
        for k, v in data.items():
            if str(k).lower() in prohibited:
                raise ValueError('GT field is forbidden in inference input: ' + str(k))
            no_gt(v)
    elif isinstance(data, list):
        for x in data:
            no_gt(x)


def validate_instances(candidates: list, image_size: tuple[int, int] | None = None):
    ids = set()
    for i, item in enumerate(candidates):
        cid = str(item['candidate_id'])
        if cid in ids:
            raise ValueError(f'duplicate candidate_id {cid}')
        ids.add(cid)
        x0, y0, x1, y1 = map(float, item['box_xyxy'])
        s = float(item['confidence'])
        if not all(map(math.isfinite, (x0, y0, x1, y1, s))):
            raise ValueError(f'nonfinite candidate {i}')
        if x0 < 0 or y0 < 0 or x1 <= x0 or y1 <= y0 or not (0 <= s <= 1):
            raise ValueError(f'invalid candidate {i}')
        if image_size is not None and (x1 > image_size[0] + 1e-5 or y1 > image_size[1] + 1e-5):
            raise ValueError(f'out-of-image candidate {i}')
    return candidates


def v7_route(row):
    """Literal deterministic decision logic from Lộc V7 notebook Cell 14."""
    b = int(row['baseline_count']); v4 = int(row['v4_filtered_count'])
    nt = int(row['neg_text_count']); ne = int(row['neg_text_exemplar_count'])
    evidence = str(row['target_evidence']).strip().upper()
    use = str(row['decision']).strip().upper() == 'USE'
    consensus = bool(row['target_consensus'])
    if b == 0: return 'BASELINE_ZERO', 0, 'baseline_already_zero'
    if evidence == 'NONE':
        if use: return 'NEG_TEXT_EXEMPLAR', ne, 'target_none_and_v5_confounder_use'
        return 'V4', v4, 'target_none_no_reliable_confounder'
    if evidence == 'STRONG':
        if consensus: return 'BASELINE', b, 'strong_target_plus_detection_consensus'
        if use: return 'NEG_TEXT', nt, 'strong_target_but_low_detection_consensus_with_confounder'
        return 'V4', v4, 'strong_target_but_low_detection_consensus_no_confounder'
    if consensus: return 'BASELINE', b, 'weak_or_unknown_but_detection_consensus'
    if use: return 'NEG_TEXT', nt, 'weak_or_unknown_with_confounder'
    return 'V4', v4, 'weak_or_unknown_fallback_v4'


def v75_gate(baseline: int, n8: int, n12: int, full: str,
             labels: dict[int, str], *, checked: bool) -> dict:
    """Same closed-form decision as frozen V7.5 replication Cell 17.

    A missing panel, malformed label, absent full-image YES, or unstable scales
    cannot approve recovery. Never use GT or a different detector operating point.
    """
    baseline = int(baseline); n8 = int(n8); n12 = int(n12)
    ratio = max(n8, n12) / max(1, min(n8, n12))
    panel_complete = checked and set(labels) == set(range(6)) and all(
        v in {'YES', 'NO', 'UNCERTAIN'} for v in labels.values())
    yes = sum(v == 'YES' for v in labels.values())
    accepted = (n8 >= 6 and n12 >= 6 and full == 'YES' and panel_complete
                and yes >= 5 and ratio <= 2.5)
    new_count = max(baseline, round((n8 + n12) / 2)) if accepted else baseline
    return dict(recovery_accepted=bool(accepted), v75_count=int(new_count),
                grid8=int(n8), grid12=int(n12), ratio_8_12=ratio,
                local_yes=yes, full_gate=full, panel_complete=bool(panel_complete))


def compose(baseline: int, v7: int, gate: dict) -> int:
    """E2B experimental composition, not max(v7, v75)."""
    return int(gate['v75_count'] if gate['recovery_accepted'] else v7)


def atomic_json(path, data):
    target = Path(path); target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(target)
