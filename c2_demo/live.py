"""Lộc C2 V7 + V7.5 **real-model** single-query pipeline.

Uses original SHA-locked notebook utility cells and pinned official CountGD++
adapter from the existing group repository. Not a substitute for a GPU/asset
parity test. GT never enters the inference path. No replay/mock fallbacks.
"""
from __future__ import annotations
import ast
import gc
import hashlib
import inspect
import json
import os
import tempfile
import time
from pathlib import Path

from .contracts import (V7_SHA, V75_SHA, atomic_json, compose, no_gt, sha256, v75_gate, validate_instances)
from .frozen import load_frozen_b0
from .source_loader import original_namespace


def _cleanup(obj=None):
    if obj is not None:
        del obj
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _qwen(original: dict, revision: str):
    """Use existing repo's actual Qwen3-VL loader, not a dummy generator."""
    from countlab.integrations.qwen_unary import QwenRegionUnary
    if not revision or revision in {'main', 'latest', 'PENDING', 'REPLACE_WITH_EXACT_COMMIT_SHA'}:
        raise ValueError('Exact Qwen revision required; cannot use moving main')
    q = QwenRegionUnary(model_id='Qwen/Qwen3-VL-4B-Instruct', revision=revision)
    original.update(qwen_processor=q.processor, qwen_model=q.model,
                    processor=q.processor, model=q.model)
    return q


def _official(config):
    import torch
    from countlab.integrations.countgd_official import OfficialCountGD
    flags = config['protocol']['runtime_flags']
    torch.backends.cuda.matmul.allow_tf32 = flags['matmul_allow_tf32']
    torch.backends.cudnn.allow_tf32 = flags['cudnn_allow_tf32']
    torch.backends.cudnn.benchmark = flags['cudnn_benchmark']
    torch.use_deterministic_algorithms(flags['deterministic_algorithms'])
    return OfficialCountGD(config)


def _release_qwen(q, ns):
    for k in ('qwen_processor', 'qwen_model', 'processor', 'model'):
        ns.pop(k, None)
    if q is not None:
        if hasattr(q, 'generator'):
            q.generator = None
        if hasattr(q, 'model'):
            del q.model
        if hasattr(q, 'processor'):
            del q.processor
        del q
    _cleanup()


def _verify_v7(ns, image, target, baseline):
    """Run exact V7 contact-sheet Qwen calls and frozen decision evidence."""
    candidates = sorted(baseline, key=lambda c: (-float(c['confidence']), c['candidate_id']))[:80]
    rows = [{'candidate_id': c['candidate_id'], 'box_json': json.dumps(c['box_xyxy']),
             'score': float(c['confidence'])} for c in candidates]
    verified = []
    qcalls = 0
    raws = []
    for start in range(0, len(rows), 12):
        chunk = rows[start:start + 12]
        raw, _ = ns['qwen_verify_sheet'](image, target, chunk)
        qcalls += 1
        parsed = ns['parse_sheet_output'](raw, len(chunk))
        raws.append(raw)
        for index, row in enumerate(chunk):
            verified.append({**row, 'verdict': parsed.get(index, 'YES'),
                             'parse_fallback': index not in parsed})
    kept = [x for x in verified if x['verdict'] == 'YES']
    rejected = [x for x in verified if x['verdict'] == 'NO']
    decision = 'NONE'; confounder = ''; rep_box = None; discovery_raw = ''
    if rejected:
        subset = rejected[:6]
        discovery_raw, obj, _ = ns['qwen_discover_confounder'](image, target, subset)
        qcalls += 1
        if not isinstance(obj, dict):
            raise RuntimeError('Malformed V7 discovery JSON: refuse silent fallback')
        proposed = str(obj.get('confounder', '')).strip()
        try:
            rep = int(obj.get('representative_id', -1))
        except (TypeError, ValueError):
            rep = -1
        if (str(obj.get('decision', '')).upper() == 'USE' and proposed
                and not ns['labels_too_close'](proposed, target) and 0 <= rep < len(subset)):
            decision = 'USE'; confounder = proposed
            rep_box = json.loads(subset[rep]['box_json'])
    target_evidence, confounder_evidence, router_raw = 'WEAK', 'LOW', ''
    if baseline:
        keep_sheet = ns['make_sheet'](image, kept[:6], 'V4 KEEP candidates', 6)
        reject_sheet = ns['make_sheet'](image, rejected[:6], 'V4 REJECT candidates', 6)
        router_raw = ns['qwen_route_evidence'](image, target, keep_sheet, reject_sheet)
        qcalls += 1
        obj = ns['extract_json_object'](router_raw)
        if not isinstance(obj, dict):
            raise RuntimeError('Malformed V7 router JSON: refuse silent fallback')
        target_evidence = str(obj.get('target_evidence', 'WEAK')).upper()
        confounder_evidence = str(obj.get('confounder_evidence', 'LOW')).upper()
        if target_evidence not in {'STRONG', 'WEAK', 'NONE'}:
            raise RuntimeError('Invalid target_evidence')
        if confounder_evidence not in {'HIGH', 'MEDIUM', 'LOW', 'NONE'}:
            raise RuntimeError('Invalid confounder_evidence')
    n = len(baseline)
    filtered = n - len(rejected)
    ret = filtered/n if n else 1.0
    return {'baseline_count': n, 'v4_filtered_count': filtered,
            'verified_boxes': len(verified), 'verified': verified,
            'parse_fallbacks': sum(x['parse_fallback'] for x in verified),
            'retention_ratio': ret, 'target_consensus': min(len(kept), 6) >= 5 and ret >= .5,
            'decision': decision, 'confounder': confounder,
            'representative_box': rep_box, 'target_evidence': target_evidence,
            'confounder_evidence': confounder_evidence, 'qwen_calls': qcalls,
            'raw_sheets': raws, 'discovery_raw': discovery_raw, 'router_raw': router_raw,
            'gt_used': False}


def _bind_native_feedback(ns, provider, repo):
    """V7 original _predict with CountGD++ model; negative prompt path is NOT baseline."""
    source = Path(provider.config['repo']) / 'test_dataset.py'
    code = source.read_text(encoding='utf-8')
    cut = code.find('logging.basicConfig')
    if cut < 0:
        raise RuntimeError('Pinned upstream test_dataset.py prelude not found')
    tree = ast.parse(code[:cut])
    funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not {'_predict', 'get_box_coords_from_boxes'} <= funcs:
        raise RuntimeError('Pinned CountGD negative-feedback API unavailable')
    native = {'__name__': 'c2_pinned_native_feedback', '__file__': str(source)}
    oldcwd = os.getcwd()
    try:
        os.chdir(source.parent)
        exec(compile(code[:cut], str(source), 'exec'), native)
    finally:
        os.chdir(oldcwd)
    backend = provider.engine.backend
    native.update(model=backend.model, transform=backend.transform,
                  device=backend.device, CONF_THRESH=0.23)
    ns['ns'] = native


def _feedback(ns, evidence, image_path, target, provider):
    """Call BOTH V7 negative branches only if confounder gate says USE."""
    import torch
    b = int(evidence['baseline_count'])
    evidence['neg_text_count'] = b
    evidence['neg_text_exemplar_count'] = b
    evidence['feedback'] = {}
    evidence['extra_detector_forward_calls'] = 0
    if evidence['decision'] != 'USE':
        return evidence
    _bind_native_feedback(ns, provider, provider.config['repo'])
    counter = [0]
    handle = provider.engine.backend.model.register_forward_pre_hook(lambda *_: counter.__setitem__(0, counter[0] + 1))
    try:
        with torch.inference_mode():
            with provider.engine.seeded():
                text = ns['countgd_feedback'](image_path, target, evidence['confounder'], None, False)
            with provider.engine.seeded():
                exemplar = ns['countgd_feedback'](image_path, target, evidence['confounder'],
                                                  evidence['representative_box'], True)
        evidence['neg_text_count'] = int(text['count'])
        evidence['neg_text_exemplar_count'] = int(exemplar['count'])
        evidence['feedback'] = {'negative_text': text, 'negative_exemplar': exemplar}
        evidence['extra_detector_forward_calls'] = counter[0]
        if counter[0] < 2:
            raise RuntimeError('V7 feedback returned without 2 physical detector forwards')
    finally:
        handle.remove()
    return evidence


def _tile(ns, image_path, target, provider, image_id, out_dir):
    from PIL import Image
    from tempfile import TemporaryDirectory
    image = Image.open(image_path).convert('RGB')
    cost = {'tile_calls': 0, 'detector_forwards': 0}
    with TemporaryDirectory(prefix='c2_v75_tiles_') as td:
        tmp = Path(td) / 'tile.png'
        def count_adapter(im, tgt, exemplar, positive, negative, threshold, other):
            if exemplar['image'] is not im or exemplar['points'] or positive or negative or other or threshold != .23:
                raise ValueError('V7.5 CountGD invocation differs from frozen protocol')
            im.save(tmp, format='PNG')
            candidates = provider.infer(tmp, tgt, role='rescue', view_id=f'tile_{cost["tile_calls"]+1:06d}', image_id=image_id)
            cost['tile_calls'] += 1
            cost['detector_forwards'] += provider.runs[-1]['detector_calls']
            return [x['box_xyxy'] for x in candidates], [x['confidence'] for x in candidates], None
        ns['countgd_namespace'] = {'count': count_adapter}
        tiled = {'grid4': ns['count_tiled'](image, target, 4)}
        tiled['grid8'] = ns['count_tiled'](image, target, 8)
        tiled['grid12'] = ns['count_tiled'](image, target, 12) if len(tiled['grid8']) >= 6 else []
    ns.pop('countgd_namespace', None)
    atomic_json(out_dir / 'v75_tiles.json', tiled)
    return tiled, cost


def _gate_v75(ns, image_path, target, baseline, tiles, out_dir):
    from PIL import Image
    n8, n12 = len(tiles['grid8']), len(tiles['grid12'])
    full_label = 'NOT_RUN'; full_raw = ''; panel_raw = ''; labels = {}
    qcalls = 0; panel_complete = False
    if n8 >= 6 and n12 >= 6:
        image = Image.open(image_path).convert('RGB')
        full_raw = ns['full_presence'](image, target)
        qcalls += 1
        full_label = ns['parse_full'](full_raw)
        if full_label == 'YES':
            chosen = ns['choose_diverse'](tiles['grid12'], 6)
            if len(chosen) == 6:
                panel_raw, sheet = ns['local_confirmation'](image, target, chosen)
                qcalls += 1
                sheet.save(out_dir / 'v75_context.jpg', quality=87)
                labels = ns['parse_panel'](panel_raw, 6)
                panel_complete = len(labels) == 6
    result = v75_gate(baseline, n8, n12, full_label, labels, checked=panel_complete)
    result.update(grid4=len(tiles['grid4']), full_raw=full_raw, panel_raw=panel_raw,
                  qwen_calls=qcalls, gt_used=False)
    return result


def run_live(*, image_path: Path, query: str, query_id: str, source_repo: Path,
             official_config: Path, qwen_revision: str, out_dir: Path,
             mode: str, b0_directory: Path | None = None) -> dict:
    """Run actual V7+V7.5; writes GT-free stage artifacts or raises clearly.

    Modes: 'frozen-b0' reuses canonical baseline; 'full-live' runs baseline from pixels.
    The latter is not declared canonical until separate parity tests pass.
    """
    from PIL import Image
    from countlab.integrations.countgd_official import inspect_assets, validate_protocol
    if mode not in {'frozen-b0', 'full-live'}:
        raise ValueError('mode must be frozen-b0 or full-live')
    image_path = Path(image_path).resolve()
    source_repo = Path(source_repo).resolve()
    out_dir = Path(out_dir).resolve()
    if not image_path.is_file() or not source_repo.is_dir() or not query.strip():
        raise ValueError('Image/source repo/target query missing')
    if out_dir.exists():
        raise FileExistsError('Use a new output directory; never overwrite evidence')
    out_dir.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(Path(official_config).read_text(encoding='utf-8'))
    if 'official_countgd' in cfg:
        cfg = cfg['official_countgd']
    no_gt(cfg)
    validate_protocol(cfg)
    report = inspect_assets(cfg)
    atomic_json(out_dir / 'model_asset_gate.json', report)
    if report['blockers']:
        raise RuntimeError('Strict CountGD asset/runtime parity gate BLOCKED: ' + '; '.join(report['blockers']))
    if not qwen_revision or len(qwen_revision) < 8 or qwen_revision in ('main','latest'):
        raise ValueError('Pin an exact immutable Qwen revision, not main/latest')
    # Load and verify original notebooks BEFORE initializing any live GPU model.
    v7 = original_namespace(source_repo, 'v7')
    v75 = original_namespace(source_repo, 'v75')
    from countlab.integrations.qwen_unary import QwenRegionUnary
    image_sha = sha256(image_path)
    with Image.open(image_path) as img:
        image = img.convert('RGB')
    start = time.perf_counter()
    audit = {'method': 'C2_LOC_V7_PLUS_V75', 'execution': 'REAL_MODEL_INFERENCE',
             'model_parity': 'NOT_VERIFIED', 'canonical_b0_parity': 'UNVERIFIED',
             'mode': mode, 'query_id': query_id, 'query': query,
             'image_sha256': image_sha, 'image_size': list(image.size),
             'gt_used_for_inference': False, 'qwen_revision': qwen_revision,
             'source_sha256': {'v7_notebook': V7_SHA,
                               'v75_notebook': V75_SHA}}
    atomic_json(out_dir/'request.json', audit)
    provider = None
    if mode == 'frozen-b0':
        if b0_directory is None:
            raise ValueError('frozen-b0 mode requires --b0-directory')
        baseline = load_frozen_b0(b0_directory, query_id, image_path, query)
        audit['canonical_b0_parity'] = 'FROZEN_B0_REUSED_EXACT_SHA'
    else:
        provider = _official(cfg)
        baseline = provider.infer(image_path, query, role='baseline', image_id=image_path.name)
        audit['baseline_detector_runs'] = list(provider.runs)
        del provider
        _cleanup()
    validate_instances(baseline, image.size)
    atomic_json(out_dir/'stage1_baseline.json', {'count': len(baseline), 'candidates': baseline})
    q = _qwen(v7, qwen_revision)
    try:
        evidence = _verify_v7(v7, image, query, baseline)
        atomic_json(out_dir/'stage2_v7_qwen.json', evidence)
    finally:
        _release_qwen(q, v7)
    # Set up actual detector only for needed feedback/tiles. Sequential loading prevents
    # GPU OOM when CountGD++ + Qwen3-VL cannot coexist on one Tesla T4.
    need_feedback = evidence['decision'] == 'USE'
    need_tiles = len(baseline) <= 3
    if need_feedback or need_tiles:
        provider = _official(cfg)
        try:
            if need_feedback:
                _feedback(v7, evidence, image_path, query, provider)
            else:
                evidence.update(neg_text_count=len(baseline),
                                neg_text_exemplar_count=len(baseline),
                                feedback={}, extra_detector_forward_calls=0)
            route, v7_count, reason = v7['route_v7'](evidence)
            tiles = _tile(v75, image_path, query, provider, image_path.name, out_dir) if need_tiles else None
            audit['detector_runs_post_qwen'] = list(provider.runs)
        finally:
            # V7 notebook globals hold native model refs; release before Qwen V7.5.
            v7.pop('ns', None)
            del provider
            _cleanup()
    else:
        evidence.update(neg_text_count=len(baseline), neg_text_exemplar_count=len(baseline),
                        feedback={}, extra_detector_forward_calls=0)
        route, v7_count, reason = v7['route_v7'](evidence)
        tiles = None
    v7_result = {'baseline_count': len(baseline), 'v7_count': int(v7_count),
                 'v7_route': route, 'v7_reason': reason, 'evidence': evidence, 'gt_used': False}
    atomic_json(out_dir/'stage3_v7_feedback_and_route.json', v7_result)
    if tiles is not None:
        tiled, cost = tiles
        q = _qwen(v75, qwen_revision) if len(tiled['grid8']) >= 6 and len(tiled['grid12']) >= 6 else None
        try:
            gate = _gate_v75(v75, image_path, query, len(baseline), tiled, out_dir)
        finally:
            _release_qwen(q, v75)
        audit['v75_detector_cost'] = cost
    else:
        gate = v75_gate(len(baseline), 0, 0, 'NOT_TRIGGERED', {}, checked=False)
        gate.update(eligible=False, qwen_calls=0, grid4=0, gt_used=False)
    atomic_json(out_dir/'stage4_v75_gate.json', gate)
    result = {'schema': 'C2_LOC_V7_PLUS_V75_SINGLE_QUERY_V1',
              'mode': mode, 'count': compose(len(baseline), int(v7_count), gate),
              'baseline_count': len(baseline), 'v7_count': int(v7_count),
              'v75_standalone_count': gate['v75_count'],
              'recovery_eligible': bool(need_tiles),
              'recovery_accepted': gate['recovery_accepted'],
              'v7_route': route, 'query_id': query_id, 'query': query,
              'image_sha256': image_sha, 'gt_used_for_inference': False,
              'parity_status': audit['canonical_b0_parity'],
              'evidence_level': 'LIVE_INFERENCE_OUTPUT_NOT_CANONICAL_CERTIFICATE',
              'qwen_calls': evidence['qwen_calls'] + gate['qwen_calls'],
              'feedback_detector_forwards': evidence['extra_detector_forward_calls'],
              'tile_detector_forwards': audit.get('v75_detector_cost', {}).get('detector_forwards', 0),
              'token_generated': None, 'elapsed_seconds': time.perf_counter()-start}
    atomic_json(out_dir/'prediction.json', result)
    atomic_json(out_dir/'run_provenance.json', audit)
    return result
