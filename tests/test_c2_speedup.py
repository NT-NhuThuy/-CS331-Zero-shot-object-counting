"""Synthetic CPU contracts only: none of these tests is GPU parity evidence."""
import ast
import hashlib
import inspect
import json
import sys
import threading
import time
from types import SimpleNamespace
from pathlib import Path

import pytest
from PIL import Image

from c2_demo import benchmark, live, model_session, timing
from c2_demo.contracts import v7_route
from c2_demo.model_session import GIB, ModelSession
from c2_demo.timing import RequestTimings


REV = 'a' * 40


def fake_session(policy='resident', **overrides):
    options = dict(inventory=lambda: [dict(device='cuda:0', free_bytes=30*GIB)],
                   placement=lambda r, k: {'parameter_devices': [r.device]},
                   dispose=lambda r, k: setattr(r, 'disposed', True),
                   cleanup=lambda: None, transients=lambda r: r.runs.clear())
    options.update(overrides)
    return ModelSession(policy, **options)


def resource(device='cuda:0'):
    return SimpleNamespace(device=device, runs=[], disposed=False)


@pytest.mark.parametrize('policy,expected', [('resident', 1), ('sequential', 4)])
def test_load_counts_models_only_and_warm_schema(policy, expected):
    session = fake_session(policy)
    loads = []
    def factory():
        obj = resource(); loads.append(obj); return obj
    profiles = []
    for _ in range(2):
        profile = RequestTimings(); profiles.append(profile)
        with session.request({'asset': 'locked'}, REV, profile):
            session.prepare_resident(factory, factory)
            for kind in ('countgd', 'qwen', 'countgd', 'qwen'):
                with session.use(kind, factory) as obj:
                    if kind == 'countgd':
                        assert obj.runs == []
                        obj.runs.append({'request_only': True})
    assert session.load_counts == dict(countgd=expected, qwen=expected)
    assert profiles[0].metadata['cold_start'] is True
    assert profiles[1].metadata['warm_request'] is True
    assert profiles[1].metadata['prediction_cache'] is False
    assert profiles[1].metadata['model_loads']['countgd'] == (0 if policy == 'resident' else 2)
    session.close()
    assert all(obj.disposed for obj in loads)


@pytest.mark.parametrize('field', ['config', 'revision'])
def test_cache_identity_invalidates_models(field):
    session = fake_session(); old = resource()
    with session.request({'x': 1}, REV, RequestTimings()):
        with session.use('countgd', lambda: old): pass
    config, revision = ({'x': 2}, REV) if field == 'config' else ({'x': 1}, 'b'*40)
    profile = RequestTimings()
    with session.request(config, revision, profile):
        assert old.disposed and session.resources == {}
        assert profile.metadata['cold_start']


def test_request_failure_invalidates_without_retry():
    session = fake_session(); obj = resource()
    with pytest.raises(ValueError, match='scientific failure'):
        with session.request({}, REV, RequestTimings()):
            with session.use('countgd', lambda: obj):
                raise ValueError('scientific failure')
    assert obj.disposed and session.key is None and not session.resources
    assert session.load_counts['countgd'] == 1


@pytest.mark.parametrize('policy', ['auto', 'resident', 'split-resident'])
def test_low_memory_uses_sequential_before_load(policy):
    session = fake_session(policy, inventory=lambda: [dict(free_bytes=8*GIB)])
    with session.request({}, REV, RequestTimings()):
        assert session.active_policy == 'sequential'
        assert 'admission failed' in session.fallback_reason


def test_split_checks_observed_placement_and_falls_back_before_inference():
    session = fake_session('split-resident', inventory=lambda: [
        dict(free_bytes=16*GIB), dict(free_bytes=16*GIB)])
    objects = []
    def factory():
        obj = resource(); objects.append(obj); return obj
    with session.request({}, REV, RequestTimings()):
        session.prepare_resident(factory, factory)  # Qwen wrongly on cuda:0
        assert session.active_policy == 'sequential'
        assert 'expected cuda:1' in session.fallback_reason
        assert not session.resources
        assert all(obj.disposed for obj in objects)


def test_non_memory_loader_failure_does_not_fallback():
    session = fake_session()
    def bad(): raise ValueError('asset SHA mismatch')
    with pytest.raises(ValueError, match='SHA mismatch'):
        with session.request({}, REV, RequestTimings()):
            session.prepare_resident(bad, bad)
    assert session.key is None


def test_only_actual_cuda_oom_falls_back_before_inference(monkeypatch):
    class OOM(Exception): pass
    monkeypatch.setattr(model_session, 'is_cuda_oom', lambda e: isinstance(e, OOM))
    session = fake_session()
    def oom(): raise OOM('memory')
    with session.request({}, REV, RequestTimings()):
        session.prepare_resident(resource, oom)
        assert session.active_policy == 'sequential' and not session.resources
        assert 'BEFORE any inference' in session.fallback_reason


def test_split_success_keeps_both_verified_devices():
    session = fake_session('split-resident', inventory=lambda: [
        dict(free_bytes=16*GIB), dict(free_bytes=16*GIB)])
    with session.request({}, REV, RequestTimings()):
        session.prepare_resident(resource, lambda: resource('cuda:1'))
        assert session.active_policy == 'split-resident'
        assert session.qwen_device == 'cuda:1'
        assert set(session.resources) == {'countgd', 'qwen'}
    session.close()


def test_post_load_headroom_fallback():
    calls = [0]
    def inventory():
        calls[0] += 1
        return [dict(free_bytes=(30 if calls[0] == 1 else 1)*GIB)]
    session = fake_session(inventory=inventory)
    with session.request({}, REV, RequestTimings()):
        session.prepare_resident(resource, resource)
        assert session.active_policy == 'sequential'
        assert 'headroom' in session.fallback_reason


def test_global_lock_serializes_different_sessions():
    active = []; observed = []; errors = []
    def run():
        try:
            with fake_session('sequential').request({}, REV, RequestTimings()):
                active.append(1); observed.append(len(active)); time.sleep(.02); active.pop()
        except BaseException as e: errors.append(e)
    threads = [threading.Thread(target=run) for _ in range(3)]
    for thread in threads: thread.start()
    for thread in threads: thread.join(timeout=5)
    assert not errors and observed == [1, 1, 1]


def test_timing_schema_failed_and_not_run(monkeypatch):
    ticks = iter(range(30)); sync = []
    monkeypatch.setattr(timing, 'cuda_peaks', lambda: None)
    profile = RequestTimings(clock=lambda: next(ticks), sync=lambda: sync.append(1))
    with pytest.raises(RuntimeError):
        with profile.stage('router', gpu=True): raise RuntimeError('bad')
    report = profile.report('FAILED')
    assert report['schema'] == 'C2_LATENCY_V1'
    assert report['stages']['router'] == dict(seconds=1, calls=1, status='FAILED')
    assert report['stages']['v75_grid12']['status'] == 'NOT_RUN'
    assert report['gpu_metrics_status'] == 'NOT_MEASURED' and sync == [1, 1]


def test_peak_aggregation_survives_official_per_image_resets(monkeypatch):
    values = iter([[dict(device='cuda:0', peak_allocated_bytes=100, peak_reserved_bytes=200)],
                   [dict(device='cuda:0', peak_allocated_bytes=20, peak_reserved_bytes=40)]])
    monkeypatch.setattr(timing, 'cuda_peaks', lambda: next(values))
    profile = RequestTimings(); profile.capture_peaks(); profile.capture_peaks()
    assert profile.metadata['peak_vram_snapshot'][0]['peak_allocated_bytes'] == 100


@pytest.mark.parametrize('revision', ['main', '', 'a'*39])
def test_qwen_requires_immutable_revision_before_import(revision):
    with pytest.raises(ValueError, match='40-hex'):
        model_session.load_qwen(revision)


def test_offline_cache_failure_never_downloads_or_substitutes(monkeypatch):
    class Missing(Exception): pass
    calls = []
    def snapshot(*args, **kwargs):
        calls.append((args, kwargs)); raise Missing()
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(snapshot_download=snapshot))
    monkeypatch.setitem(sys.modules, 'huggingface_hub.errors', SimpleNamespace(LocalEntryNotFoundError=Missing))
    with pytest.raises(RuntimeError, match='unavailable offline'):
        model_session.load_qwen(REV, offline=True)
    assert len(calls) == 1 and calls[0][1]['local_files_only'] is True
    assert calls[0][1]['revision'] == REV


def test_runtime_flag_drift_fails_closed(monkeypatch):
    flags = dict(matmul_allow_tf32=False, cudnn_allow_tf32=False,
                 cudnn_benchmark=False, deterministic_algorithms=True)
    torch = SimpleNamespace(backends=SimpleNamespace(
        cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=False)),
        cudnn=SimpleNamespace(allow_tf32=False, benchmark=False)),
        are_deterministic_algorithms_enabled=lambda: True)
    monkeypatch.setitem(sys.modules, 'torch', torch)
    live._verify_runtime_flags({'protocol': {'runtime_flags': flags}})
    torch.backends.cuda.matmul.allow_tf32 = True
    with pytest.raises(RuntimeError, match='runtime flags changed'):
        live._verify_runtime_flags({'protocol': {'runtime_flags': flags}})


def install_fake_pipeline(monkeypatch, tmp_path, baseline_count):
    """Exercise orchestration only; GPU/locked notebook internals stay unmeasured."""
    from countlab.integrations import countgd_official
    assets = []
    monkeypatch.setattr(countgd_official, 'validate_protocol', lambda cfg: None)
    def check(cfg): assets.append(1); return {'blockers': []}
    monkeypatch.setattr(countgd_official, 'inspect_assets', check)
    monkeypatch.setattr(live, '_verify_runtime_flags', lambda cfg: None)
    monkeypatch.setattr(live, 'original_namespace', lambda repo, v: {'route_v7': v7_route})
    monkeypatch.setattr(live, '_verify_v7', lambda ns, image, query, baseline, **kw: dict(
        baseline_count=len(baseline), v4_filtered_count=len(baseline), target_evidence='STRONG',
        target_consensus=True, decision='NONE', qwen_calls=2, raw_sheet_outputs=['YES']))
    loads = []
    class Provider:
        device = 'cuda:0'
        def __init__(self): self.runs = []; self.disposed = False; loads.append('countgd')
        def infer(self, *a, **kw):
            self.runs.append({'detector_calls': 2})
            return [dict(candidate_id=str(i), box_xyxy=[i, 0, i+1, 2], confidence=.7)
                    for i in range(baseline_count)]
    monkeypatch.setattr(live, '_official', lambda cfg: Provider())
    def qwen(*a, **kw):
        loads.append('qwen'); return SimpleNamespace(
            device='cuda:0', model=object(), processor=object(), disposed=False)
    monkeypatch.setattr(live, '_qwen', qwen)
    def tile(ns, image, target, provider, image_id, out, **kw):
        from c2_demo.contracts import atomic_json
        tiles = {'grid4': [[1, 1, 2, 2]], 'grid8': [[1, 1, 2, 2]]*6,
                 'grid12': [[1, 1, 2, 2]]*6}
        atomic_json(out/'v75_tiles.json', tiles)
        return tiles, dict(tile_calls=224, detector_forwards=448)
    monkeypatch.setattr(live, '_tile', tile)
    def gate(ns, image, target, baseline, tiles, out):
        from c2_demo.contracts import v75_gate
        result = v75_gate(baseline, 6, 6, 'YES', {i:'YES' for i in range(6)}, checked=True)
        result.update(qwen_calls=2, gt_used=False); return result
    monkeypatch.setattr(live, '_gate_v75', gate)
    image = tmp_path/'image.png'; Image.new('RGB', (30, 30)).save(image)
    config = tmp_path/'config.json'; config.write_text('{}')
    args = dict(image_path=image, query='cat', query_id='synthetic', source_repo=tmp_path,
                official_config=config, qwen_revision=REV, mode='full-live')
    return args, assets, loads


@pytest.mark.parametrize('baseline_count', [2, 4])
def test_full_flow_same_scientific_outputs_each_policy_and_warm(monkeypatch, tmp_path, baseline_count):
    args, assets, loads = install_fake_pipeline(monkeypatch, tmp_path, baseline_count)
    payloads = []
    for policy in ('sequential', 'resident'):
        session = fake_session(policy)
        for i in range(2):
            out = tmp_path/f'{policy}_{i}'
            result = live.run_live(**args, out_dir=out, session=session)
            payloads.append(benchmark.scientific_payload(out))
            assert result['v75_execution_status'] == ('FULL_ORIGINAL_GATE' if baseline_count <= 3
                                                       else 'NOT_TRIGGERED_BY_GATE')
            assert result['tile_detector_forwards'] == (448 if baseline_count <= 3 else 0)
            assert result['qwen_calls'] == (4 if baseline_count <= 3 else 2)
        session.close()
    assert len(assets) == 4  # validation is never skipped on warm cache hits
    assert all(p == payloads[0] for p in payloads)
    assert payloads[0]['prediction']['gt_used_for_inference'] is False
    assert loads.count('countgd') == (5 if baseline_count <= 3 else 3)
    assert loads.count('qwen') == (5 if baseline_count <= 3 else 3)


def test_asset_failure_writes_failure_not_prediction(monkeypatch, tmp_path):
    args, _, loads = install_fake_pipeline(monkeypatch, tmp_path, 4)
    from countlab.integrations import countgd_official
    monkeypatch.setattr(countgd_official, 'inspect_assets', lambda cfg: {'blockers': ['SHA mismatch']})
    out = tmp_path/'failed'
    with pytest.raises(RuntimeError, match='SHA mismatch'):
        live.run_live(**args, out_dir=out)
    assert not loads and (out/'FAILED.json').is_file() and not (out/'prediction.json').exists()
    assert json.loads((out/'timings.json').read_text())['status'] == 'FAILED'
    with pytest.raises(ValueError): benchmark.scientific_payload(out)


def test_existing_outputs_never_modified_by_cli_or_benchmark(monkeypatch, tmp_path):
    from c2_demo import live_cli
    out = tmp_path/'existing'; out.mkdir(); (out/'untouched').write_text('locked')
    image = tmp_path/'image.png'; Image.new('RGB', (10, 10)).save(image)
    common = ['--image', str(image), '--query', 'cat', '--query-id', 'x',
              '--repo', str(tmp_path), '--official-config', 'unused',
              '--qwen-revision', REV, '--out-dir', str(out)]
    assert live_cli.main(common) == 2
    monkeypatch.setattr(benchmark, 'gpu_inventory', lambda: [1])
    with pytest.raises(FileExistsError): benchmark.main(common+['--execute-gpu'])
    assert list(out.iterdir()) == [out/'untouched']


def test_benchmark_plan_does_not_import_gpu_or_create_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(benchmark, 'gpu_inventory', lambda: pytest.fail('GPU probed in plan-only'))
    out = tmp_path/'none'
    result = benchmark.main(['--image', 'missing', '--query', 'cat', '--query-id', 'x',
        '--official-config', 'missing', '--qwen-revision', REV, '--out-dir', str(out)])
    assert result == 0 and not out.exists()
    assert json.loads(capsys.readouterr().out)['speedup'] == 'NOT_MEASURED'


def test_benchmark_statistics_and_output_mismatch_gate():
    assert benchmark.summarize([2, 3])['median_seconds'] is None
    assert benchmark.summarize([2, 3, 4])['p95_seconds'] is None
    assert benchmark.summarize(list(range(20)))['p95_seconds'] == 18
    def arm(digest):
        return dict(warm=benchmark.summarize([2, 3, 4]), runs=[dict(scientific_sha256=digest,
                    timings={'stages': {'router': {'seconds': 1}}}) for _ in range(4)])
    good = arm('same')
    assert benchmark.comparison(good, good)['status'] == 'PASS_SAME_SCIENTIFIC_OUTPUTS'
    bad = benchmark.comparison(good, arm('changed'))
    assert bad['status'] == 'FAIL_CHANGED_OUTPUTS' and bad['warm_speedup'] is None


def test_raw_artifacts_required_for_comparison(monkeypatch, tmp_path):
    args, _, _ = install_fake_pipeline(monkeypatch, tmp_path, 4)
    out = tmp_path/'run'; live.run_live(**args, out_dir=out, session=fake_session())
    (out/'stage2_v7_qwen.json').unlink()
    with pytest.raises(FileNotFoundError): benchmark.scientific_payload(out)


def test_raw_detector_hashes_participate_in_comparison(monkeypatch, tmp_path):
    args, _, _ = install_fake_pipeline(monkeypatch, tmp_path, 4)
    out = tmp_path/'run'; live.run_live(**args, out_dir=out, session=fake_session())
    before = benchmark.scientific_payload(out)
    file = out/'run_provenance.json'; data = json.loads(file.read_text())
    data['baseline_detector_runs'][0]['first_stage_raw_sha256'] = 'changed'
    file.write_text(json.dumps(data))
    assert benchmark.scientific_payload(out) != before


def test_warm_request_asset_mismatch_still_blocks(monkeypatch, tmp_path):
    args, _, _ = install_fake_pipeline(monkeypatch, tmp_path, 4)
    session = fake_session()
    live.run_live(**args, out_dir=tmp_path/'first', session=session)
    loads = dict(session.load_counts)
    from countlab.integrations import countgd_official
    monkeypatch.setattr(countgd_official, 'inspect_assets', lambda cfg: {'blockers': ['modified asset']})
    with pytest.raises(RuntimeError, match='modified asset'):
        live.run_live(**args, out_dir=tmp_path/'warm', session=session)
    assert session.load_counts == loads and not (tmp_path/'warm/prediction.json').exists()
    session.close()


def test_benchmark_identity_detects_config_and_image_changes(tmp_path):
    image = tmp_path/'image'; config = tmp_path/'config'
    image.write_bytes(b'image'); config.write_bytes(b'config')
    args = SimpleNamespace(image=image, official_config=config, query='cat', query_id='x',
                           qwen_revision=REV, mode='full-live')
    before = benchmark.input_identity(args)
    config.write_bytes(b'newconfig')
    assert benchmark.input_identity(args) != before
    config.write_bytes(b'config'); image.write_bytes(b'newimage')
    assert benchmark.input_identity(args) != before


def test_request_transients_release_tensor_refs():
    obj = SimpleNamespace(runs=[1], engine=SimpleNamespace(output=object(), tensor=object(),
                                                         nested=object(), caption='cat'))
    model_session.release_transients(obj)
    assert obj.runs == [] and vars(obj.engine) == {}


def test_runtime_source_helpers_locked_against_algorithm_edits():
    # Hashes of baseline AST, after removing profiling-only context managers and
    # optional profile argument. They cover _verify_v7, _tile and _gate_v75.
    class WithoutProfiling(ast.NodeTransformer):
        def visit_FunctionDef(self, node):
            node.args.args = [a for a in node.args.args if a.arg != 'profile']
            if node.args.defaults: node.args.defaults = []
            return self.generic_visit(node)
        def visit_With(self, node):
            if any(isinstance(i.context_expr, ast.Call) and
                   isinstance(i.context_expr.func, ast.Name) and i.context_expr.func.id == 'stage'
                   for i in node.items):
                return [self.visit(n) for n in node.body]
            return self.generic_visit(node)
        def visit_If(self, node):
            if ast.unparse(node.test) == 'profile is not None': return None
            node = self.generic_visit(node)
            if (len(node.body) == len(node.orelse) == 1
                    and isinstance(node.body[0], ast.Assign) and isinstance(node.orelse[0], ast.Assign)
                    and ast.dump(node.body[0].targets[0]) == ast.dump(node.orelse[0].targets[0])):
                return ast.Assign(targets=node.body[0].targets,
                    value=ast.IfExp(test=node.test, body=node.body[0].value, orelse=node.orelse[0].value))
            return node
    expected = HELPER_HASHES
    for name, digest in expected.items():
        tree = WithoutProfiling().visit(ast.parse(inspect.getsource(getattr(live, name))))
        dump = ast.dump(tree, include_attributes=False).replace(', type_params=[]', '')
        assert hashlib.sha256(dump.encode()).hexdigest() == digest


HELPER_HASHES = {  # untouched integration base f3e7607, AST (not GPU parity)
    '_verify_v7': '6fde1ce17c1e24e5e2e7680bc3f38e400051a56e25c2906545d88cfc651a06c2',
    '_tile': 'dc7eb7978ed6c2074e9d96be97c492e52d3352089bdd4569daf08b91e6c94b6f',
    '_gate_v75': 'bdf55dcae3c6b3aca7a10e1f5b813f125340482710ef785cb83692ac28776c11',
}
