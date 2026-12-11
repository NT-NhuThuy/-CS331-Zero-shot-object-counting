"""Synthetic CPU-only acceptance. Fake CUDA devices are never GPU evidence."""
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest

from c2_demo import gpu_audit, model_session, timing, profiling_benchmark, benchmark
from c2_demo.contracts import atomic_json
from c2_demo.gpu_audit import ResourceBlocked, placement_audit, install_io_audit
from c2_demo.model_session import ModelSession, GIB
from c2_demo.service import C2InferenceService, ServiceConfig, create_app
from c2_demo.timing import RequestTimings


class Tensor:
    def __init__(self, device='cuda:0'):
        self.device, self.dtype, self.shape = device, 'float16', (2, 3)
    def numel(self): return 6


class Module:
    def __init__(self, devices=('cuda:0',), buffer_devices=(), mapping=None, layers=None):
        self.weights = [Tensor(d) for d in devices]
        self.buf = [Tensor(d) for d in buffer_devices]
        self.hf_device_map = mapping or {}
        self.layers = layers or []
        self.pre_hooks, self.post_hooks, self.calls = [], [], []
    def parameters(self, recurse=True):
        return iter(self.weights + ([p for layer in self.layers for p in layer.parameters()] if recurse else []))
    def buffers(self, recurse=True): return iter(self.buf)
    def named_parameters(self):
        return [(str(i), p) for i, p in enumerate(self.parameters())]
    def named_buffers(self): return [(str(i), p) for i, p in enumerate(self.buffers())]
    def named_modules(self):
        return [('', self)] + [(f'model.language_model.layers.{i}', layer) for i, layer in enumerate(self.layers)]
    def get_input_embeddings(self): return self
    def generate(self, **kwargs):
        self.calls.append(kwargs); return Tensor('cuda:0')
    def register_forward_pre_hook(self, hook, **kwargs):
        self.pre_hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.pre_hooks.remove(hook))
    def register_forward_hook(self, hook):
        self.post_hooks.append(hook)
        return SimpleNamespace(remove=lambda: self.post_hooks.remove(hook))


def test_all_36_layers_and_buffers_audited():
    model = Module(layers=[Module() for _ in range(36)], buffer_devices=['cuda:0'])
    proof = placement_audit(model, {'cuda:0'})
    assert proof['gpu_only_verified'] and proof['language_layer_counts'] == {'gpu': 36}
    assert proof['buffer_devices'] == ['cuda:0']


@pytest.mark.parametrize('offload', ['cpu', 'meta'])
def test_partial_24_of_36_layer_offload_is_not_gpu_only(offload):
    model = Module(layers=[Module() for _ in range(12)] + [Module([offload]) for _ in range(24)])
    if offload == 'meta': model.hf_device_map = {'model.language_model.layers.12': 'disk'}
    proof = placement_audit(model, {'cuda:0'})
    assert not proof['gpu_only_verified'] and proof['offload_detected']
    assert proof['language_layer_counts']['gpu'] == 12
    assert proof['language_layer_counts']['cpu' if offload == 'cpu' else 'disk'] == 24


@pytest.mark.parametrize('cause', ['cpu_buffer', 'disk_map', 'offload_hook', 'nested_hook', 'no_parameters'])
def test_not_just_first_parameter(cause):
    model = Module()
    if cause == 'cpu_buffer': model.buf.append(Tensor('cpu'))
    if cause == 'disk_map': model.hf_device_map = {'hidden': 'disk'}
    if cause == 'offload_hook': model._hf_hook = SimpleNamespace(offload=True)
    if cause == 'nested_hook': model._hf_hook = SimpleNamespace(hooks=[SimpleNamespace(offload=True)])
    if cause == 'no_parameters': model.weights = []
    assert not placement_audit(model, {'cuda:0'})['gpu_only_verified']


def test_generation_observer_preserves_args_and_restores_method():
    model = Module(); original = model.generate; rows = []
    q = SimpleNamespace(model=model)
    close = install_io_audit(q, 'qwen', allowed_devices={'cuda:0'}, strict=True, emit=rows.append)
    inputs = {'input_ids': Tensor(), 'pixel_values': Tensor(), 'max_new_tokens': 123, 'do_sample': False}
    output = model.generate(**inputs)
    assert model.calls == [inputs] and output.device == 'cuda:0'
    assert [r['event'] for r in rows] == ['generation_inputs', 'embedding_placement', 'generation_outputs']
    close(); assert model.generate == original


@pytest.mark.parametrize('field', ['input_ids', 'pixel_values'])
def test_wrong_token_or_image_input_device_rejected_before_generation(field):
    model = Module(); q = SimpleNamespace(model=model)
    close = install_io_audit(q, 'qwen', allowed_devices={'cuda:0'}, strict=True, emit=lambda r: None)
    kwargs = dict(input_ids=Tensor(), pixel_values=Tensor()); kwargs[field] = Tensor('cpu')
    with pytest.raises(ResourceBlocked, match='wrong CUDA'):
        model.generate(**kwargs)
    assert not model.calls
    close()


def test_wrong_generated_output_device_rejected():
    model = Module(); model.generate = lambda **kw: Tensor('cpu')
    close = install_io_audit(SimpleNamespace(model=model), 'qwen', allowed_devices={'cuda:0'},
                             strict=True, emit=lambda r: None)
    with pytest.raises(ResourceBlocked): model.generate(input_ids=Tensor())
    close()


def test_countgd_hooks_observe_actual_nested_tensor_without_mutation():
    model = Module(); r = SimpleNamespace(engine=SimpleNamespace(backend=SimpleNamespace(model=model)))
    rows = []
    close = install_io_audit(r, 'countgd', allowed_devices={'cuda:0'}, strict=True, emit=rows.append)
    nested = SimpleNamespace(tensors=Tensor(), mask=Tensor())
    model.pre_hooks[0](model, (nested,), {'captions': ['keyboard keys .']})
    model.post_hooks[0](model, (), {'pred_boxes': Tensor(), 'pred_logits': Tensor()})
    assert rows[0]['tensors'][0]['name'].endswith('.tensors')
    assert nested.tensors.device == 'cuda:0'
    close(); assert model.pre_hooks == model.post_hooks == []


def synthetic_session(policy='sequential', strict=True, **overrides):
    options = dict(strict_gpu_only=strict,
        inventory=lambda: [dict(device='cuda:0', free_bytes=30*GIB)], cleanup=lambda: None,
        resource_probe=lambda *a, **kw: {'status': 'OBSERVED', 'evidence_origin': 'CPU_SYNTHETIC_NOT_GPU'},
        transients=lambda r: None)
    options.update(overrides)
    return ModelSession(policy, **options)


@pytest.mark.parametrize('strict', [False, True])
def test_sequential_offload_allowed_only_without_strict(strict):
    session = synthetic_session(strict=strict)
    q = SimpleNamespace(model=Module(['cpu']), processor=object(), generator=None)
    def run():
        with session.request({}, 'a'*40, RequestTimings()):
            with session.use('qwen', lambda: q): pass
    if strict:
        with pytest.raises(ResourceBlocked): run()
        assert not hasattr(q, 'model') and session.key is None
    else:
        run(); assert session.active_policy == 'sequential'


@pytest.mark.parametrize('inventory', [[], [{'free_bytes': None}], [{'free_bytes': 0}]])
def test_strict_missing_resource_information_blocks_before_load(inventory):
    session = synthetic_session(inventory=lambda: inventory)
    with pytest.raises(ResourceBlocked):
        with session.request({}, 'a'*40, RequestTimings()):
            pytest.fail('strict preflight should reject admission')


def test_strict_admission_never_downgrades_to_sequential():
    session = synthetic_session('resident', inventory=lambda: [dict(free_bytes=8*GIB)])
    with pytest.raises(ResourceBlocked, match='no policy downgrade'):
        with session.request({}, 'a'*40, RequestTimings()): pass
    assert session.load_counts == {'countgd': 0, 'qwen': 0}


def test_strict_oom_invalidates_no_retry(monkeypatch):
    class OOM(Exception): pass
    monkeypatch.setattr(model_session, 'is_cuda_oom', lambda e: isinstance(e, OOM))
    session = synthetic_session(); calls = []
    def fail(): calls.append(1); raise OOM()
    with pytest.raises(ResourceBlocked, match='no retry'):
        with session.request({}, 'a'*40, RequestTimings()):
            with session.use('qwen', fail): pass
    assert calls == [1] and session.key is None and not session.resources


def test_reused_buffer_drift_blocks_strict_warm_request():
    session = synthetic_session('resident')
    q = SimpleNamespace(model=Module(), processor=object(), generator=None)
    with session.request({}, 'a'*40, RequestTimings()):
        with session.use('qwen', lambda: q): pass
    q.model.buf.append(Tensor('cpu'))
    with pytest.raises(ResourceBlocked):
        with session.request({}, 'a'*40, RequestTimings()):
            with session.use('qwen', lambda: pytest.fail('unexpected reload')): pass
    assert session.resources == {} and not hasattr(q, 'model')


def test_wrong_gpu_buffer_rejected_even_when_all_tensors_are_cuda():
    session = synthetic_session()
    q = SimpleNamespace(model=Module(buffer_devices=['cuda:1']), processor=object(), generator=None)
    with pytest.raises(ResourceBlocked, match='buffer on wrong GPU'):
        with session.request({}, 'a'*40, RequestTimings()):
            with session.use('qwen', lambda: q): pass


def test_missing_generation_output_proof_cannot_pass_strict_contract():
    session = synthetic_session()
    with pytest.raises(ResourceBlocked, match='Missing verified actual GPU'):
        with session.request({}, 'a'*40, RequestTimings()):
            session._emit_io({'model': 'qwen', 'event': 'generation_inputs', 'gpu_only_verified': True})
            session.verify_io({'qwen'})


@pytest.mark.parametrize('input_ok', [False, True])
def test_gpu_only_result_requires_input_and_output_proof_even_without_strict(input_ok):
    session = synthetic_session(strict=False); profile = RequestTimings()
    with session.request({}, 'a'*40, profile):
        session.observed_placement = {'qwen': {'gpu_only_verified': True, 'parameter_devices': ['cuda:0']}}
        profile.metadata['expected_io_models'] = ['qwen']
        session._emit_io({'model': 'qwen', 'event': 'generation_inputs', 'gpu_only_verified': input_ok})
        session._emit_io({'model': 'qwen', 'event': 'generation_outputs', 'gpu_only_verified': True})
    assert profile.metadata['model_gpu_only_verified'] is True
    assert profile.metadata['gpu_only_verified'] is input_ok


def test_cleanup_attempts_all_models_and_invalidates_even_if_one_dispose_fails():
    calls = []
    def dispose(r, kind):
        calls.append(kind)
        if kind == 'countgd': raise RuntimeError('synthetic release failure')
    session = synthetic_session(dispose=dispose)
    session.resources = {'countgd': object(), 'qwen': object()}
    session.key = 'old'
    with pytest.raises(RuntimeError, match='cleanup incomplete'): session.close()
    assert calls == ['countgd', 'qwen'] and session.resources == {} and session.key is None


def test_resource_snapshot_uuid_process_mapping_without_command_lines(monkeypatch):
    cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
        mem_get_info=lambda i: (5, 10), get_device_properties=lambda i: SimpleNamespace(name='GPU', uuid='GPU-1'),
        memory_allocated=lambda i: 2, memory_reserved=lambda i: 3)
    torch = SimpleNamespace(cuda=cuda, __version__='synthetic', version=SimpleNamespace(cuda='synthetic'))
    monkeypatch.setattr(gpu_audit, 'competing_processes', lambda: {'status': 'OBSERVED',
        'processes': [dict(gpu_uuid='GPU-1', pid=123, used_mib=10, this_process=False)]})
    result = gpu_audit.memory_snapshot(torch_module=torch, include_processes=True)
    assert result['status'] == 'OBSERVED' and result['sharing'] == 'SHARED'
    assert result['devices'][0]['used_bytes'] == 5
    assert result['exclusive_access'] == 'NOT_PROVEN'


def test_sync_only_participating_gpu(monkeypatch):
    calls = []
    cuda = SimpleNamespace(is_initialized=lambda: True, device_count=lambda: 3,
                           synchronize=lambda i: calls.append(i))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=cuda))
    timing.cuda_sync([1]); assert calls == [1]


def test_low_overhead_disables_sync_and_vram_sampling():
    p = RequestTimings(mode='low-overhead', sync=lambda: pytest.fail('unexpected sync'))
    p.observer = lambda *a: pytest.fail('unexpected sampling')
    with p.stage('router', gpu=True): pass
    report = p.report('CPU_SYNTHETIC')
    assert report['cuda_sync_overhead_seconds'] == 0
    assert report['gpu_metrics_status'] == 'NOT_MEASURED'
    assert report['events'][0]['cuda_synchronized'] is False


def test_cpu_microbenchmark_is_not_gpu_evidence():
    result = profiling_benchmark.measure(10)
    assert result['status'] == 'CPU_MICROBENCHMARK_ONLY'
    assert result['modes']['full']['cuda_sync_overhead_seconds'] is None


def service_fixture(tmp_path, *, clock=None, deadline=1000, fail=False):
    inputs = tmp_path/'inputs'; inputs.mkdir()
    image = inputs/'image.png'; image.write_bytes(b'synthetic-not-a-real-inference-input')
    session = synthetic_session(strict=False)
    calls, starts = [], []
    def startup(directory):
        starts.append(1); session.load_counts = dict(countgd=1, qwen=1)
        session.observed_placement = {'qwen': {'gpu_only_verified': True}}
        return {'status': 'CPU_SYNTHETIC_PRELOAD_NOT_GPU_EVIDENCE'}
    def predict(**kw):
        calls.append(kw['session'])
        out = kw['out_dir']; out.mkdir(parents=True, exist_ok=False)
        atomic_json(out/'output_owner.json', {'owner': kw['evidence_owner']})
        if fail: raise ResourceBlocked('synthetic OOM')
        session.hits['qwen'] += 1
        atomic_json(out/'timings.json', {'metadata': dict(effective_policy='sequential',
            gpu_only_verified=True, model_loads={'countgd': 0, 'qwen': 0},
            model_cache_hits={'qwen': 1}, io_models_observed=['countgd', 'qwen'])})
        atomic_json(out/'run_provenance.json', {'baseline_detector_runs': [{'detector_calls': 2}]})
        atomic_json(out/'prediction.json', {'evidence': 'CPU_SYNTHETIC_ONLY'})
        return dict(count=7, baseline_count=3, v7_count=1, v75_standalone_count=7,
                    recovery_accepted=True, feedback_detector_forwards=2,
                    tile_detector_forwards=448, qwen_calls=4, v75_execution_status='FULL_ORIGINAL_GATE')
    service = C2InferenceService(ServiceConfig(tmp_path, tmp_path/'config', 'a'*40,
        tmp_path/'runs', inputs, request_timeout=deadline), session=session, startup=startup,
        predictor=predict, watchdog=False, **({'clock': clock} if clock else {}))
    request = dict(image_path=str(image), query='synthetic', query_id='CPU_ONLY')
    return service, request, calls, starts


def test_service_start_predict_three_close_same_session(tmp_path):
    service, request, calls, starts = service_fixture(tmp_path)
    assert service.predict(request)['status'] == 'NOT_READY'
    assert service.start()['status'] == service.start()['status'] == 'READY'
    for i in range(3):
        response = service.predict({**request, 'run_id': 'run_'+str(i)})
        assert response['status'] == 'COMPLETED_LIVE' and response['detector_forwards'] == 452
        assert response['canonical_parity'] == 'NOT_CANONICAL_B0_PARITY_CERTIFIED'
    assert starts == [1] and all(s is service.session for s in calls)
    assert len(calls) == 3 and service.close()['status'] == 'CLOSED'
    assert service.close()['status'] == 'CLOSED'


@pytest.mark.parametrize('extra', [{'ground_truth_count': 7}, {'fresh_baseline': {}}, {'mode': 'replay'}])
def test_service_rejects_gt_replay_and_unverified_shared_evidence(tmp_path, extra):
    service, request, calls, _ = service_fixture(tmp_path); service.start()
    assert service.predict({**request, **extra})['status'] == 'INVALID_REQUEST'
    assert not calls


def test_image_allowlist_and_run_id_create_only_no_cached_response(tmp_path):
    service, request, calls, _ = service_fixture(tmp_path); service.start()
    assert service.predict({**request, 'image_path': str(tmp_path/'outside.png')})['status'] == 'INVALID_REQUEST'
    assert service.predict({**request, 'run_id': '../escape'})['status'] == 'INVALID_REQUEST'
    assert service.predict({**request, 'run_id': 'one'})['status'] == 'COMPLETED_LIVE'
    assert service.predict({**request, 'run_id': 'one'})['status'] == 'CONFLICT'
    assert len(calls) == 1


def test_service_failure_invalidates_session_and_preserves_evidence(tmp_path):
    service, request, calls, _ = service_fixture(tmp_path, fail=True); service.start()
    response = service.predict({**request, 'run_id': 'failed'})
    assert response['status'] == 'BLOCKED_RESOURCE' and response['count'] is None
    assert (Path(response['evidence_dir'])/'FAILED.json').exists()
    assert service.predict(request)['status'] == 'NOT_READY' and len(calls) == 1


def test_soft_timeout_preserves_completed_artifact_as_invalid_not_prediction(tmp_path):
    tick = iter([0, 0, 100])
    service, request, _, _ = service_fixture(tmp_path, clock=lambda: next(tick), deadline=2)
    service.start(); response = service.predict({**request, 'run_id': 'slow'})
    assert response['status'] == 'TIMED_OUT' and response['count'] is None
    out = Path(response['evidence_dir'])
    assert (out/'prediction.json').exists() and (out/'FAILED.json').exists()
    assert service.state == 'FAILED'


def test_idle_release(tmp_path):
    clock = [0]
    service, _, _, _ = service_fixture(tmp_path, clock=lambda: clock[0]); service.start()
    clock[0] = 301
    assert service.expire_idle() and service.state == 'IDLE_RELEASED'


def test_service_lock_prevents_close_or_second_prediction_during_forward(tmp_path):
    service, request, _, _ = service_fixture(tmp_path); service.start()
    original = service._predictor; entered = threading.Event(); release = threading.Event(); rows = []
    def blocked(**kw):
        entered.set(); assert release.wait(3); return original(**kw)
    service._predictor = blocked
    worker = threading.Thread(target=lambda: rows.append(service.predict(request)))
    worker.start(); assert entered.wait(2)
    try:
        assert service.predict(request)['status'] == 'BUSY'
        assert service.close()['status'] == 'BUSY'
    finally:
        release.set(); worker.join(3)
    assert rows[0]['status'] == 'COMPLETED_LIVE'
    service.close()


def test_unknown_gpu_sharing_prevents_speedup_claim():
    def arm():
        return {'warm': {'median_seconds': 10}, 'runs': [{'scientific_sha256': 'same',
            'timings': {'stages': {}, 'metadata': {'gpu_preflight': {'sharing': 'SHARED'},
                                                 'gpu_final': {'sharing': 'SHARED'}}}}]*4}
    report = benchmark.comparison(arm(), arm())
    assert report['status'] == 'PASS_SAME_SCIENTIFIC_OUTPUTS'
    assert report['warm_speedup'] is None and report['resource_comparability'].startswith('NOT_COMPARABLE')


def test_optional_fastapi_missing_reports_blocker(monkeypatch):
    monkeypatch.setitem(sys.modules, 'fastapi', None)
    with pytest.raises(RuntimeError, match='Optional FastAPI dependency unavailable'): create_app(None)


def test_service_never_appends_to_foreign_output_on_create_race(tmp_path):
    service, request, _, _ = service_fixture(tmp_path); service.start()
    def foreign(**kw):
        kw['out_dir'].mkdir(parents=True)
        (kw['out_dir']/'foreign').write_text('untouched')
        raise FileExistsError('Another process owns this directory')
    service._predictor = foreign
    response = service.predict({**request, 'run_id': 'race'})
    assert response['count'] is None
    assert sorted(f.name for f in (tmp_path/'runs/race').iterdir()) == ['foreign']


def test_http_lifecycle_and_contract_errors(tmp_path):
    pytest.importorskip('fastapi'); pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    service, request, calls, starts = service_fixture(tmp_path)
    with TestClient(create_app(service)) as client:
        assert client.get('/status').json()['status'] == 'CLOSED'
        assert client.post('/predict', json=request).status_code == 409
        assert client.post('/start').status_code == 200
        assert client.post('/start').json()['status'] == 'READY'
        for i in range(3):
            result = client.post('/predict', json={**request, 'run_id': f'http_{i}'})
            assert result.status_code == 200 and result.json()['status'] == 'COMPLETED_LIVE'
        assert client.post('/predict', json={**request, 'run_id': 'http_0'}).status_code == 409
        assert client.post('/predict', json={**request, 'gt': 42}).status_code == 422
        assert client.post('/release').json()['status'] == 'CLOSED'
        assert client.post('/close').json()['status'] == 'CLOSED'
    assert starts == [1] and len(calls) == 3


def test_http_resource_block_and_failure_status(tmp_path):
    pytest.importorskip('fastapi'); pytest.importorskip('httpx')
    from fastapi.testclient import TestClient
    service, request, _, _ = service_fixture(tmp_path, fail=True)
    with TestClient(create_app(service)) as client:
        client.post('/start')
        result = client.post('/predict', json=request)
        assert result.status_code == 503 and result.json()['status'] == 'BLOCKED_RESOURCE'
        assert result.json()['count'] is None
    assert service.state == 'CLOSED'
