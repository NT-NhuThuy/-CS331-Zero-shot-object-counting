"""One persistent live inference owner. Optional HTTP adapter is imported lazily."""
from dataclasses import dataclass
import json
from pathlib import Path
import re
import threading
import time
import uuid

from .contracts import atomic_json, no_gt
from .gpu_audit import ResourceBlocked
from .model_session import ModelSession
from .timing import RequestTimings


@dataclass(frozen=True)
class ServiceConfig:
    source_repo: Path
    official_config: Path
    qwen_revision: str
    runs_root: Path
    input_root: Path  # team-reviewed GT-free image directory
    policy: str = 'sequential'
    strict_gpu_only: bool = False
    profiling_mode: str = 'full'
    cache_dir: Path | None = None
    offline: bool = True
    b0_directory: Path | None = None
    idle_timeout: float = 300
    request_timeout: float = 3600
    queue_timeout: float = 0

    def __post_init__(self):
        if self.idle_timeout <= 0 or self.request_timeout <= 0 or self.queue_timeout < 0:
            raise ValueError('Positive idle/request timeout and nonnegative queue timeout required')
        if type(self.strict_gpu_only) is not bool or type(self.offline) is not bool:
            raise ValueError('GPU-only/offline switches must be booleans')


class C2InferenceService:
    """Synchronous single-owner service; a deadline cannot interrupt CUDA kernels.

    A soft timeout invalidates the result after execution returns. Hard deadlines
    require a supervised process. GPU_LOCK and this lock do not coordinate C3 in
    another OS process; reserve a team-approved GPU slot externally.
    """
    def __init__(self, config, *, session=None, startup=None, predictor=None,
                 clock=time.monotonic, watchdog=True):
        self.config = config
        self.session = session or ModelSession(config.policy, cache_dir=config.cache_dir,
            offline=config.offline, strict_gpu_only=config.strict_gpu_only,
            profiling_mode=config.profiling_mode)
        self._startup = startup or self._preload
        if predictor is None:
            from .live import run_live
            predictor = run_live
        self._predictor, self.clock = predictor, clock
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._watchdog_enabled, self._thread = watchdog, None
        self.state, self.last_used, self.active_run = 'CLOSED', None, None
        self.startup_evidence, self.last_evidence = {}, None
        self.last_gpu_verified = False

    def _preload(self, directory):
        # Same official loader/bridge as run_live. No patched research source.
        from .live import _official, _qwen, _verify_runtime_flags
        from .source_loader import original_namespace
        from countlab.integrations.countgd_official import inspect_assets, validate_protocol
        cfg = json.loads(Path(self.config.official_config).read_text(encoding='utf-8'))
        cfg = cfg.get('official_countgd', cfg)
        no_gt(cfg); validate_protocol(cfg)
        if not re.fullmatch('[0-9a-fA-F]{40}', self.config.qwen_revision):
            raise ValueError('Immutable Qwen 40-hex revision required')
        assets = inspect_assets(cfg)
        atomic_json(directory/'model_asset_gate.json', assets)
        if assets['blockers']: raise RuntimeError('; '.join(assets['blockers']))
        original_namespace(Path(self.config.source_repo), 'v7')
        original_namespace(Path(self.config.source_repo), 'v75')
        profile = RequestTimings(mode=self.config.profiling_mode)
        def detector(): return _official(cfg)
        def qwen(): return _qwen({}, self.config.qwen_revision, device=self.session.qwen_device,
            cache_dir=self.session.cache_dir, offline=self.session.offline, profile=profile)
        try:
            with self.session.request(cfg, self.config.qwen_revision, profile):
                self.session.prepare_resident(detector, qwen)
                if self.session.active_policy == 'sequential':
                    # Compatibility probe: validate each model, release each phase.
                    # Sequential cannot retain both and does not promise warm hits.
                    with self.session.use('countgd', detector): _verify_runtime_flags(cfg)
                    with self.session.use('qwen', qwen): pass
            self.session.requests = 0  # first prediction is the cold request
            return profile.report('PRELOADED_NO_PREDICTION')
        finally:
            atomic_json(directory/'timings.json', profile.report('STARTUP_AUDIT'))
            atomic_json(directory/'gpu_preflight.json', profile.metadata.get('gpu_preflight', {}))
            atomic_json(directory/'placement_trace.json', profile.metadata.get('placement_trace', []))

    def status(self):
        return {'schema': 'C2_UNICOUNT_V22_SERVICE_V1', 'status': self.state,
            'active_run_id': self.active_run, 'requested_policy': self.config.policy,
            'effective_policy': self.session.active_policy,
            'strict_gpu_only': self.config.strict_gpu_only,
            'model_loads': dict(self.session.load_counts), 'model_cache_hits': dict(self.session.hits),
            'gpu_only_verified': self.last_gpu_verified,
            'model_placement_gpu_only_verified': bool(self.session.observed_placement) and all(
                p.get('gpu_only_verified', False) for p in self.session.observed_placement.values()),
            'last_evidence_dir': self.last_evidence,
            'startup_evidence': self.startup_evidence,
            'last_release': self.session.last_release,
            'loaded_models': sorted(self.session.resources),
            'placement_proof_scope': 'MODEL_PLACEMENT_AND_LAST_COMPLETED_PREDICTION_SEPARATE',
            'idle_timeout_seconds': self.config.idle_timeout,
            'prediction_cache': False,
            'canonical_parity': 'NOT_CANONICAL_B0_PARITY_CERTIFIED',
            'cross_process_gpu_lease': 'EXTERNAL_TEAM_SLOT_REQUIRED'}

    def _failure(self, error, directory=None):
        cleanup_error = None
        try: self.session.close()
        except Exception as cleanup: cleanup_error = str(cleanup)
        self.state = 'FAILED'
        self.last_gpu_verified = False
        status = 'TIMED_OUT' if isinstance(error, TimeoutError) else getattr(error, 'status', 'FAILED_REAL_INFERENCE')
        result = {'status': status, 'count': None, 'error_type': type(error).__name__,
                  'error': str(error), 'gpu_only_verified': False,
                  'run_id': None, 'baseline_count': None, 'v7_count': None, 'v75_count': None,
                  'recovery_accepted': None, 'detector_forwards': None, 'qwen_calls': None,
                  'elapsed_seconds': None, 'effective_policy': self.session.active_policy,
                  'model_loads': None, 'model_cache_hits': None, 'evidence_dir': None,
                  'canonical_parity': 'NOT_CANONICAL_B0_PARITY_CERTIFIED',
                  'resource_evidence': getattr(error, 'evidence', None)}
        if cleanup_error: result['cleanup_error'] = cleanup_error
        if directory is not None:
            if not (directory/'FAILED.json').exists(): atomic_json(directory/'FAILED.json', result)
            self.last_evidence = str(directory)
            result['evidence_dir'] = str(directory)
        return result

    def start(self):
        if not self._lock.acquire(timeout=self.config.queue_timeout): return {'status': 'BUSY', 'count': None}
        try:
            if self.state == 'READY': return self.status()  # idempotent, no reload
            self.state = 'STARTING'
            directory = Path(self.config.runs_root)/('_startup_'+uuid.uuid4().hex)
            try:
                directory.mkdir(parents=True, exist_ok=False)
                report = self._startup(directory)
                metadata = report.get('metadata', {})
                self.startup_evidence = {'status': report.get('status'), 'evidence_dir': str(directory),
                    'model_gpu_only_verified': metadata.get('model_gpu_only_verified', False),
                    'gpu_inference_status': 'NOT_TESTED_BY_PRELOAD',
                    'model_loads': metadata.get('model_loads', {}),
                    'gpu_preflight': metadata.get('gpu_preflight', {'status': 'NOT_MEASURED'})}
            except Exception as error:
                return self._failure(error, directory if directory.is_dir() else None)
            self.state, self.last_used = 'READY', self.clock()
            if self._watchdog_enabled and (self._thread is None or not self._thread.is_alive() or self._stop.is_set()):
                self._stop = threading.Event()
                self._thread = threading.Thread(target=self._watch_idle, args=(self._stop,),
                                                daemon=True, name='c2-idle-release')
                self._thread.start()
            return self.status()
        finally:
            self._lock.release()

    def _request(self, request):
        no_gt(request)
        allowed = {'run_id', 'image_path', 'query', 'query_id', 'mode'}
        if set(request)-allowed: raise ValueError('Unknown request fields; P2 shared evidence is unsupported')
        if not all(isinstance(request.get(k), str) and request[k].strip()
                   for k in ('image_path', 'query', 'query_id')):
            raise ValueError('image_path, query and query_id strings required')
        run_id = request.get('run_id', uuid.uuid4().hex)
        if not isinstance(run_id, str) or not re.fullmatch('[A-Za-z0-9_-]{1,64}', run_id):
            raise ValueError('Invalid run_id')
        image = Path(request['image_path']).resolve()
        if not image.is_relative_to(Path(self.config.input_root).resolve()) or not image.is_file():
            raise ValueError('Image outside configured GT-free input root or missing')
        if image.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff'}:
            raise ValueError('Only configured image files accepted')
        mode = request.get('mode', 'full-live')
        if mode not in ('full-live', 'frozen-b0'): raise ValueError('Live modes only; replay is unsupported')
        directory = Path(self.config.runs_root)/run_id
        if directory.exists(): raise FileExistsError('run_id already exists; prediction is never replayed')
        return run_id, image, mode, directory

    def predict(self, request):
        if not self._lock.acquire(timeout=self.config.queue_timeout): return {'status': 'BUSY', 'count': None}
        directory = None
        try:
            if self.state != 'READY': return {'status': 'NOT_READY', 'count': None}
            try:
                run_id, image, mode, directory = self._request(request)
            except (ValueError, FileExistsError) as error:
                return {'status': 'CONFLICT' if isinstance(error, FileExistsError) else 'INVALID_REQUEST',
                        'count': None, 'error': str(error)}
            self.state, self.active_run = 'PREDICTING', run_id
            started = self.clock()
            owner = uuid.uuid4().hex
            try:
                result = self._predictor(image_path=image, query=request['query'], query_id=request['query_id'],
                    mode=mode, source_repo=Path(self.config.source_repo),
                    official_config=Path(self.config.official_config), qwen_revision=self.config.qwen_revision,
                    b0_directory=self.config.b0_directory, out_dir=directory, session=self.session,
                    evidence_owner=owner)
                elapsed = self.clock()-started
                if elapsed > self.config.request_timeout:
                    raise TimeoutError('Soft request deadline exceeded; CUDA execution has returned; result invalidated')
                timing = json.loads((directory/'timings.json').read_text(encoding='utf-8'))
                audit = json.loads((directory/'run_provenance.json').read_text(encoding='utf-8'))
                metadata = timing['metadata']
                countgd = sum(r['detector_calls'] for r in audit.get('baseline_detector_runs', []))
                response = {'run_id': run_id, 'status': 'COMPLETED_LIVE', 'count': result['count'],
                    'baseline_count': result['baseline_count'], 'v7_count': result['v7_count'],
                    'v75_count': result['v75_standalone_count'], 'recovery_accepted': result['recovery_accepted'],
                    'detector_forwards': countgd + result['feedback_detector_forwards'] + result['tile_detector_forwards'],
                    'qwen_calls': result['qwen_calls'], 'elapsed_seconds': elapsed,
                    'effective_policy': metadata['effective_policy'],
                    'gpu_only_verified': metadata.get('gpu_only_verified', False),
                    'io_models_observed': metadata.get('io_models_observed', []),
                    'io_verification': metadata.get('io_verification', {}),
                    'model_loads': metadata['model_loads'], 'model_cache_hits': metadata['model_cache_hits'],
                    'evidence_dir': str(directory), 'strict_gpu_only': self.config.strict_gpu_only,
                    'canonical_parity': 'NOT_CANONICAL_B0_PARITY_CERTIFIED',
                    'v75_execution_status': result['v75_execution_status']}
                if self.config.strict_gpu_only and not response['gpu_only_verified']:
                    raise ResourceBlocked('Strict request ended without GPU-only model placement proof')
                atomic_json(directory/'api_response.json', response)
                self.state, self.last_used, self.last_evidence = 'READY', self.clock(), str(directory)
                self.last_gpu_verified = response['gpu_only_verified']
                return response
            except Exception as error:
                # A concurrent process may have created this run directory. Only
                # append failure evidence if our predictor actually owns it.
                marker = directory/'output_owner.json'
                try:
                    owned = json.loads(marker.read_text(encoding='utf-8')).get('owner') == owner
                except (OSError, ValueError): owned = False
                response = self._failure(error, directory if owned else None)
                response.update(run_id=run_id, status='TIMED_OUT' if isinstance(error, TimeoutError)
                                else response['status'])
                return response
        finally:
            self.active_run = None
            self._lock.release()

    def close(self):
        if not self._lock.acquire(timeout=self.config.queue_timeout): return {'status': 'BUSY', 'count': None}
        try:
            try: self.session.close()
            except Exception as error: return self._failure(error)
            self.state = 'CLOSED'
            self.last_gpu_verified = False
            self._stop.set()
            return self.status()
        finally:
            self._lock.release()

    release = close

    def expire_idle(self):
        if not self._lock.acquire(blocking=False): return False
        try:
            if (self.state == 'READY' and self.last_used is not None
                    and self.clock()-self.last_used >= self.config.idle_timeout):
                try: self.session.close(); self.state = 'IDLE_RELEASED'; self.last_gpu_verified = False
                except Exception as error: self._failure(error)
                return True
            return False
        finally:
            self._lock.release()

    def _watch_idle(self, stop):
        while not stop.wait(min(1., self.config.idle_timeout)):
            self.expire_idle()


def create_app(service):
    """Optional FastAPI transport; no GPU startup during import/app creation."""
    try:
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
    except ImportError as error:
        raise RuntimeError('Optional FastAPI dependency unavailable; Python lifecycle API remains usable') from error
    from contextlib import asynccontextmanager
    @asynccontextmanager
    async def lifespan(app):
        try: yield
        finally:
            # Shutdown must wait for an active request; never release its model.
            with service._lock:
                service.session.close(); service._stop.set(); service.state = 'CLOSED'
                service.last_gpu_verified = False
    app = FastAPI(title='C2 UNICOUNT V2.2 live service', lifespan=lifespan)
    def response(body):
        status = body['status']
        code = {'BUSY': 409, 'CONFLICT': 409, 'INVALID_REQUEST': 422, 'NOT_READY': 409,
                'BLOCKED_RESOURCE': 503, 'TIMED_OUT': 504, 'FAILED_REAL_INFERENCE': 500}.get(status, 200)
        return JSONResponse(body, status_code=code)
    @app.post('/start')
    def start(): return response(service.start())
    @app.post('/predict')
    def predict(body: dict): return response(service.predict(body))
    @app.get('/status')
    def status(): return service.status()
    @app.post('/close')
    @app.post('/release')
    def close(): return response(service.close())
    return app


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description='C2 live lifecycle API; no inference until POST /start')
    parser.add_argument('--config', type=Path, required=True, help='Private local ServiceConfig JSON')
    parser.add_argument('--port', type=int, default=8072)
    args = parser.parse_args(argv)
    data = json.loads(args.config.read_text(encoding='utf-8')); no_gt(data)
    service = C2InferenceService(ServiceConfig(**data))
    app = create_app(service)
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError('Optional uvicorn unavailable; embed Python lifecycle API instead') from error
    uvicorn.run(app, host='127.0.0.1', port=args.port, workers=1)


if __name__ == '__main__': main()
