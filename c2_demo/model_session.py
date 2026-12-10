"""Persistent model objects only. Predictions are never memoized.

Sequential preserves the original load/unload order. Resident policies require
explicit device verification; auto uses conservative VRAM admission heuristics.
Those heuristics are NOT proof of capacity or numerical parity.
"""
from contextlib import contextmanager
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import threading

from .timing import cuda_peaks

GPU_LOCK = threading.RLock()
QWEN_ID = 'Qwen/Qwen3-VL-4B-Instruct'
GIB = 1024 ** 3
POLICIES = ('auto', 'sequential', 'resident', 'split-resident')


class PlacementUnavailable(RuntimeError):
    pass


def gpu_inventory():
    try:
        import torch
    except ImportError:
        return []
    if not torch.cuda.is_available():
        return []
    result = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        result.append({'device': f'cuda:{i}', 'name': torch.cuda.get_device_name(i),
                       'free_bytes': free, 'total_bytes': total})
    return result


def model_placement(resource, kind):
    model = resource.engine.backend.model if kind == 'countgd' else resource.model
    devices = sorted({str(p.device) for p in model.parameters()})
    return {'parameter_devices': devices,
            'hf_device_map': {str(k): str(v) for k, v in getattr(model, 'hf_device_map', {}).items()}}


def release_resource(resource, kind):
    if resource is None:
        return
    if kind == 'qwen':
        resource.generator = None  # remove bound-method cycles before empty_cache
        for name in ('model', 'processor'):
            if hasattr(resource, name):
                delattr(resource, name)
    else:
        # Release model even if an exception traceback retains the provider.
        if hasattr(resource.engine.backend, 'model'):
            del resource.engine.backend.model


def release_transients(resource):
    resource.runs.clear()
    for name in ('output', 'tensor', 'nested', 'caption'):
        if hasattr(resource.engine, name):
            delattr(resource.engine, name)


def empty_cache():
    gc.collect()
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        torch.cuda.empty_cache()


def is_cuda_oom(error):
    torch = sys.modules.get('torch')
    cls = getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None)
    return cls is not None and isinstance(error, cls)


class ModelSession:
    def __init__(self, policy='auto', *, cache_dir=None, offline=False,
                 inventory=gpu_inventory, placement=model_placement,
                 dispose=release_resource, cleanup=empty_cache, transients=release_transients):
        if policy not in POLICIES:
            raise ValueError('Unknown C2 model policy')
        self.policy = policy
        self.cache_dir = str(Path(cache_dir).expanduser().resolve()) if cache_dir else None
        self.offline = offline
        self.inventory, self.placement = inventory, placement
        self.dispose, self.cleanup, self.transients = dispose, cleanup, transients
        self.resources = {}
        self.key = None
        self.requests = 0
        self.active_policy = 'sequential'
        self.fallback_reason = None
        self.observed_placement = {}
        self.load_counts = {'countgd': 0, 'qwen': 0}
        self.hits = {'countgd': 0, 'qwen': 0}
        self.profile = None

    @property
    def qwen_device(self):
        return 'cuda:1' if self.active_policy == 'split-resident' else (
            'cuda:0' if self.active_policy == 'resident' else None)

    def _clear(self):
        for kind in tuple(self.resources):
            resource = self.resources.pop(kind)
            self.dispose(resource, kind)
            del resource
        self.cleanup()

    def close(self):
        with GPU_LOCK:
            self._clear()
            self.key = None

    def _select_policy(self):
        if self.policy == 'sequential':
            self.active_policy = 'sequential'
            return
        devices = self.inventory()
        self.profile.metadata['gpu_inventory_at_admission'] = devices
        split_ok = (len(devices) >= 2 and devices[0]['free_bytes'] >= 4 * GIB
                    and devices[1]['free_bytes'] >= 12 * GIB)
        resident_ok = bool(devices and devices[0]['free_bytes'] >= 20 * GIB)
        if self.policy in ('auto', 'split-resident') and split_ok:
            self.active_policy = 'split-resident'
        elif self.policy in ('auto', 'resident') and resident_ok:
            self.active_policy = 'resident'
        else:
            self.active_policy = 'sequential'
            self.fallback_reason = 'VRAM/device admission failed; original sequential load/unload'

    @contextmanager
    def request(self, config, revision, profile):
        key = hashlib.sha256(json.dumps([config, revision, self.policy, self.cache_dir, self.offline],
            sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        with profile.stage('queue_wait'):
            GPU_LOCK.acquire()
        self.profile = profile
        try:
            if key != self.key:
                self._clear()
                self.key, self.requests = key, 0
                self.fallback_reason = None
                self.observed_placement = {}
                self._select_policy()
            before_loads, before_hits = dict(self.load_counts), dict(self.hits)
            profile.metadata.update(cold_start=self.requests == 0, warm_request=self.requests > 0,
                                    request_index=self.requests, requested_policy=self.policy)
            self.requests += 1
            cuda_peaks(reset=True)
            yield self
        except BaseException:
            # Never retry model inference, alter precision, or replay a result on error.
            self._clear()
            self.key = None
            raise
        finally:
            if 'before_loads' in locals():
                profile.metadata.update(
                    effective_policy=self.active_policy, fallback_reason=self.fallback_reason,
                    model_placement=self.observed_placement,
                    model_loads={k: self.load_counts[k] - before_loads[k] for k in self.load_counts},
                    model_cache_hits={k: self.hits[k] - before_hits[k] for k in self.hits},
                    prediction_cache=False)
            # Capture under the GPU lock; another request can reset CUDA peaks.
            profile.capture_peaks()
            self.profile = None
            GPU_LOCK.release()

    def _load(self, kind, factory):
        with self.profile.stage(kind + '_load', gpu=True):
            resource = factory()
        self.load_counts[kind] += 1
        try:
            self._verify_placement(resource, kind)
        except BaseException:
            self.dispose(resource, kind)
            raise
        return resource

    def _verify_placement(self, resource, kind):
        placement = self.placement(resource, kind)
        self.observed_placement[kind] = placement
        wanted = 'cuda:0' if kind == 'countgd' else self.qwen_device
        if wanted is not None and placement['parameter_devices'] != [wanted]:
            raise PlacementUnavailable(f'{kind}: expected {wanted}, observed {placement}')

    def prepare_resident(self, countgd_factory, qwen_factory):
        if self.active_policy == 'sequential':
            return
        try:
            for kind, factory in [('countgd', countgd_factory), ('qwen', qwen_factory)]:
                if kind not in self.resources:
                    self.resources[kind] = self._load(kind, factory)
                else:
                    self._verify_placement(self.resources[kind], kind)
            free = self.inventory()
            indices = (0, 1) if self.active_policy == 'split-resident' else (0,)
            if any(free[i]['free_bytes'] < 2 * GIB for i in indices):
                raise PlacementUnavailable('Less than 2 GiB free headroom after loading')
        except Exception as error:
            if not isinstance(error, PlacementUnavailable) and not is_cuda_oom(error):
                raise
            reason = f'{type(error).__name__}: {error}; fallback BEFORE any inference'
            error.__traceback__ = None
            self._clear()
            self.active_policy = 'sequential'
            self.fallback_reason = reason

    @contextmanager
    def use(self, kind, factory):
        resident = self.active_policy != 'sequential'
        if resident and kind in self.resources:
            self.hits[kind] += 1
            resource = self.resources[kind]
            self._verify_placement(resource, kind)
        else:
            resource = self._load(kind, factory)
            if resident:
                self.resources[kind] = resource
        if kind == 'countgd':
            self.transients(resource)
        try:
            yield resource
        finally:
            if kind == 'countgd':
                self.transients(resource)
            if not resident:
                with self.profile.stage('resource_release', gpu=True):
                    self.dispose(resource, kind)
                    del resource
                    self.cleanup()


def load_qwen(revision, *, device=None, cache_dir=None, offline=False, profile=None):
    """Same shared Qwen generator/FP16 loader settings; explicit placement only.

    Resolve immutable HF snapshot once per model load, trying disk first. No
    force_download, moving revision, quantization or custom attention setting.
    """
    if not re.fullmatch(r'[0-9a-fA-F]{40}', revision or ''):
        raise ValueError('Qwen revision must be a full immutable 40-hex commit')
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from countlab.integrations.qwen_unary import QwenRegionUnary
    from .timing import stage
    with stage(profile, 'hf_download_or_cache_lookup'):
        try:
            snapshot = snapshot_download(QWEN_ID, revision=revision, cache_dir=cache_dir,
                                         local_files_only=True)
            cache_hit = True
        except LocalEntryNotFoundError as error:
            if offline:
                raise RuntimeError('Pinned Qwen snapshot unavailable offline; no revision substitution') from error
            snapshot = snapshot_download(QWEN_ID, revision=revision, cache_dir=cache_dir)
            cache_hit = False
        if Path(snapshot).name.lower() != revision.lower():
            raise ValueError('HF snapshot commit does not match pinned revision')
        if profile is not None:
            profile.metadata['huggingface'] = {'revision': revision, 'snapshot': str(snapshot),
                'disk_cache_hit': cache_hit, 'offline': offline, 'force_download': False}

    class PinnedQwen(QwenRegionUnary):
        def _load_gpu_model(self):
            import torch
            from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
            from qwen_vl_utils import process_vision_info
            self._torch, self._process_vision_info = torch, process_vision_info
            self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                snapshot, dtype=torch.float16, device_map={'': device} if device else 'auto',
                low_cpu_mem_usage=True, local_files_only=True).eval()
            self.generator = self._generate

    return PinnedQwen(model_id=QWEN_ID, revision=revision)
