"""Persistent model objects only. Predictions are never memoized.

Sequential preserves the original load/unload order. Resident policies require
explicit device verification; auto uses conservative VRAM admission heuristics.
Those heuristics are NOT proof of capacity or numerical parity.
"""
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
from pathlib import Path
import re
import sys
import threading

from .timing import cuda_peaks
from .gpu_audit import (ResourceBlocked, memory_snapshot, placement_audit,
                        install_io_audit, timestamp)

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
    devices = {str(p.device) for p in model.parameters()} | {str(p.device) for p in model.buffers()}
    audit = placement_audit(model, {d for d in devices if d.startswith('cuda:')})
    audit['effective_attention_implementation'] = str(
        getattr(getattr(model, 'config', None), '_attn_implementation', 'UNKNOWN'))
    return audit


def release_resource(resource, kind):
    if resource is None:
        return
    close = getattr(resource, '_c2_close_io_audit', None)
    if close is not None:
        close()
        del resource._c2_close_io_audit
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
                 strict_gpu_only=False, profiling_mode='full',
                 resource_probe=memory_snapshot,
                 inventory=gpu_inventory, placement=model_placement,
                 dispose=release_resource, cleanup=empty_cache, transients=release_transients):
        if policy not in POLICIES:
            raise ValueError('Unknown C2 model policy')
        if type(strict_gpu_only) is not bool or profiling_mode not in ('full', 'low-overhead'):
            raise ValueError('Explicit boolean GPU-only switch and valid profiling mode required')
        self.policy = policy
        self.cache_dir = str(Path(cache_dir).expanduser().resolve()) if cache_dir else None
        self.offline = offline
        self.strict_gpu_only, self.profiling_mode = strict_gpu_only, profiling_mode
        self.resource_probe = resource_probe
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
        self.io_verified = set()
        self.io_events = {}
        self.io_failed = False
        self.leased_resources = {}
        self.last_release = None

    @property
    def participating_devices(self):
        devices = {'cuda:0', 'cuda:1'} if self.active_policy == 'split-resident' else {'cuda:0'}
        if not self.strict_gpu_only:
            for audit in self.observed_placement.values():
                devices.update(d for d in audit.get('parameter_devices', []) + audit.get('buffer_devices', [])
                               if d.startswith('cuda:'))
        return sorted(devices)

    @property
    def qwen_device(self):
        return 'cuda:1' if self.active_policy == 'split-resident' else (
            'cuda:0' if self.active_policy == 'resident' or self.strict_gpu_only else None)

    def _clear(self):
        errors = []
        for kind in tuple(self.resources):
            resource = self.resources.pop(kind)
            try: self.dispose(resource, kind)
            except Exception as error: errors.append(f'{kind}: {type(error).__name__}')
            finally: del resource
        try: self.cleanup()
        except Exception as error: errors.append(f'CUDA cleanup: {type(error).__name__}')
        if errors: raise RuntimeError('Model cleanup incomplete: '+', '.join(errors))

    def close(self):
        with GPU_LOCK:
            before = self.resource_probe(self.participating_devices)
            try: self._clear()
            finally:
                self.key = None
                self.observed_placement = {}
                self.last_release = {'before': before, 'after': self.resource_probe(self.participating_devices)}

    def _select_policy(self):
        try:
            devices = self.inventory()
        except (RuntimeError, OSError) as error:
            if self.strict_gpu_only: raise ResourceBlocked('CUDA resource probe failed') from error
            devices = []
            self.profile.metadata.setdefault('warnings', []).append('GPU resource inventory unavailable')
        self.profile.metadata['gpu_inventory_at_admission'] = devices
        if self.strict_gpu_only and (not devices or any(
                not isinstance(d.get('free_bytes'), int) or d['free_bytes'] <= 0 for d in devices)):
            raise ResourceBlocked('CUDA availability/free VRAM cannot be verified')
        if self.policy == 'sequential':
            self.active_policy = 'sequential'
            return
        split_ok = (len(devices) >= 2 and devices[0]['free_bytes'] >= 4 * GIB
                    and devices[1]['free_bytes'] >= 12 * GIB)
        resident_ok = bool(devices and devices[0]['free_bytes'] >= 20 * GIB)
        if self.policy in ('auto', 'split-resident') and split_ok:
            self.active_policy = 'split-resident'
        elif self.policy in ('auto', 'resident') and resident_ok:
            self.active_policy = 'resident'
        else:
            if self.strict_gpu_only:
                raise ResourceBlocked('Strict resident admission failed; no policy downgrade', {'devices': devices})
            self.active_policy = 'sequential'
            self.fallback_reason = 'VRAM/device admission failed; original sequential load/unload'

    @contextmanager
    def request(self, config, revision, profile):
        key = hashlib.sha256(json.dumps([config, revision, self.policy, self.cache_dir, self.offline,
            self.strict_gpu_only, self.profiling_mode],
            sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()
        with profile.stage('queue_wait'):
            GPU_LOCK.acquire()
        self.profile = profile
        profile.observer = self._stage_snapshot
        profile.metadata['strict_gpu_only'] = self.strict_gpu_only
        profile.metadata['placement_trace'] = []
        self.io_verified = set()
        self.io_events = {}
        self.io_failed = False
        try:
            if key != self.key:
                self._clear()
                self.key, self.requests = key, 0
                self.fallback_reason = None
                self.observed_placement = {}
                self._select_policy()
            profile.set_devices(self.participating_devices)
            profile.metadata['gpu_preflight'] = profile.sample_resource(
                lambda: self.resource_probe(self.participating_devices, include_processes=True))
            if self.strict_gpu_only and profile.metadata['gpu_preflight'].get('status') != 'OBSERVED':
                raise ResourceBlocked('Strict GPU resource snapshot unavailable', profile.metadata['gpu_preflight'])
            before_loads, before_hits = dict(self.load_counts), dict(self.hits)
            profile.metadata.update(cold_start=self.requests == 0, warm_request=self.requests > 0,
                                    request_index=self.requests, requested_policy=self.policy)
            self.requests += 1
            if profile.mode == 'full': cuda_peaks(reset=True, devices=profile.devices)
            yield self
        except BaseException as error:
            if isinstance(error, ResourceBlocked):
                profile.metadata['resource_block'] = {'reason': str(error), 'evidence': error.evidence}
            # Never retry model inference, alter precision, or replay a result on error.
            try: self._clear()
            finally: self.key = None
            if self.strict_gpu_only and (is_cuda_oom(error) or isinstance(error, PlacementUnavailable)):
                raise ResourceBlocked('CUDA OOM in strict GPU-only execution; no retry or downgrade') from error
            raise
        finally:
            if 'before_loads' in locals():
                profile.metadata.update(
                    effective_policy=self.active_policy, fallback_reason=self.fallback_reason,
                    model_placement=copy.deepcopy(self.observed_placement),
                    model_loads={k: self.load_counts[k] - before_loads[k] for k in self.load_counts},
                    model_cache_hits={k: self.hits[k] - before_hits[k] for k in self.hits},
                    prediction_cache=False)
            model_verified = bool(self.observed_placement) and all(
                p.get('gpu_only_verified', False) for p in self.observed_placement.values())
            profile.metadata['model_gpu_only_verified'] = model_verified
            expected_io = profile.metadata.get('expected_io_models')
            profile.metadata['gpu_only_verified'] = (model_verified and expected_io is not None
                and not self.io_failed and all(self.io_complete(k) for k in expected_io))
            profile.metadata['gpu_only_verification_scope'] = ('MODEL_AND_REQUIRED_INPUT_OUTPUT'
                if expected_io is not None else 'NO_INFERENCE_MODEL_PLACEMENT_ONLY')
            profile.metadata['io_models_observed'] = sorted(self.io_verified)
            profile.metadata['io_verification'] = {kind: self.io_complete(kind) for kind in self.io_events}
            # Capture under the GPU lock; another request can reset CUDA peaks.
            try:
                profile.capture_peaks()
                profile.metadata['gpu_final'] = profile.sample_resource(
                    lambda: self.resource_probe(self.participating_devices, include_processes=True))
            finally:
                profile.observer = None
                self.profile = None
                GPU_LOCK.release()

    def _emit_io(self, row):
        if self.profile is not None:
            self.profile.metadata['placement_trace'].append(row)
            if row.get('gpu_only_verified') is False: self.io_failed = True
            if row.get('gpu_only_verified'):
                self.io_verified.add(row.get('model'))
                self.io_events.setdefault(row['model'], set()).add(row['event'])

    def io_complete(self, kind):
        expected = ({'generation_inputs', 'generation_outputs'} if kind == 'qwen'
                    else {'forward_inputs', 'forward_outputs'})
        return self.io_events.get(kind, set()) >= expected

    def verify_io(self, expected_models):
        if self.strict_gpu_only:
            missing = [kind for kind in expected_models if not self.io_complete(kind)]
            if missing: raise ResourceBlocked('Missing verified actual GPU input/output evidence', {'models': missing})
            if any(not p.get('gpu_only_verified', False) for p in self.observed_placement.values()):
                raise ResourceBlocked('Model placement changed during strict execution')

    def _stage_snapshot(self, stage, event):
        for kind, resource in {**self.resources, **self.leased_resources}.items():
            self.observed_placement[kind] = self.placement(resource, kind)
        self.profile.metadata['placement_trace'].append({'timestamp': timestamp(),
            'event': event, 'stage': stage, 'memory': self.resource_probe(self.participating_devices),
            'model_placement': copy.deepcopy(self.observed_placement)})

    def _load(self, kind, factory):
        with self.profile.stage(kind + '_load', gpu=True):
            resource = factory()
            self.load_counts[kind] += 1
            try:
                self._verify_placement(resource, kind)
                try:
                    resource._c2_close_io_audit = install_io_audit(resource, kind,
                        allowed_devices=({'cuda:0'} if kind == 'countgd' else {self.qwen_device})
                            if self.strict_gpu_only else set(self.participating_devices),
                        strict=self.strict_gpu_only,
                        emit=self._emit_io)
                except AttributeError:
                    if self.strict_gpu_only: raise ResourceBlocked('Cannot instrument actual model inputs/outputs')
            except BaseException:
                self.dispose(resource, kind)
                raise
        return resource

    def _verify_placement(self, resource, kind):
        placement = self.placement(resource, kind)
        self.observed_placement[kind] = placement
        self.profile.set_devices(self.participating_devices)
        if self.strict_gpu_only and not placement.get('gpu_only_verified', False):
            raise ResourceBlocked(f'{kind}: CPU/disk/meta or unknown placement', placement)
        if not placement.get('gpu_only_verified', False):
            self.profile.metadata.setdefault('warnings', []).append(
                f'{kind}: GPU-only placement NOT VERIFIED; sequential may use CPU/disk offload')
        wanted = 'cuda:0' if kind == 'countgd' else self.qwen_device
        if self.strict_gpu_only and any(d != wanted for d in placement.get('buffer_devices', [])):
            raise ResourceBlocked(f'{kind}: buffer on wrong GPU device', placement)
        if wanted is not None and placement['parameter_devices'] != [wanted]:
            if self.strict_gpu_only:
                raise ResourceBlocked(f'{kind}: expected {wanted}, wrong parameter placement', placement)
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
            if self.strict_gpu_only:
                if isinstance(error, PlacementUnavailable) or is_cuda_oom(error):
                    raise ResourceBlocked('Strict preload failed; no sequential downgrade') from error
                raise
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
        self.leased_resources[kind] = resource
        try:
            yield resource
        finally:
            self.leased_resources.pop(kind, None)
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
