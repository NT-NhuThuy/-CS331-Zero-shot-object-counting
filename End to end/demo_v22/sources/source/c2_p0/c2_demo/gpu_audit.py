"""Observational GPU evidence. Never move tensors or change model execution."""
from collections import Counter
from datetime import datetime, timezone
import json
import os
import re
import subprocess
import sys


class ResourceBlocked(RuntimeError):
    status = 'BLOCKED_RESOURCE'

    def __init__(self, reason, evidence=None):
        super().__init__(reason)
        self.evidence = evidence or {}


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def normalize_device(value):
    value = str(value)
    return 'cuda:' + value if value.isdigit() else value


def competing_processes():
    """Only GPU UUID/PID/memory, never process command lines or environment."""
    try:
        result = subprocess.run(['nvidia-smi',
            '--query-compute-apps=gpu_uuid,pid,used_gpu_memory', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2, check=True)
        rows = []
        for line in result.stdout.splitlines():
            if not line.strip(): continue
            uuid, pid, memory = [s.strip() for s in line.split(',')]
            rows.append({'gpu_uuid': uuid, 'pid': int(pid),
                         'used_mib': int(memory) if memory.isdigit() else None,
                         'this_process': int(pid) == os.getpid()})
        drivers = {}
        try:
            info = subprocess.run(['nvidia-smi', '--query-gpu=uuid,driver_version',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=2, check=True)
            drivers = dict(tuple(s.strip() for s in line.split(','))
                           for line in info.stdout.splitlines() if line.strip())
        except (OSError, ValueError, subprocess.SubprocessError): pass
        return {'status': 'OBSERVED', 'processes': rows, 'driver_versions_by_uuid': drivers}
    except (OSError, ValueError, subprocess.SubprocessError):
        return {'status': 'UNAVAILABLE', 'processes': []}


def memory_snapshot(devices=None, *, include_processes=False, torch_module=None):
    """No eager torch import; preflight(import_runtime=True) opts into probing."""
    torch = torch_module or sys.modules.get('torch')
    result = {'schema': 'C2_GPU_RESOURCE_V1', 'timestamp': timestamp(),
              'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),
              'status': 'NOT_MEASURED', 'devices': [], 'exclusive_access': 'NOT_PROVEN'}
    if torch is None or not getattr(torch, 'cuda', None): return result
    result['runtime'] = {'torch': str(getattr(torch, '__version__', 'UNKNOWN')),
                         'cuda': getattr(getattr(torch, 'version', None), 'cuda', None)}
    try:
        if not torch.cuda.is_available():
            result['status'] = 'BLOCKED_RESOURCE'; return result
        indices = range(torch.cuda.device_count()) if devices is None else sorted(
            {int(normalize_device(d).split(':')[1]) for d in devices})
        for i in indices:
            free, total = torch.cuda.mem_get_info(i)
            props = torch.cuda.get_device_properties(i)
            result['devices'].append({'device': f'cuda:{i}', 'name': props.name,
                'uuid': str(getattr(props, 'uuid', 'UNKNOWN')), 'total_bytes': total,
                'free_bytes': free, 'used_bytes': total-free,
                'torch_allocated_bytes': torch.cuda.memory_allocated(i),
                'torch_reserved_bytes': torch.cuda.memory_reserved(i)})
        result['status'] = 'OBSERVED' if result['devices'] else 'BLOCKED_RESOURCE'
    except (RuntimeError, ValueError, IndexError, AttributeError) as error:
        result.update(status='BLOCKED_RESOURCE', error_type=type(error).__name__)
    if include_processes:
        processes = competing_processes()
        result['compute_process_inventory'] = processes
        known_uuids = {r['uuid'] for r in result['devices']} - {'UNKNOWN'}
        relevant = [p for p in processes['processes'] if p['gpu_uuid'] in known_uuids]
        if processes['status'] != 'OBSERVED' or not known_uuids:
            result['sharing'] = 'UNKNOWN'
        else:
            result['sharing'] = ('SHARED' if any(not p['this_process'] for p in relevant)
                                 else 'NO_COMPETING_COMPUTE_PROCESS_OBSERVED')
    return result


def preflight(devices=None, *, import_runtime=False):
    torch = None
    if import_runtime:
        try:
            import torch
        except ImportError:
            return {'schema': 'C2_GPU_RESOURCE_V1', 'timestamp': timestamp(),
                    'status': 'BLOCKED_RESOURCE', 'reason': 'PyTorch unavailable', 'devices': []}
    return memory_snapshot(devices, include_processes=True, torch_module=torch)


def tensor_records(value, prefix='input'):
    records = []
    def walk(item, name):
        if all(hasattr(item, a) for a in ('device', 'dtype', 'shape', 'numel')):
            records.append({'name': name, 'device': str(item.device),
                            'dtype': str(item.dtype), 'shape': list(item.shape),
                            'elements': int(item.numel())})
        elif isinstance(item, dict):
            for key, child in item.items(): walk(child, f'{name}.{key}')
        elif isinstance(item, (tuple, list)):
            for i, child in enumerate(item): walk(child, f'{name}.{i}')
        elif hasattr(item, 'tensors'):  # CountGD NestedTensor, no arbitrary vars()
            walk(item.tensors, name+'.tensors')
            if getattr(item, 'mask', None) is not None: walk(item.mask, name+'.mask')
    walk(value, prefix)
    return records


def placement_audit(model, allowed_devices):
    allowed = set(allowed_devices)
    params = [r for name, p in model.named_parameters() for r in tensor_records(p, name)]
    buffers = [r for name, p in model.named_buffers() for r in tensor_records(p, name)]
    mapping = {str(k): normalize_device(v) for k, v in getattr(model, 'hf_device_map', {}).items()}
    modules = Counter(); layers = []; hooks = []
    def hook_offloads(hook, seen=None):
        if hook is None: return False
        seen = set() if seen is None else seen
        if id(hook) in seen: return False
        seen.add(id(hook))
        device = getattr(hook, 'execution_device', None)
        return (bool(getattr(hook, 'offload', False))
                or (device is not None and normalize_device(device) not in allowed)
                or any(hook_offloads(child, seen) for child in getattr(hook, 'hooks', ())))
    for name, module in model.named_modules():
        direct = list(module.parameters(recurse=False)) + list(module.buffers(recurse=False))
        ds = {str(t.device) for t in direct}
        state = ('no_tensors' if not ds else 'gpu' if ds <= allowed else
                 'cpu' if ds == {'cpu'} else 'disk' if ds == {'meta'} else 'mixed')
        modules[state] += 1
        hook = getattr(module, '_hf_hook', None)
        if hook_offloads(hook): hooks.append(name)
        if re.search(r'(^|\.)layers\.\d+$', name):
            ds = {str(p.device) for p in module.parameters()} | {str(p.device) for p in module.buffers()}
            layers.append({'name': name, 'state': 'gpu' if ds and ds <= allowed else
                           'cpu' if ds == {'cpu'} else 'disk' if 'meta' in ds else 'mixed',
                           'devices': sorted(ds)})
    all_tensors = params + buffers
    bad = [r for r in all_tensors if r['device'] not in allowed]
    bad_map = {k: v for k, v in mapping.items() if v not in allowed}
    verified = bool(all_tensors) and not (bad or bad_map or hooks)
    return {'schema': 'C2_MODEL_PLACEMENT_V1',
        'parameter_devices': sorted({p['device'] for p in params}),
        'buffer_devices': sorted({p['device'] for p in buffers}), 'hf_device_map': mapping,
        'parameters': params, 'buffers': buffers, 'module_counts': dict(modules),
        'language_layers': layers, 'language_layer_counts': dict(Counter(r['state'] for r in layers)),
        'offload_hooks': hooks, 'offload_detected': bool(bad or bad_map or hooks),
        'cpu_offload_detected': any(r['device'] == 'cpu' for r in bad) or 'cpu' in bad_map.values(),
        'gpu_only_verified': verified, 'allowed_devices': sorted(allowed)}


def install_io_audit(resource, kind, *, allowed_devices, strict, emit):
    """Reversible observational wrappers; original inputs/outputs are untouched."""
    model = resource.engine.backend.model if kind == 'countgd' else resource.model
    closers = []
    def inspect_io(value, event, required=True):
        rows = tensor_records(value, event)
        ok = bool(rows) and all(r['device'] in allowed_devices for r in rows)
        record = {'event': event, 'model': kind, 'timestamp': timestamp(),
                  'tensors': rows, 'gpu_only_verified': ok}
        emit(record)
        if strict and (not ok) and (required or rows):
            raise ResourceBlocked(f'{kind} {event}: missing/wrong CUDA input/output device', record)
    if kind == 'qwen':
        original = model.generate
        def generate(*args, **kwargs):
            inspect_io({'args': args, 'kwargs': kwargs}, 'generation_inputs')
            embedding = model.get_input_embeddings()
            proof = placement_audit(embedding, allowed_devices)
            emit({'event': 'embedding_placement', 'model': kind, 'timestamp': timestamp(), 'placement': proof})
            if strict and not proof['gpu_only_verified']:
                raise ResourceBlocked('Qwen input embedding is not fully GPU resident', proof)
            output = original(*args, **kwargs)
            inspect_io(output, 'generation_outputs')
            return output
        model.generate = generate
        closers.append(lambda: setattr(model, 'generate', original))
    else:
        def before(module, args, kwargs): inspect_io({'args': args, 'kwargs': kwargs}, 'forward_inputs')
        def after(module, args, output): inspect_io(output, 'forward_outputs')
        closers.extend([model.register_forward_pre_hook(before, with_kwargs=True).remove,
                        model.register_forward_hook(after).remove])
    def close():
        for action in reversed(closers): action()
    return close
