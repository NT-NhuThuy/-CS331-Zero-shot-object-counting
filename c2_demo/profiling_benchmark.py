"""Empty-stage overhead only; no detector/Qwen inference or scientific result."""
import argparse
import json
from pathlib import Path
import time

from .timing import RequestTimings


def measure(iterations=1000, *, cuda=False, devices=(0,)):
    if iterations < 10: raise ValueError('At least 10 iterations required')
    if cuda:
        from .gpu_audit import preflight, ResourceBlocked
        resources = preflight([f'cuda:{i}' for i in devices], import_runtime=True)
        if resources['status'] != 'OBSERVED': raise ResourceBlocked('CUDA probe unavailable', resources)
    else:
        resources = {'status': 'GPU_NOT_TESTED'}
    started = time.perf_counter()
    for _ in range(iterations): pass
    empty = time.perf_counter()-started
    result = {'schema': 'C2_PROFILER_MICROBENCH_V1', 'iterations': iterations,
              'status': 'CUDA_EMPTY_STAGE_ONLY' if cuda else 'CPU_MICROBENCHMARK_ONLY',
              'resources': resources, 'empty_loop_seconds': empty, 'modes': {}}
    for mode in ('low-overhead', 'full'):
        profile = RequestTimings(mode=mode, sync=None if cuda else lambda: None)
        profile.set_devices(devices)
        if not cuda: profile.capture_peaks = lambda: None
        started = time.perf_counter()
        for _ in range(iterations):
            with profile.stage('empty_stage', gpu=True): pass
        elapsed = time.perf_counter()-started
        report = profile.report('EMPTY_STAGE_NOT_INFERENCE')
        result['modes'][mode] = {'wall_seconds': elapsed,
            'measured_delta_vs_empty_loop_seconds': elapsed-empty,
            'seconds_per_empty_stage': elapsed/iterations,
            **{k: report[k] for k in ('profiling_overhead_seconds', 'cuda_sync_overhead_seconds',
                                      'vram_sampling_overhead_seconds')}}
        if not cuda:
            result['modes'][mode]['cuda_sync_overhead_seconds'] = None
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--execute-cuda-probe', action='store_true')
    p.add_argument('--gpu-slot-confirmed', action='store_true')
    args = p.parse_args(argv)
    if args.out.exists(): raise FileExistsError('Create-only microbenchmark output')
    if args.execute_cuda_probe and not args.gpu_slot_confirmed:
        p.error('Confirm a team GPU slot before CUDA instrumentation probe')
    # Reserve output atomically, even if another benchmark starts concurrently.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as output:
        try:
            result = measure(args.iterations, cuda=args.execute_cuda_probe)
            json.dump(result, output, indent=2)
        except Exception as error:
            json.dump({'status': getattr(error, 'status', 'FAILED'), 'error': str(error)}, output)
            raise
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__': raise SystemExit(main())
