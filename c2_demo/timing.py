"""Wall-clock stage profiling; no model execution or eager torch import."""
from contextlib import contextmanager
import sys
import time


STAGES = (
    'queue_wait', 'asset_validation', 'source_validation', 'input_loading',
    'hf_download_or_cache_lookup', 'countgd_load', 'qwen_load', 'b0_two_pass',
    'v7_sheet_verify', 'confounder_discovery', 'router', 'negative_feedback',
    'v75_grid4', 'v75_grid8', 'v75_grid12', 'qwen_v75_gate',
    'output_serialization', 'resource_release',
)


def cuda_sync():
    torch = sys.modules.get('torch')
    if torch is not None and torch.cuda.is_initialized():
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)


def cuda_peaks(reset=False):
    torch = sys.modules.get('torch')
    if torch is None or not torch.cuda.is_initialized():
        return None
    result = []
    for device in range(torch.cuda.device_count()):
        result.append({'device': f'cuda:{device}',
                       'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                       'peak_reserved_bytes': torch.cuda.max_memory_reserved(device)})
        if reset:
            torch.cuda.reset_peak_memory_stats(device)
    return result


class RequestTimings:
    def __init__(self, *, sync=cuda_sync, clock=time.perf_counter):
        self.clock, self.sync = clock, sync
        self.started = clock()
        self.records = []
        self.metadata = {'peak_vram_snapshot': None}

    def capture_peaks(self):
        # The unchanged official engine resets CUDA peaks for every infer().
        # Sample each completed inference as well as stage boundaries.
        current = cuda_peaks()
        if current is not None:
            previous = {r['device']: r for r in self.metadata.get('peak_vram_snapshot') or []}
            for row in current:
                old = previous.get(row['device'], row)
                previous[row['device']] = {k: max(v, old[k]) if k != 'device' else v
                                           for k, v in row.items()}
            self.metadata['peak_vram_snapshot'] = list(previous.values())

    @contextmanager
    def stage(self, name, *, gpu=False):
        if gpu:
            self.sync()
            self.capture_peaks()
        started = self.clock()
        outcome = 'PASS'
        try:
            yield
        except BaseException:
            outcome = 'FAILED'
            raise
        finally:
            if gpu:
                self.sync()
                self.capture_peaks()
            self.records.append({'stage': name, 'seconds': self.clock() - started,
                                 'status': outcome, 'cuda_synchronized': gpu})

    def report(self, status):
        stages = {name: {'seconds': 0.0, 'calls': 0, 'status': 'NOT_RUN'} for name in STAGES}
        for record in self.records:
            summary = stages.setdefault(record['stage'], {'seconds': 0.0, 'calls': 0, 'status': 'NOT_RUN'})
            summary['seconds'] += record['seconds']
            summary['calls'] += 1
            if summary['status'] != 'FAILED':
                summary['status'] = record['status']
        peaks = self.metadata['peak_vram_snapshot'] if 'peak_vram_snapshot' in self.metadata else cuda_peaks()
        return {'schema': 'C2_LATENCY_V1', 'status': status,
                'clock': 'time.perf_counter', 'total_wall_seconds': self.clock() - self.started,
                'stages': stages, 'events': self.records, 'metadata': self.metadata,
                'peak_vram': peaks, 'gpu_metrics_status': 'MEASURED' if peaks is not None else 'NOT_MEASURED',
                'interpretation': 'Inclusive wall times; nested stages are not additive. '
                                  'Total excludes writing timings.json itself and UI upload/render.'}


@contextmanager
def stage(profile, name, *, gpu=False):
    if profile is None:
        yield
    else:
        with profile.stage(name, gpu=gpu):
            yield
