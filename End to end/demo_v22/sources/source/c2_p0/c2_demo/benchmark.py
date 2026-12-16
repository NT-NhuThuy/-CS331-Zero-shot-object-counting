"""Same-input live benchmark: separate process per policy, 1 cold + 3 warm.

No replay mode, no GT, no automatic precision/protocol/asset changes. GPU
execution requires --execute-gpu. Without it, print a plan and do not load models.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

from .contracts import atomic_json, no_gt, sha256
from .model_session import POLICIES, gpu_inventory
from .service import C2InferenceService, ServiceConfig


def summarize(values):
    if len(values) < 3:
        return {'samples': len(values), 'median_seconds': None, 'p95_seconds': None}
    # A 3-request warm median is descriptive only; do not advertise its p95.
    p95 = sorted(values)[math.ceil(.95 * len(values)) - 1] if len(values) >= 20 else None
    return {'samples': len(values), 'median_seconds': statistics.median(values),
            'p95_seconds': p95, 'p95_status': 'MEASURED' if p95 is not None else 'INSUFFICIENT_SAMPLES_MIN_20'}


def scientific_payload(directory):
    directory = Path(directory)
    if (directory / 'FAILED.json').exists():
        raise ValueError('Failed or partial inference cannot enter benchmark comparison')
    required = ('request.json', 'stage1_baseline.json', 'stage2_v7_qwen.json',
                'stage3_v7_feedback_and_route.json', 'stage4_v75_gate.json',
                'prediction.json', 'run_provenance.json', 'timings.json')
    data = {name: json.loads((directory / name).read_text(encoding='utf-8')) for name in required}
    prediction = data['prediction.json']
    if data['timings.json']['status'] != 'COMPLETED_LIVE_NOT_PARITY_CERTIFIED':
        raise ValueError('Incomplete timing record')
    if prediction.get('evidence_level') != 'LIVE_INFERENCE_OUTPUT_NOT_CANONICAL_CERTIFICATE':
        raise ValueError('Only live inference outputs are comparable')
    no_gt(data)
    # These fields describe time/resources, not the scientific outputs.
    runtime_keys = {'elapsed_seconds', 'elapsed_sec', 'latency_seconds', 'peak_vram_bytes'}
    def stable(value):
        if isinstance(value, dict):
            return {k: stable(v) for k, v in value.items() if k not in runtime_keys}
        if isinstance(value, list):
            return [stable(v) for v in value]
        return value
    result = {name: stable(data[name]) for name in (
        'stage1_baseline.json', 'stage2_v7_qwen.json',
        'stage3_v7_feedback_and_route.json', 'stage4_v75_gate.json')}
    result['prediction'] = {k: prediction[k] for k in (
        'mode', 'count', 'baseline_count', 'v7_count', 'v75_standalone_count',
        'recovery_eligible', 'recovery_accepted', 'v7_route', 'query_id', 'query',
        'image_sha256', 'gt_used_for_inference', 'qwen_calls',
        'feedback_detector_forwards', 'tile_detector_forwards', 'v75_execution_status')}
    result['identity'] = {k: data['request.json'][k] for k in (
        'image_sha256', 'query', 'query_id', 'qwen_revision', 'source_sha256', 'mode')}
    result['detector_provenance'] = stable(data['run_provenance.json'])
    if prediction['recovery_eligible']:
        result['tiles'] = json.loads((directory / 'v75_tiles.json').read_text(encoding='utf-8'))
    no_gt(result)
    return result


def arm(args, out):
    if not gpu_inventory():
        raise RuntimeError('CUDA GPU unavailable; no CPU inference substitution')
    out.mkdir(parents=True, exist_ok=False)
    service = C2InferenceService(ServiceConfig(source_repo=args.repo,
        official_config=args.official_config, qwen_revision=args.qwen_revision,
        runs_root=out, input_root=args.image.resolve().parent, policy=args.policy,
        strict_gpu_only=args.strict_gpu_only, profiling_mode=args.profiling_mode,
        cache_dir=args.hf_cache_dir, offline=not args.allow_download,
        b0_directory=args.b0_directory, request_timeout=args.timeout_seconds))
    rows = []
    locked = input_identity(args)
    try:
        start = time.perf_counter()
        startup = service.start()
        startup_seconds = time.perf_counter()-start
        atomic_json(out/'service_start.json', startup)
        if startup['status'] != 'READY':
            raise RuntimeError(f"{startup['status']}: service startup blocked; see service_start.json")
        for i in range(args.warm_runs + 1):
            if input_identity(args) != locked:
                raise ValueError('Benchmark inputs/source changed during execution')
            directory = out / f'request_{i:02d}'
            start = time.perf_counter()
            response = service.predict({'image_path': str(args.image.resolve()), 'query': args.query,
                'query_id': args.query_id, 'mode': args.mode, 'run_id': directory.name})
            if response['status'] != 'COMPLETED_LIVE':
                atomic_json(out/'service_failure.json', response)
                raise RuntimeError(f"{response['status']}: live request rejected; see service_failure.json")
            wall = time.perf_counter() - start
            if input_identity(args) != locked:
                raise ValueError('Benchmark inputs/source changed during inference')
            timing = json.loads((directory / 'timings.json').read_text(encoding='utf-8'))
            payload = scientific_payload(directory)
            digest = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                                allow_nan=False).encode()).hexdigest()
            rows.append({'request_index': i, 'kind': 'cold_start' if i == 0 else 'warm_request',
                         'wall_seconds': wall, 'scientific_sha256': digest, 'timings': timing,
                         'api_response': response})
        atomic_json(out / 'arm_result.json', {'policy': args.policy, 'runs': rows,
            'strict_gpu_only': args.strict_gpu_only, 'profiling_mode': args.profiling_mode,
            'service_startup_seconds': startup_seconds, 'service_startup': startup,
            'cold_including_startup_seconds': startup_seconds + rows[0]['wall_seconds'],
            'warm': summarize([r['wall_seconds'] for r in rows[1:]]),
            'same_output_all_requests': len({r['scientific_sha256'] for r in rows}) == 1})
    finally:
        service.close()


def resource_comparability(before, after):
    observations = [r['timings']['metadata'].get(k, {}) for arm in (before, after)
                    for r in arm['runs'] for k in ('gpu_preflight', 'gpu_final')
                    if 'metadata' in r['timings']]
    if len(observations) != 2*(len(before['runs'])+len(after['runs'])):
        return 'NOT_MEASURED'
    if any(r.get('sharing') != 'NO_COMPETING_COMPUTE_PROCESS_OBSERVED' for r in observations):
        return 'NOT_COMPARABLE_SHARED_OR_UNKNOWN'
    identities = {json.dumps([(d['device'], d['uuid'], d['name']) for d in r['devices']], sort_keys=True)
                  for r in observations}
    return 'NO_COMPETING_COMPUTE_OBSERVED_SAME_DEVICES' if len(identities) == 1 else 'NOT_COMPARABLE_DEVICE_CHANGE'


def comparison(before, after):
    expected = before['runs'][0]['scientific_sha256']
    unchanged = all(r['scientific_sha256'] == expected for r in before['runs'] + after['runs'])
    resources = resource_comparability(before, after)
    comparable = resources == 'NO_COMPETING_COMPUTE_OBSERVED_SAME_DEVICES'
    stages = []
    for name in before['runs'][0]['timings']['stages']:
        b = [r['timings']['stages'][name]['seconds'] for r in before['runs'][1:]]
        a = [r['timings']['stages'][name]['seconds'] for r in after['runs'][1:]]
        bm, am = summarize(b)['median_seconds'], summarize(a)['median_seconds']
        stages.append({'stage': name, 'before_median_seconds': bm, 'after_median_seconds': am,
                       'speedup': bm / am if comparable and unchanged and am and bm is not None else None,
                       'changed_output': not unchanged})
    b, a = before['warm']['median_seconds'], after['warm']['median_seconds']
    return {'status': 'PASS_SAME_SCIENTIFIC_OUTPUTS' if unchanged else 'FAIL_CHANGED_OUTPUTS',
            'comparison': 'Exact scientific JSON equality; no tolerance relaxation',
            'before': before['warm'], 'after': after['warm'], 'stages': stages,
            'warm_speedup': b / a if comparable and unchanged and a and b is not None else None,
            'resource_comparability': resources,
            'speedup_caveat': 'Process snapshots are not proof of exclusive access or identical GPU clocks/utilization',
            'original_253_seconds_speedup': 'NOT_MEASURED_UNKNOWN_ENVIRONMENT',
            'canonical_B0_parity': 'NOT_CERTIFIED', 'V5_179': 'DIAGNOSTIC_ONLY'}


def input_identity(args):
    return {'image_sha256': sha256(args.image),
            'official_config_sha256': sha256(args.official_config), 'query': args.query,
            'query_id': args.query_id, 'qwen_revision': args.qwen_revision, 'mode': args.mode,
            'source_sha256': {str(f): sha256(f) for f in sorted(Path(__file__).parent.glob('*.py'))}}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--query', required=True)
    p.add_argument('--query-id', required=True)
    p.add_argument('--repo', type=Path, default=Path('.'))
    p.add_argument('--official-config', type=Path, required=True)
    p.add_argument('--qwen-revision', required=True)
    p.add_argument('--out-dir', type=Path, required=True)
    p.add_argument('--mode', choices=('full-live', 'frozen-b0'), default='full-live')
    p.add_argument('--b0-directory', type=Path)
    p.add_argument('--policy', choices=POLICIES, default='auto')
    p.add_argument('--before-policy', choices=POLICIES, default='sequential')
    p.add_argument('--strict-gpu-only', action='store_true')
    p.add_argument('--profiling-mode', choices=('full', 'low-overhead'), default='full')
    p.add_argument('--before-profiling-mode', choices=('full', 'low-overhead'), default='full')
    p.add_argument('--gpu-slot-confirmed', action='store_true', help='Team has approved this WS165 GPU slot')
    p.add_argument('--hf-cache-dir', type=Path)
    p.add_argument('--warm-runs', type=int, default=3)
    p.add_argument('--timeout-seconds', type=int, default=3600)
    p.add_argument('--allow-download', action='store_true')
    p.add_argument('--execute-gpu', action='store_true')
    p.add_argument('--_arm', action='store_true', help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.warm_runs < 3 or args.timeout_seconds <= 0:
        p.error('At least 3 warm requests and a positive timeout are required')
    if not args.execute_gpu:
        print(json.dumps({'status': 'PLAN_ONLY_GPU_NOT_RUN', 'before_policy': args.before_policy,
            'after_policy': args.policy, 'requests_per_arm': 1 + args.warm_runs,
            'mode': args.mode, 'strict_gpu_only': args.strict_gpu_only,
            'before_profiling_mode': args.before_profiling_mode, 'after_profiling_mode': args.profiling_mode,
            'prediction_cache': False, 'speedup': 'NOT_MEASURED'}, indent=2))
        return 0
    if args.out_dir.exists(): raise FileExistsError('Create-only benchmark output directory')
    if not args.gpu_slot_confirmed:
        p.error('GPU_NOT_TESTED: a team-confirmed GPU slot (--gpu-slot-confirmed) is required')
    created = False
    try:
        if args._arm:
            arm(args, args.out_dir)
            return 0
        if not gpu_inventory():
            raise RuntimeError('CUDA GPU unavailable; benchmark not measured')
        args.out_dir.mkdir(parents=True, exist_ok=False)
        created = True
        locked = input_identity(args)
        atomic_json(args.out_dir / 'input_lock.json', locked)
        for name, policy, profiling in [('before', args.before_policy, args.before_profiling_mode),
                                         ('after', args.policy, args.profiling_mode)]:
            if input_identity(args) != locked:
                raise ValueError('Benchmark inputs/source changed between arms')
            command = [sys.executable, '-m', 'c2_demo.benchmark', '--_arm', '--execute-gpu',
                '--image', str(args.image.resolve()), '--query', args.query, '--query-id', args.query_id,
                '--repo', str(args.repo.resolve()), '--official-config', str(args.official_config.resolve()),
                '--qwen-revision', args.qwen_revision, '--mode', args.mode, '--policy', policy,
                '--profiling-mode', profiling, '--gpu-slot-confirmed',
                '--timeout-seconds', str(args.timeout_seconds),
                '--out-dir', str((args.out_dir / name).resolve()), '--warm-runs', str(args.warm_runs)]
            for flag, value in [('--hf-cache-dir', args.hf_cache_dir), ('--b0-directory', args.b0_directory)]:
                if value is not None:
                    command.extend([flag, str(value.resolve())])
            if args.allow_download:
                command.append('--allow-download')
            if args.strict_gpu_only: command.append('--strict-gpu-only')
            with (args.out_dir / f'{name}.log').open('x', encoding='utf-8') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                               timeout=args.timeout_seconds, check=True)
            if input_identity(args) != locked:
                raise ValueError('Benchmark inputs/source changed during arm')
        before = json.loads((args.out_dir / 'before/arm_result.json').read_text(encoding='utf-8'))
        after = json.loads((args.out_dir / 'after/arm_result.json').read_text(encoding='utf-8'))
        report = comparison(before, after)
        atomic_json(args.out_dir / 'benchmark_result.json', report)
        print(json.dumps(report, indent=2))
        return 0 if report['status'].startswith('PASS') else 2
    except Exception as error:
        # Preserve failures, never accept a partial arm or manufacture a benchmark.
        if created and not (args.out_dir / 'benchmark_failure.json').exists():
            atomic_json(args.out_dir / 'benchmark_failure.json', {'status': 'FAILED_NOT_A_SPEEDUP_RESULT',
                'error_type': type(error).__name__, 'error': str(error)})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
