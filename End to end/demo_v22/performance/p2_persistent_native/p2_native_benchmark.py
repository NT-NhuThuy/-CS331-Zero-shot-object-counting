#!/usr/bin/env python3
"""Isolated P2 benchmark: fresh SAM encodes, cold vs resident CycleGRPO."""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

BASE = Path('/mlcv1/WorkingSpace/Personal/core_baotg/thu')
NEW = BASE / 'UNICOUNT_GPU152_V22'
STAGE = NEW / 'port_stage'
BRIDGE = STAGE / 'runtime_bridge'
NATIVE = STAGE / 'runtime_fixed'
E7 = NATIVE / 'E7'
WORK = NATIVE / 'WORK'
ACTIONS = E7 / 'native_action_runs'
PERF = NEW / 'performance/p2_persistent_native'
WORKER = E7 / 'native_action_worker_e8_offload_fixed.py'
REFS = (
    'ee5a0541e7a215d6d4cb73eb726171ab3a5395d43a1dcbfdb1cac3bc40b65096',
    '082803e7de84f637cc4d69221461557a8e3fa0ba903cc411a9e47a29bd01c64d',
)
LOCK_SHA = '58bf9637ec4ae733d52c42bf7fe6c36567ea0b1651e82379c47acec02e5ceab7'


def load(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write(path, data):
    with Path(path).open('x') as f:
        json.dump(data, f, indent=2)


def host_guard():
    assert os.uname().nodename == 'pc-152-Precision-T7610'
    assert os.getuid() == 1011
    assert os.environ.get('UNICOUNT_DIRECT_GPU152') == '1'
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == '0'
    assert sys.flags.optimize == 0, 'Assertions must remain enabled'


def gate():
    free, util = map(int, subprocess.check_output([
        'nvidia-smi', '-i', '0', '--query-gpu=memory.free,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True).strip().split(','))
    ram = next(int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines()
               if x.startswith('MemAvailable:'))
    print('RESOURCE:', free, 'MiB GPU free;', util, '% util;', ram/1024**2, 'GiB RAM available', flush=True)
    assert free >= 20480 and util <= 10 and ram >= 20*1024**2, 'BLOCKED_RESOURCE'


def request_check(path):
    path = Path(path).resolve()
    assert path.parent.parent == ACTIONS.resolve()
    req = load(path)
    image = Path(req['image_path']).resolve()
    assert req['schema'] == 'unicount_native_action_v1' and req['uses_gt'] is False
    assert image.is_relative_to((BRIDGE / 'generalized_sessions/e84_mgve43h4/images').resolve())
    assert sha(image) == req['image_sha256'] and sha(path) in REFS
    return req


def code_for_infer():
    tree = ast.parse(WORKER.read_text(), filename=str(WORKER))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    loader = [n for n in calls if ast.unparse(n) == "namespace['load_qwen'](lock)"]
    jpeg = [n for n in calls if ast.unparse(n) == 'parser.clean_jpeg_data_url(str(image))']
    assert len(loader) == len(jpeg) == 1, 'Unexpected worker layout; stop'
    # Keep the original loader and arguments, only cache its return value.
    call = loader[0]
    call.args = [call.func, *call.args]
    call.func = ast.Name(id='_p2_load', ctx=ast.Load())
    jpeg[0].args[0] = ast.Name(id='_gpu152_jpeg_path', ctx=ast.Load())
    ast.fix_missing_locations(tree)
    return compile(tree, str(WORKER), 'exec')


def set_env(path):
    req = request_check(path)
    os.environ.update(E7=str(E7), WORK=str(WORK), FSC_IMAGES=str(Path(req['image_path']).resolve().parent),
                      E8_GPU_WEIGHT_MIB='6144', E8_CPU_WEIGHT_MEMORY='10GiB')


def child(mode, requests):
    host_guard()
    import torch
    free, total = torch.cuda.mem_get_info()
    assert free >= 12*2**30, 'BLOCKED_NATIVE_VRAM'
    torch.cuda.set_per_process_memory_fraction(min(1.0, 10*2**30/total), device=0)
    sys.path.insert(0, str(BRIDGE))
    from native_jpeg_transport import prepare
    if mode == 'encode':
        assert len(requests) == 1
        path = requests[0]
        set_env(path)
        sys.argv = [str(WORKER), 'encode', str(path)]
        sys.path.insert(0, str(E7))
        exec(compile(WORKER.read_text(), str(WORKER), 'exec'),
             {'__name__': '__main__', '__file__': str(WORKER), '__package__': None})
        return
    assert mode == 'infer' and 1 <= len(requests) <= 2
    code = code_for_infer()
    cache = None
    cache_key = None
    loads = 0
    hits = 0
    load_seconds = 0.0

    def load_once(loader, lock):
        nonlocal cache, cache_key, loads, hits, load_seconds
        key = json.dumps(lock, sort_keys=True)
        if cache is None:
            t = time.monotonic()
            cache = loader(lock)
            torch.cuda.synchronize()
            load_seconds += time.monotonic() - t
            cache_key = key
            loads += 1
            print('P2 MODEL LOAD', loads, flush=True)
        else:
            assert key == cache_key, 'Runtime lock changed'
            hits += 1
            print('P2 RESIDENT HIT', hits, flush=True)
        return cache

    for path in requests:
        set_env(path)
        assert torch.cuda.mem_get_info()[0] >= 12*2**30, 'BLOCKED_NATIVE_VRAM'
        assert sha(WORK / 'native_probe/runtime_lock.json') == LOCK_SHA
        assert not (path.parent / 'result.json').exists()
        torch.cuda.reset_peak_memory_stats()
        t = time.monotonic()
        before = (loads, hits, load_seconds)
        jpeg = prepare(path, path.parent)
        argv, syspath = sys.argv[:], sys.path[:]
        ns = {'__name__': '__main__', '__file__': str(WORKER), '__package__': None,
              '_gpu152_jpeg_path': str(jpeg), '_p2_load': load_once}
        try:
            sys.argv = [str(WORKER), 'infer', str(path)]
            sys.path.insert(0, str(E7))
            exec(code, ns)
            torch.cuda.synchronize()
            assert ns['budget'] == 6144, 'Unexpected GPU weight budget'
            placement = {k: str(v) for k, v in cache[0].hf_device_map.items()}
            assert 'disk' not in placement.values()
            assert len([v for k,v in placement.items() if k.startswith('model.language_model.layers.') and v == '0']) == 20
            assert (loads-before[0], hits-before[1]) in ((1,0),(0,1))
            write(path.parent/'p2_profile.json', {
                'request_sha256': sha(path), 'wall_seconds': time.monotonic()-t,
                'model_loads': loads-before[0], 'resident_hits': hits-before[1],
                'model_load_seconds': load_seconds-before[2],
                'peak_allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                'peak_reserved_gib': torch.cuda.max_memory_reserved()/2**30,
                'placement': placement})
        finally:
            sys.argv[:] = argv
            sys.path[:] = syspath
            ns.clear()
    assert loads == 1 and hits == len(requests)-1
    print('P2 CHILD PASS', 'loads=',loads,'hits=',hits,flush=True)
    # Child exits after its assigned actions, releasing its own CUDA context.


def references():
    result = []
    for target in REFS:
        matches = [p.parent for p in ACTIONS.glob('action_*/result.json')
                   if load(p).get('request_sha256') == target]
        assert len(matches) == 1, f'Expected one historical reference: {target}'
        ref = matches[0]
        req = request_check(ref/'request.json')
        old = load(ref/'result.json')
        assert old['status'] == 'NATIVE_ACTION_COMPLETE' and old['uses_gt'] is False
        assert old['runtime_lock_sha256'] == LOCK_SHA and old['op'] == req['op']
        result.append(ref)
    return result


def new_job(ref, arm):
    job = Path(tempfile.mkdtemp(prefix='perf_p2_'+arm+'_', dir=ACTIONS))
    shutil.copy2(ref/'request.json', job/'request.json')
    request_check(job/'request.json')
    return job


def parity(ref, job):
    old, new = load(ref/'result.json'), load(job/'result.json')
    for k in ('status','origin','request_sha256','runtime_lock_sha256','op','verdict','raw_response',
              'output_tokens','generation_attempts','sam_tokenizer_regions','uses_gt'):
        assert new[k] == old[k], f'Parity failed: {job} {k}'
    a,b = load(ref/'encodings.json'),load(job/'encodings.json')
    assert a['request_sha256'] == b['request_sha256'] == sha(job/'request.json')
    assert a['encodings'] == b['encodings'], f'Encoding parity failed: {job}'
    assert sha(ref/'native_transport.jpg') == sha(job/'native_transport.jpg'), 'JPEG parity failed'
    return load(job/'p2_profile.json')


def main():
    host_guard()
    code_for_infer()
    refs = references()
    print('P2 STATIC CONTRACT PASS', flush=True)
    for ref in refs:
        print('REFERENCE', ref.name, load(ref/'result.json')['op'], flush=True)
    if sys.argv[1:] == ['--check']:
        return
    assert sys.argv[1:] == ['--run']
    locks = []
    for p in (NEW/'locks/website_comparison.lock', NEW/'locks/gpu152_demo.lock', WORK/'native_smoke.lock'):
        assert p.is_file(), f'Missing established lock: {p}'
        f = p.open('a+')
        fcntl.flock(f, fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(f)
    gate()
    sys.path.insert(0,str(BRIDGE))
    import unicount_ws165_live as bridge
    bridge.require_direct_gpu152()
    bridge.rt.check_sources()
    report = Path(tempfile.mkdtemp(prefix='run_',dir=PERF))
    cold, warm = [], []
    def launch(mode, jobs):
        gate()
        t = time.monotonic()
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--child',mode,
                        *(str(j/'request.json') for j in jobs)], check=True, timeout=900,
                       pass_fds=tuple(f.fileno() for f in locks))
        return time.monotonic()-t
    for ref in refs:
        a,b = new_job(ref,'cold'),new_job(ref,'resident')
        cold.append(a); warm.append(b)
        elapsed = launch('encode',[a])
        # Both arms receive the SAME freshly computed encoding, not historical tokens.
        shutil.copy2(a/'encodings.json',b/'encodings.json')
        print('FRESH ENCODE SHARED',elapsed,a,b,flush=True)
    cold_times = [launch('infer',[a]) for a in cold]
    warm_time = launch('infer',warm)
    cold_profiles = [parity(r,a) for r,a in zip(refs,cold)]
    warm_profiles = [parity(r,b) for r,b in zip(refs,warm)]
    assert sum(p['model_loads'] for p in cold_profiles) == 2
    assert [p['model_loads'] for p in warm_profiles] == [1,0]
    assert [p['resident_hits'] for p in warm_profiles] == [0,1]
    summary = {'status':'P2_PARITY_PASS','weight_budget_mib':6144,'allocator_cap_gib':10,
               'cold_infer_wall_seconds':sum(cold_times),'resident_infer_wall_seconds':warm_time,
               'infer_speedup':sum(cold_times)/warm_time,'cold_model_loads':2,'resident_model_loads':1,
               'cold_profiles':cold_profiles,'resident_profiles':warm_profiles,
               'cold_evidence':[str(p) for p in cold],'resident_evidence':[str(p) for p in warm],
               'shared_fresh_encode':True,'full_pipeline_benchmark':False}
    write(report/'summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)
    print('P2 PARITY PASS',report,flush=True)
    subprocess.run(['nvidia-smi','-i','0'],check=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--child']:
        child(sys.argv[2], [Path(x).resolve() for x in sys.argv[3:]])
    else:
        main()
