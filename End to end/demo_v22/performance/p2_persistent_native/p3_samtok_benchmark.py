#!/usr/bin/env python3
"""P3 isolated SAMTok benchmark, no production changes, fresh masks in both arms."""
import ast
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

# Depend on the already validated P2 harness; fail closed if it differs.
P2_SHA = '40ad28e74ffd105d708f68556594481147c78ac0ed162edb634e0c2b6283f396'
import hashlib
P2 = Path(__file__).resolve().with_name('p2_native_benchmark.py')
assert hashlib.sha256(P2.read_bytes()).hexdigest() == P2_SHA, 'Unexpected P2 harness'
import p2_native_benchmark as p2

PERF = p2.NEW / 'performance/p3_persistent_samtok'


def encode_code():
    tree = ast.parse(p2.WORKER.read_text(), filename=str(p2.WORKER))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and ast.unparse(n) == 'native.load_vq(lock)']
    assert len(calls) == 1, 'Unexpected SAMTok loader layout'
    call = calls[0]
    call.args = [call.func, *call.args]
    call.func = ast.Name(id='_p3_load', ctx=ast.Load())
    ast.fix_missing_locations(tree)
    return compile(tree, str(p2.WORKER), 'exec')


def child(paths):
    p2.host_guard()
    assert 1 <= len(paths) <= 2
    import torch
    free, total = torch.cuda.mem_get_info()
    assert free >= 12*2**30, 'BLOCKED_NATIVE_VRAM'
    torch.cuda.set_per_process_memory_fraction(min(1.0, 10*2**30/total), device=0)
    code = encode_code()
    cache = None
    cache_key = None
    loads = hits = 0
    load_seconds = 0.0

    def load_once(loader, lock):
        nonlocal cache, cache_key, loads, hits, load_seconds
        key = json.dumps(lock, sort_keys=True)
        if cache is None:
            t = time.monotonic()
            cache = loader(lock)
            torch.cuda.synchronize()
            load_seconds += time.monotonic()-t
            cache_key = key
            loads += 1
            print('P3 MODEL LOAD', loads, flush=True)
        else:
            assert cache_key == key, 'Runtime lock changed'
            hits += 1
            print('P3 RESIDENT HIT', hits, flush=True)
        return cache

    for path in paths:
        p2.set_env(path)
        assert torch.cuda.mem_get_info()[0] >= 12*2**30, 'BLOCKED_NATIVE_VRAM'
        assert p2.sha(p2.WORK/'native_probe/runtime_lock.json') == p2.LOCK_SHA
        assert not (path.parent/'encodings.json').exists()
        torch.cuda.reset_peak_memory_stats()
        before = loads, hits, load_seconds
        t = time.monotonic()
        argv, syspath = sys.argv[:], sys.path[:]
        ns = {'__name__':'__main__', '__file__':str(p2.WORKER), '__package__':None,
              '_p3_load':load_once}
        try:
            sys.argv = [str(p2.WORKER), 'encode', str(path)]
            sys.path.insert(0, str(p2.E7))
            exec(code, ns)
            torch.cuda.synchronize()
            assert (loads-before[0], hits-before[1]) in ((1,0),(0,1))
            encoded = p2.load(path.parent/'encodings.json')
            assert encoded['request_sha256'] == p2.sha(path)
            p2.write(path.parent/'p3_profile.json', {
                'request_sha256':p2.sha(path), 'wall_seconds':time.monotonic()-t,
                'model_loads':loads-before[0], 'resident_hits':hits-before[1],
                'model_load_seconds':load_seconds-before[2],
                'encode_wall_seconds':encoded['wall_seconds'],
                'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30})
        finally:
            sys.argv[:] = argv
            sys.path[:] = syspath
            ns.clear()
    assert loads == 1 and hits == len(paths)-1
    print('P3 CHILD PASS', 'loads=',loads,'hits=',hits,flush=True)


def new_job(ref, arm):
    job = Path(tempfile.mkdtemp(prefix='perf_p3_'+arm+'_',dir=p2.ACTIONS))
    shutil.copy2(ref/'request.json',job/'request.json')
    p2.request_check(job/'request.json')
    return job


def verify(ref, job):
    req = p2.request_check(job/'request.json')
    a,b = p2.load(ref/'encodings.json'),p2.load(job/'encodings.json')
    assert a['request_sha256'] == b['request_sha256'] == p2.sha(job/'request.json')
    assert [r['candidate_id'] for r in b['encodings']] == [r['candidate_id'] for r in req['regions']]
    assert all(r['mask_tokens'] for r in b['encodings'])
    assert a['encodings'] == b['encodings'], f'Mask parity failed: {job}'
    assert not (job/'result.json').exists(), 'Unexpected inference output'
    profile = p2.load(job/'p3_profile.json')
    assert profile['request_sha256'] == b['request_sha256']
    return profile


def main():
    p2.host_guard()
    encode_code()
    refs = p2.references()
    for ref in refs:
        req = p2.request_check(ref/'request.json')
        print('REFERENCE',ref.name,req['op'],flush=True)
    print('P3 STATIC CONTRACT PASS',flush=True)
    if sys.argv[1:] == ['--check']:
        return
    assert sys.argv[1:] == ['--run']
    locks = []
    for path in (p2.NEW/'locks/website_comparison.lock',p2.NEW/'locks/gpu152_demo.lock',p2.WORK/'native_smoke.lock'):
        assert path.is_file(), f'Missing established lock: {path}'
        f = path.open('a+')
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        locks.append(f)
    try:
        p2.gate()
        sys.path.insert(0,str(p2.BRIDGE))
        import unicount_ws165_live as bridge
        bridge.require_direct_gpu152()
        bridge.rt.check_sources()
        PERF.mkdir(parents=True,exist_ok=True)
        report = Path(tempfile.mkdtemp(prefix='run_',dir=PERF))
        cold = [new_job(r,'cold') for r in refs]
        warm = [new_job(r,'resident') for r in refs]

        def launch(jobs):
            p2.gate()
            start = time.monotonic()
            subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'--child',
                            *(str(j/'request.json') for j in jobs)],check=True,timeout=900,
                           pass_fds=tuple(f.fileno() for f in locks))
            return time.monotonic()-start

        cold_times = [launch([j]) for j in cold]
        warm_time = launch(warm)
        cp = [verify(r,j) for r,j in zip(refs,cold)]
        wp = [verify(r,j) for r,j in zip(refs,warm)]
        assert [p['model_loads'] for p in cp] == [1,1]
        assert [p['model_loads'] for p in wp] == [1,0]
        assert [p['resident_hits'] for p in wp] == [0,1]
        for a,b in zip(cold,warm):
            assert p2.load(a/'encodings.json')['encodings'] == p2.load(b/'encodings.json')['encodings']
        summary = {'status':'P3_PARITY_PASS','actions':len(refs),'allocator_cap_gib':10,
                   'cold_encode_wall_seconds':sum(cold_times),'resident_encode_wall_seconds':warm_time,
                   'encode_speedup':sum(cold_times)/warm_time,'cold_model_loads':2,'resident_model_loads':1,
                   'cold_profiles':cp,'resident_profiles':wp,'cold_evidence':[str(j) for j in cold],
                   'resident_evidence':[str(j) for j in warm],'fresh_encode_both_arms':True,
                   'mask_token_parity':True,'full_pipeline_benchmark':False}
        p2.write(report/'summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
        print('P3 PARITY PASS',report,flush=True)
        subprocess.run(['nvidia-smi','-i','0'],check=True)
    finally:
        for f in reversed(locks):
            f.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--child']:
        child([Path(x).resolve() for x in sys.argv[2:]])
    else:
        main()
