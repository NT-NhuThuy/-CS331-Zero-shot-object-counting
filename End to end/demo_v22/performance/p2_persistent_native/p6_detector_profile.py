#!/usr/bin/env python3
"""Profile real detector calls in the P23 UNICOUNT pipeline, without changing outputs."""
import ast
import functools
import inspect
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import fcntl

HERE = Path(__file__).resolve().parent
import unicount_v23_native_integration as p23
p2 = p23.p2
assert p2.sha(HERE/'unicount_v23_native_integration.py') == '2fbf1a4f5a04d4a8c13662afe8e377acc90e4c5a81e38dbfd00d98b77557fa21'
IMAGE = p23.NEW/'website_v22/jobs/003433f0b5de7ad2a295cc1a80a0bbf4/input.png'
IMAGE_SHA = '9de1d6a7a939d6eaca0cf0c6d6191ec5a3e1f8f3d7b6350e801eb2924337c9c6'
REF = p23.BRIDGE/'generalized_sessions/e84_jmrnwlxh'
QUERY = 'bee'


def run_path():
    p=Path(os.environ['P23_RUN']).resolve()
    assert p.parent == p23.ROOT.resolve() and p.name.startswith('p6_bee_') and p.is_dir()
    return p


def transformed():
    tree=ast.parse(p23.transformed_adapter())
    stages=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='stage_worker']
    assert len(stages)==1
    calls=[n for n in ast.walk(stages[0]) if isinstance(n,ast.Call) and ast.unparse(n)=='g.execute_stage(session, stage)']
    assert len(calls)==1, 'stage_worker contract changed'
    c=calls[0];c.func=ast.Name(id='_p6_profile_stage',ctx=ast.Load());c.args.insert(0,ast.Name(id='g',ctx=ast.Load()))
    # Import after any module docstring/future imports; adapter has none of the latter.
    assert not any(isinstance(n,ast.ImportFrom) and n.module=='__future__' for n in tree.body)
    tree.body.insert(0,ast.ImportFrom(module='p6_detector_profile',names=[ast.alias(name='profile_stage',asname='_p6_profile_stage')],level=0))
    ast.fix_missing_locations(tree)
    source=ast.unparse(tree)+'\n';compile(source,'p6_live.py','exec');return source


def summary(values):
    if not values:return {'calls':0,'total_seconds':0.0}
    return {'calls':len(values),'total_seconds':sum(values),'mean_seconds':statistics.mean(values),
            'median_seconds':statistics.median(values),'first_seconds':values[0],'max_seconds':max(values)}


def profile_stage(g, session, stage):
    if stage not in ('baseline','feedback'):
        return g.execute_stage(session,stage)
    p2.host_guard();p23.check_session(session);run=run_path()
    rt=g.rt;original=rt.init_detector
    timings={k:[] for k in ('init_detector','infer','forward')};sources={};patched=[];source_targets=[]
    def capture_source(label,obj):
        try:
            s=inspect.getsource(obj);path=inspect.getsourcefile(obj)
            if path and len(s)<=120000:
                sources[label]={'file':str(Path(path).resolve()),'source':s}
        except (TypeError,OSError):pass
    def wrap(obj,name,label):
        fn=getattr(obj,name);assert callable(fn)
        @functools.wraps(fn)
        def timed(*a,**kw):
            t=time.monotonic()
            try:return fn(*a,**kw)
            finally:timings[label].append(time.monotonic()-t)
        setattr(obj,name,timed);patched.append((obj,name,fn))
    @functools.wraps(original)
    def init(*a,**kw):
        t=time.monotonic();detector=original(*a,**kw);timings['init_detector'].append(time.monotonic()-t)
        source_targets.extend([('detector_class',type(detector)),('engine_class',type(detector.engine)),
                               ('detector_infer',detector.infer),('engine_forward',detector.engine.forward),
                               ('effective_init_detector',original)])
        backend=getattr(detector.engine,'backend',None)
        if backend is not None:source_targets.append(('backend_class',type(backend)))
        wrap(detector.engine,'forward','forward');wrap(detector,'infer','infer')
        print('P6 DETECTOR INIT',stage,timings['init_detector'][-1],flush=True)
        return detector
    rt.init_detector=init;t=time.monotonic();ok=False
    try:
        result=g.execute_stage(session,stage);ok=True;return result
    finally:
        rt.init_detector=original
        for obj,name,fn in reversed(patched):setattr(obj,name,fn)
        import torch
        out={'stage':stage,'completed':ok,'stage_host_wall_seconds':time.monotonic()-t,
             'timings':{k:summary(v) for k,v in timings.items()},'raw_wall_seconds':timings,
             'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30 if torch.cuda.is_initialized() else None,
             'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30 if torch.cuda.is_initialized() else None,
             'host_wall_timing_no_extra_cuda_sync':True}
        p2.write(run/f'{stage}_detector_profile.json',out)
        for label,obj in source_targets:capture_source(label,obj)
        p2.write(run/f'{stage}_detector_sources.json',sources)
        print('P6 PROFILE',json.dumps({k:v for k,v in out.items() if k!='raw_wall_seconds'}),flush=True)


def static():
    p23.static();transformed()
    assert p2.sha(IMAGE)==IMAGE_SHA
    ref=p2.load(REF/'final_result.json')
    assert ref['status']=='E8_GENERALIZED_COMPLETE' and ref['full_pipeline_complete'] is True and ref['gt_used'] is False
    assert ref['query_text']==QUERY and ref['image_sha256']==IMAGE_SHA
    assert ref['v75_tile_calls']==224 and ref['v75_detector_forwards']==448
    print('P6 STATIC CONTRACT PASS',flush=True);return ref


def live():
    ref=static();locks=[];p23.ROOT.mkdir(parents=True,exist_ok=True)
    try:
        for p in (p23.NEW/'locks/website_comparison.lock',p23.NEW/'locks/gpu152_demo.lock'):
            assert p.is_file();f=p.open('a+');locks.append(f);fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p2.gate()
        run=Path(tempfile.mkdtemp(prefix='p6_bee_',dir=p23.ROOT));print('P6 RUN',run,flush=True)
        adapter=run/'p6_live.py';adapter.write_text(transformed())
        env=os.environ.copy();env['P23_RUN']=str(run);env['PYTHONPATH']=os.pathsep.join([str(HERE),str(p23.BRIDGE),env.get('PYTHONPATH','')])
        cmd=[sys.executable,'-B','-u',str(adapter),'--image',str(IMAGE),'--query',QUERY]
        t=time.monotonic();session=None
        proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,
                              pass_fds=tuple(f.fileno() for f in locks),start_new_session=True)
        try:
            with (run/'pipeline.log').open('x') as log:
                for line in proc.stdout:
                    print(line,end='',flush=True);log.write(line);log.flush()
                    if line.startswith('SESSION: '):session=p23.check_session(line.split(': ',1)[1].strip())
            assert proc.wait()==0,'Pipeline failed; preserve log'
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            proc.stdout.close()
        assert session is not None
        res=p2.load(session/'final_result.json');assert res['full_pipeline_complete'] is True and res['gt_used'] is False
        keys=('status','image_sha256','query_text','final_unicount_count','route','native_calls','v75_tile_calls','v75_detector_forwards','v75','certification')
        parity={k:res[k]==ref[k] for k in keys}
        profiles={s:p2.load(run/f'{s}_detector_profile.json') for s in ('baseline','feedback')}
        assert all(p['completed'] for p in profiles.values())
        assert profiles['baseline']['timings']['init_detector']['calls']==1
        assert profiles['feedback']['timings']['init_detector']['calls']==1
        assert profiles['feedback']['timings']['forward']['calls']>=448
        trace=[json.loads(x) for x in (run/'native_trace.jsonl').read_text().splitlines()]
        native={s:sum(x['model_loads'] for x in trace if x['stage']==s) for s in ('encode','infer')}
        recovery=sum(x['stage']=='recovery' for x in trace)
        report={'status':'P6_PROFILE_PASS' if all(parity.values()) else 'P6_PROFILE_PARITY_DIFFERENCE',
                'session':str(session),'wall_seconds':time.monotonic()-t,'old_stage_seconds':ref['stage_wall_seconds'],
                'new_stage_seconds':res['stage_wall_seconds'],'old_completed_stage_seconds':ref['completed_stage_seconds'],
                'new_completed_stage_seconds':res['completed_stage_seconds'],'parity_fields':parity,
                'profiles':{s:{k:v for k,v in p.items() if k!='raw_wall_seconds'} for s,p in profiles.items()},
                'native_model_loads':native,'native_recovery_calls':recovery,'historical_control_not_fresh':True,
                'detector_algorithm_modified':False,'website_modified':False}
        p2.write(run/'p6_summary.json',report);print(json.dumps(report,indent=2),flush=True)
        subprocess.run(['nvidia-smi','-i','0'],check=True)
        assert all(parity.values()),'Review parity differences before continuing'
        print('P6 PROFILE PASS',run,flush=True)
    finally:
        for f in reversed(locks):f.close()


if __name__=='__main__':
    if sys.argv[1:]==['--check']:static()
    elif sys.argv[1:]==['--run']:
        signal.signal(signal.SIGHUP,p23.interrupted);signal.signal(signal.SIGTERM,p23.interrupted);live()
    else:raise SystemExit('Use --check or --run')
