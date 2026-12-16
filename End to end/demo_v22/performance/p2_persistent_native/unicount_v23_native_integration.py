#!/usr/bin/env python3
"""Opt-in V2.3 pilot: original live solver, resident SAMTok + CycleGRPO.
No changes to V2.2 launchers, frozen source, or website. GPU152 only.
"""
import ast
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import traceback

HERE = Path(__file__).resolve().parent
for name, digest in {
    'p2_native_benchmark.py': '40ad28e74ffd105d708f68556594481147c78ac0ed162edb634e0c2b6283f396',
    'p3_samtok_benchmark.py': '082850efb68c022013b72ca320cfcd2df7c2662bcfebe2ec89086ff040b7fca2',
}.items():
    assert hashlib.sha256((HERE/name).read_bytes()).hexdigest() == digest, name
import p2_native_benchmark as p2
import p3_samtok_benchmark as p3

SELF = Path(__file__).resolve()
BASE, NEW, BRIDGE, WORK, E7 = p2.BASE, p2.NEW, p2.BRIDGE, p2.WORK, p2.E7
OLD_ADAPTER = BRIDGE/'unicount_ws165_live.py'
OLD_RUNNER = BRIDGE/'ws165_runtime_fix.py'
ROOT = NEW/'performance/p23_native_integration'
REF = BRIDGE/'generalized_sessions/e84_mgve43h4'
IMAGE = NEW/'website_v22/jobs/9ceef1091557fa5ca84a3444ce442e0d/input.png'
IMAGE_SHA = '988e6f9540a2a9dd15e5c2e6f9504035d8913a01de363aa41abe1352b844de85'
ACTION_REFS = (*p2.REFS,
    '36016319c86517069fcde61e8adc4ced4ebafb4a2ccba52a7cd9303f7a8a0b73',
    '0352769c6e753332422c71cbad94fc9b8e26ccd98e94616b341b732bd47e0925')


def emit(*a):
    print(*a, flush=True)


def check_session(session):
    session = Path(session).resolve()
    assert session.parent == (BRIDGE/'generalized_sessions').resolve()
    assert session.is_dir()
    return session


def check_request(path, session):
    path = Path(path).resolve()
    assert path.name == 'request.json' and path.parent.parent == p2.ACTIONS.resolve()
    req = p2.load(path)
    image = Path(req['image_path']).resolve()
    assert image.is_relative_to(session/'images')
    assert req['schema'] == 'unicount_native_action_v1' and req['uses_gt'] is False
    assert p2.sha(image) == req['image_sha256']
    assert req['op'] in ('REGION_SEMANTIC','REGION_WHOLE','PAIR_IDENTITY')
    assert len(req['regions']) == (2 if req['op']=='PAIR_IDENTITY' else 1)
    return req, image


def transformed_adapter():
    tree = ast.parse(OLD_ADAPTER.read_text(), filename=str(OLD_ADAPTER))
    matches = [n for n in tree.body if isinstance(n, ast.Assign) and
               any(isinstance(t, ast.Name) and t.id=='NATIVE_RUNNER' for t in n.targets)]
    assert len(matches)==1, 'Unexpected launcher contract'
    # Change only the runner path in an independent copy.
    matches[0].value = ast.Call(func=ast.Name(id='Path',ctx=ast.Load()),args=[ast.Constant(str(SELF))],keywords=[])
    ast.fix_missing_locations(tree)
    source = ast.unparse(tree)+'\n'
    compile(source, 'unicount_v23_live.py', 'exec')
    return source


def static():
    p2.host_guard()
    assert os.environ.get('E8_GPU_WEIGHT_MIB')=='6144'
    assert os.environ.get('E8_CPU_WEIGHT_MEMORY')=='10GiB'
    assert os.environ.get('UC_NATIVE_BOOST')!='1'
    p2.code_for_infer(); p3.encode_code()
    transformed_adapter()
    assert p2.sha(WORK/'native_probe/runtime_lock.json') == p2.LOCK_SHA
    assert p2.sha(IMAGE)==IMAGE_SHA
    ref = p2.load(REF/'final_result.json')
    assert ref['full_pipeline_complete'] is True and ref['gt_used'] is False
    assert ref['image_sha256']==IMAGE_SHA and ref['query_text']=='apples'
    assert ref['final_unicount_count']==10 and ref['route']=='KEEP_BASELINE'
    for phase, run in [('p2_persistent_native','run_5owzsuqb'),('p3_persistent_samtok','run_cygrwcx4')]:
        report = p2.load(NEW/'performance'/phase/run/'summary.json')
        assert report['status'] == ('P2_PARITY_PASS' if phase.startswith('p2') else 'P3_PARITY_PASS')
    emit('P23 STATIC CONTRACT PASS')
    return ref


def child(session):
    p2.host_guard()
    session=check_session(session)
    # stdout is reserved for a small IPC reply. All model logs remain visible.
    reply=os.fdopen(os.dup(1),'w',buffering=1)
    os.dup2(2,1)
    import torch
    free,total=torch.cuda.mem_get_info()
    assert free>=12*2**30, 'BLOCKED_NATIVE_VRAM'
    torch.cuda.set_per_process_memory_fraction(min(1.,10*2**30/total),device=0)
    sys.path.insert(0,str(BRIDGE))
    from native_jpeg_transport import prepare
    codes={'encode':p3.encode_code(),'infer':p2.code_for_infer()}
    worker_sha=p2.sha(p2.WORKER)
    cache={}; keys={}; loads={'encode':0,'infer':0}; hits=dict(loads)
    load_time=dict(loads)
    def once(stage, loader, lock):
        key=json.dumps(lock,sort_keys=True)
        if stage not in cache:
            t=time.monotonic(); cache[stage]=loader(lock); torch.cuda.synchronize()
            load_time[stage]+=time.monotonic()-t; keys[stage]=key; loads[stage]+=1
            emit('P23 MODEL LOAD',stage,loads[stage])
        else:
            assert key==keys[stage], 'Runtime lock changed'
            hits[stage]+=1; emit('P23 RESIDENT HIT',stage,hits[stage])
        return cache[stage]
    for line in sys.stdin:
        msg=json.loads(line)
        if msg=={'close':True}:
            emit('P23 CHILD CLOSE',loads,hits)
            reply.write(json.dumps({'closed':True,'loads':loads,'hits':hits})+'\n'); return
        try:
            stage=msg['stage']; assert stage in codes
            path=Path(msg['path']).resolve(); req,image=check_request(path,session)
            assert p2.sha(p2.WORKER)==worker_sha
            assert p2.sha(WORK/'native_probe/runtime_lock.json')==p2.LOCK_SHA
            assert torch.cuda.mem_get_info()[0]>=12*2**30, 'BLOCKED_NATIVE_VRAM'
            os.environ.update(E7=str(E7),WORK=str(WORK),FSC_IMAGES=str(image.parent))
            out=path.parent/('encodings.json' if stage=='encode' else 'result.json')
            assert not out.exists(), 'Refusing to reuse old outputs'
            if stage=='infer':
                assert (path.parent/'p23_encode_profile.json').is_file(), 'Fresh encode required'
                encoded=p2.load(path.parent/'encodings.json')
                assert encoded['request_sha256']==p2.sha(path)
            before=(loads[stage],hits[stage],load_time[stage]); t=time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            argv,syspath=sys.argv[:],sys.path[:]
            ns={'__name__':'__main__','__file__':str(p2.WORKER),'__package__':None,
                '_p3_load':lambda loader,lock:once('encode',loader,lock),
                '_p2_load':lambda loader,lock:once('infer',loader,lock)}
            if stage=='infer': ns['_gpu152_jpeg_path']=str(prepare(path,path.parent))
            try:
                sys.argv=[str(p2.WORKER),stage,str(path)]; sys.path.insert(0,str(E7))
                exec(codes[stage],ns); torch.cuda.synchronize()
                result=p2.load(out); assert result['request_sha256']==p2.sha(path)
                if stage=='encode':
                    assert [r['candidate_id'] for r in result['encodings']]==[r['candidate_id'] for r in req['regions']]
                    assert all(r['mask_tokens'] for r in result['encodings'])
                else:
                    assert ns['budget']==6144
                    placement={k:str(v) for k,v in cache['infer'][0].hf_device_map.items()}
                    assert 'disk' not in placement.values()
                    assert sum(k.startswith('model.language_model.layers.') and v=='0' for k,v in placement.items())==20
                    assert result['origin']=='REAL_CYCLEGRPO_NATIVE_V14B' and result['uses_gt'] is False
                    assert result['status']=='NATIVE_ACTION_COMPLETE' and result['runtime_lock_sha256']==p2.LOCK_SHA
                    assert result['op']==req['op'] and result['generation_attempts']==1
                profile={'stage':stage,'request':str(path),'request_sha256':p2.sha(path),'op':req['op'],
                    'wall_seconds':time.monotonic()-t,'model_loads':loads[stage]-before[0],
                    'resident_hits':hits[stage]-before[1],'model_load_seconds':load_time[stage]-before[2],
                    'combined_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,
                    'combined_peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
                assert profile['combined_peak_reserved_gib']<=10
                assert (profile['model_loads'],profile['resident_hits']) in ((1,0),(0,1))
                p2.write(path.parent/f'p23_{stage}_profile.json',profile)
            finally:
                sys.argv[:]=argv;sys.path[:]=syspath;ns.clear()
            reply.write(json.dumps({'ok':True,'profile':profile})+'\n')
        except BaseException:
            traceback.print_exc(); reply.write(json.dumps({'ok':False})+'\n'); raise


class Engine:
    def __init__(self,session,original,v3,trace):
        self.session=session;self.original=original;self.v3=v3;self.trace=trace
        self.proc=None;self.lock=None
    def ask(self,msg,timeout=900):
        assert self.proc and self.proc.poll() is None
        self.proc.stdin.write((json.dumps(msg)+'\n').encode()); self.proc.stdin.flush()
        assert select.select([self.proc.stdout],[],[],timeout)[0], 'P23 worker timeout'
        raw=self.proc.stdout.readline(); assert raw, 'P23 worker exited'
        return json.loads(raw)
    def start(self):
        if self.proc is not None: return
        p2.gate()
        self.lock=(WORK/'native_smoke.lock').open('a+')
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            self.proc=subprocess.Popen([sys.executable,'-B','-u',str(SELF),'--child',str(self.session)],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,bufsize=0,pass_fds=(self.lock.fileno(),))
        except BaseException:
            self.lock.close();self.lock=None;raise
    def close(self):
        try:
            if self.proc is not None:
                try:
                    if self.proc.poll() is None:
                        ans=self.ask({'close':True},30);assert ans['closed']
                        self.proc.wait(timeout=30)
                finally:
                    if self.proc.poll() is None:
                        self.proc.terminate()
                        try:self.proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:self.proc.kill();self.proc.wait()
                    self.proc.stdin.close();self.proc.stdout.close();self.proc=None
        finally:
            if self.lock is not None:self.lock.close();self.lock=None
    def log(self,obj):
        with self.trace.open('a') as f:
            f.write(json.dumps(obj)+'\n');f.flush();os.fsync(f.fileno())
    def run(self,args,*,check):
        assert check is True
        args=list(args); worker=Path(args[2]).name
        if worker=='live_recovery_worker.py':
            # Recovery retains its original implementation and exclusive lock.
            self.close();self.log({'stage':'recovery','original_worker':True})
            return self.original(args,check=check)
        assert worker=='native_action_worker.py' and len(args)==5
        stage=args[3];assert stage in ('encode','infer')
        path=Path(args[4]).resolve();check_request(path,self.session)
        assert Path(self.v3.prepare_worker(worker)).resolve()==p2.WORKER.resolve(), 'Unexpected native worker'
        self.start();t=time.monotonic()
        ans=self.ask({'stage':stage,'path':str(path)})
        assert ans.get('ok') is True, 'P23 native failure'
        elapsed=time.monotonic()-t
        old=self.v3.old;old.worker_seconds+=elapsed
        old.worker_records.append({'worker':worker,'stage':stage,'wait_seconds':0.,
            'execution_seconds':elapsed,'return_code':0,'fixed_vram_gate':False,'persistent_p23':True})
        self.log(ans['profile']);emit('P23 GPU STAGE COMPLETE',stage,elapsed)
        return subprocess.CompletedProcess(args,0)


def native(session):
    p2.host_guard();session=check_session(session)
    run=Path(os.environ['P23_RUN']).resolve();assert run.parent==ROOT.resolve()
    assert run.is_dir()
    # Match original runner's environment before importing the V4 launcher.
    os.environ.update(E7=str(E7),WORK=str(WORK))
    sys.path.insert(0,str(BRIDGE))
    import ws165_runtime_fix as runner
    assert Path(runner.__file__).resolve()==OLD_RUNNER.resolve()
    import live_low_vram_native_v4_fixed as v4
    v3=v4.v3
    original=v3.direct_run
    engine=Engine(session,original,v3,run/'native_trace.jsonl')
    v3.direct_run=engine.run
    # The original main also binds V4 prepare_worker and the solver backend.
    try:
        sys.argv=[str(OLD_RUNNER),str(session),'native']
        runner.main()
    finally:
        engine.close();v3.direct_run=original
    assert (run/'native_trace.jsonl').is_file(), 'Native adapter not exercised'
    emit('P23 NATIVE SESSION CLOSED')


def action_signature(path):
    req=p2.load(path/'request.json');res=p2.load(path/'result.json')
    return {'op':req['op'],'boxes':[x['box_xyxy'] for x in req['regions']],
        'verdict':res['verdict'],'raw_response':res['raw_response'],
        'output_tokens':res['output_tokens'],'encodings':p2.load(path/'encodings.json')['encodings']}


def report(run,ref,session,wall):
    result=p2.load(session/'final_result.json')
    for key in ('status','full_pipeline_complete','gt_used','image_sha256','query_text','final_unicount_count','route'):
        assert result[key]==ref[key],f'Full result differs: {key}'
    trace=[json.loads(x) for x in (run/'native_trace.jsonl').read_text().splitlines()]
    encoded=[x for x in trace if x['stage']=='encode'];inferred=[x for x in trace if x['stage']=='infer']
    assert len(encoded)==len(inferred)==4, 'Unexpected native action count'
    assert [x['request_sha256'] for x in encoded]==[x['request_sha256'] for x in inferred]
    expected=[]
    for sha in ACTION_REFS:
        matches=[p.parent for p in p2.ACTIONS.glob('action_*/result.json') if p2.load(p).get('request_sha256')==sha]
        assert len(matches)==1, f'Historical reference ambiguous: {sha}'
        expected.append(action_signature(matches[0]))
    actual=[action_signature(Path(x['request']).parent) for x in inferred]
    # Match in order; candidate IDs may be session-scoped, compare actual tokens independently.
    for a,b in zip(actual,expected):
        for key in ('op','boxes','verdict','raw_response','output_tokens'):
            assert a[key]==b[key],f'Action parity mismatch: {key}'
        assert [r['mask_tokens'] for r in a['encodings']]==[r['mask_tokens'] for r in b['encodings']], 'Mask parity mismatch'
    counts={s:sum(x['model_loads'] for x in trace if x['stage']==s) for s in ('encode','infer')}
    hits={s:sum(x['resident_hits'] for x in trace if x['stage']==s) for s in ('encode','infer')}
    assert all(v>=1 for v in hits.values()),'Persistent reuse not exercised'
    out={'status':'P23_LIVE_PARITY_PASS','session':str(session),'image_sha256':IMAGE_SHA,'query':'apples',
        'count':result['final_unicount_count'],'route':result['route'],'wall_seconds':wall,
        'old_stage_wall_seconds':ref.get('stage_wall_seconds'),'new_stage_wall_seconds':result.get('stage_wall_seconds'),
        'old_completed_stage_seconds':ref.get('completed_stage_seconds'),'new_completed_stage_seconds':result.get('completed_stage_seconds'),
        'model_loads':counts,'resident_hits':hits,'native_actions':len(inferred),'recovery_calls':sum(x['stage']=='recovery' for x in trace),
        'combined_peak_reserved_gib':max(x['combined_peak_reserved_gib'] for x in encoded+inferred),
        'historical_control_not_fresh':True,'gt_used':False,'website_modified':False}
    p2.write(run/'summary.json',out);emit(json.dumps(out,indent=2));emit('P23 LIVE PARITY PASS',run)


def live():
    ref=static();ROOT.mkdir(parents=True,exist_ok=True)
    locks=[]
    try:
        for p in (NEW/'locks/website_comparison.lock',NEW/'locks/gpu152_demo.lock'):
            assert p.is_file();f=p.open('a+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);locks.append(f)
        p2.gate()
        run=Path(tempfile.mkdtemp(prefix='run_',dir=ROOT));emit('P23 RUN',run)
        adapter=run/'unicount_v23_live.py';adapter.write_text(transformed_adapter())
        env=os.environ.copy();env['P23_RUN']=str(run)
        # Keep original bridge imports resolvable from the isolated adapter copy.
        env['PYTHONPATH']=str(BRIDGE)+os.pathsep+env.get('PYTHONPATH','')
        cmd=[sys.executable,'-B','-u',str(adapter),'--image',str(IMAGE),'--query','apples']
        t=time.monotonic();session=None
        # Own isolated subprocess group, terminate only it on interruption.
        proc=subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,
            pass_fds=tuple(f.fileno() for f in locks),start_new_session=True)
        try:
            with (run/'pipeline.log').open('x') as log:
                for line in proc.stdout:
                    print(line,end='',flush=True);log.write(line);log.flush()
                    if line.startswith('SESSION: '):session=check_session(line.split(': ',1)[1].strip())
            assert proc.wait()==0,'Original live pipeline failed'
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=30)
                except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            proc.stdout.close()
        assert session is not None
        report(run,ref,session,time.monotonic()-t)
        subprocess.run(['nvidia-smi','-i','0'],check=True)
    finally:
        for f in reversed(locks):f.close()


def interrupted(signum,frame):raise KeyboardInterrupt(f'signal {signum}')

if __name__=='__main__':
    if sys.argv[1:2]==['--child'] and len(sys.argv)==3:child(sys.argv[2])
    elif len(sys.argv)==3 and sys.argv[2]=='native':native(sys.argv[1])
    elif sys.argv[1:]==['--check']:static()
    elif sys.argv[1:]==['--run']:
        signal.signal(signal.SIGHUP,interrupted);signal.signal(signal.SIGTERM,interrupted);live()
    else:raise SystemExit('Use --check or --run')
