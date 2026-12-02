#!/usr/bin/env python3
"""Staged, live UNICOUNT V2 candidate. No historical predictions or GT in inference.

Phase A owns detector + Loc Qwen; process exits before Phase B loads CycleGRPO.
Fresh per-session receipts bridge the phases; frozen policy remains unchanged.
"""
import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
E7 = HERE.parent
ROOT = E7.parent.parent
FROZEN = E7 / 'UNICOUNT_V2_FROZEN'
R4E = ROOT / 'outputs/R4E_TARGETED_RECOVERY_20261125_014910_3362292'
R4F = ROOT / 'outputs/R4F_JOINT_RECONCILIATION_20261125_015459_3364512'
ARCHIVE = ROOT / 'outputs/TEAM_ORIGINAL_METHODS_20261125_003351.zip'
POLICY_HASH = '8a4d8e86f7f9f2b5f10b091dbc7596039052584ef9346de3e520e7607a8304f8'
MODEL_HASH = '890e6393d910476e2470d4cd851406e8144569c670a60c124984fc07319ec40d'
CLIP_THR = 0.2184590566  # display reference only; actual threshold read from frozen DEV artifact
for p in (ROOT / 'src', E7, FROZEN, R4E, R4F, ROOT / 'outputs/E3_THUY_STANDALONE/original'):
    sys.path.insert(0, str(p))

def need(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def load(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    p = Path(p)
    data = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with p.open('x', encoding='utf-8') as f:
        f.write(data)

def env_path(name):
    need(bool(os.environ.get(name)), f'Missing environment variable: {name}')
    p = Path(os.environ[name]).resolve()
    need(p.exists(), f'{name} path missing: {p}')
    return p

def check_sources():
    need(sha(FROZEN / 'decision_policy.py') == POLICY_HASH, 'Frozen policy modified')
    manifest = load(HERE / 'e8_source_manifest.json')
    for r in manifest['files']:
        p = ROOT / r['path']
        need(p.is_file() and sha(p) == r['sha256'], f'Original source changed/missing: {p}')
    need(not manifest['missing'], 'Incomplete source manifest')
    return manifest

def joint_assets():
    x = env_path('XAMXI')
    model = x / 'outputs/joint_semantic_counting_v1/joint_v3_p12_locked_transfer_v1/locked_p11_models.joblib'
    lock = load(model.parent / 'lock_manifest.json')
    need(sha(model) == MODEL_HASH == lock['model_sha256'], 'Joint model lock mismatch')
    threshold_path = x / 'outputs/fsc147_presence_v4/clip_baseline_v1/summary.json'
    threshold = float(load(threshold_path)['threshold'])
    need(math.isfinite(threshold) and abs(threshold - CLIP_THR) < 1e-8, 'Unexpected historical CLIP threshold')
    return x, model, lock, threshold, threshold_path

def preflight():
    check_sources()
    for v in ('CONFIG','XAMXI','CLIP_CACHE','WORK','CYCLE'):
        env_path(v)
    need(bool(os.environ.get('QWEN_REVISION')), 'Missing QWEN_REVISION')
    x, model, lock, thr, threshold_path = joint_assets()
    need(ARCHIVE.is_file(), 'Original team archive missing')
    with zipfile.ZipFile(ARCHIVE) as z:
        for name in ('experiment_joint_v3_p11_reliability.py','p14_08b_09_joint_unified.py'):
            raw = z.read('thu_original/scripts/' + name)
            ast.parse(raw)
            if name.startswith('experiment_') and 'p11' in lock.get('source_sha256', {}):
                need(hashlib.sha256(raw).hexdigest() == lock['source_sha256']['p11'], 'Joint P11 source hash mismatch')
        for name in ('loc_shared/notebooks/02_joint_test/V7_Auto_Run_Remaining_944.ipynb','loc_shared/notebooks/04_validation/V7_5_Replication_240.ipynb'):
            need(name in z.namelist(), f'Original notebook missing: {name}')
    for p in (R4E/'recovery_policy.py', R4F/'joint_reconciliation.py', E7/'thu_t08_original_frozen.py', ROOT/'src/countlab/integrations/t10_candidate_bridge.py', ROOT/'src/countlab/method/t03_contract_v1.py', ROOT/'src/countlab/integrations/qwen_unary.py'):
        need(p.is_file(), f'Server dependency missing: {p}')
    from countlab.method.t03_contract_v1 import validate_candidate_pool
    from countlab.integrations.t10_candidate_bridge import project_candidate
    raw = {'candidate_id':'cgd-pseudo3:'+'1'*64,'view_id':'full','box_xyxy':[1.0,1.0,2.0,2.0], 'confidence':0.9,'native_query_index':0,'view_provenance':{'original_size':[10,10],'offset':[0.0,0.0],'raw_box_cxcywh_normalized':[0.15,0.15,0.1,0.1]},'evidence_refs':['preflight:synthetic'],'evidence':{'semantic':'UNKNOWN','whole_instance':'UNKNOWN'}}
    req = {'image_id':'preflight','query_id':'FSCQ_'+'1'*32,'query_text':'object','image_sha256':'2'*64}
    feature_stub = {'detector_protocol_sha256':'3'*64,'per_candidate':{raw['candidate_id']:{'a3_score':0.9,'v4_contribution':1.0}}}
    validate_candidate_pool(make_pool(req,{'count':1,'candidates':[project_candidate(raw)]},feature_stub,'preflight'))
    print('E8.2 LIVE SOURCE PREFLIGHT PASS | CLIP threshold:', thr, flush=True)

class JointStage:
    """Original V202 p14.features/infer + V203 live CLIP gate. No evaluator replay."""
    def __init__(self):
        import joblib
        x, model, lock, self.threshold, threshold_path = joint_assets()
        self.modules = {}
        self.hashes = {'model': sha(model), 'clip_threshold_artifact': sha(threshold_path)}
        with zipfile.ZipFile(ARCHIVE) as z:
            for tag, name in [('p11','experiment_joint_v3_p11_reliability.py'),('p14','p14_08b_09_joint_unified.py')]:
                raw = z.read('thu_original/scripts/' + name)
                digest = hashlib.sha256(raw).hexdigest()
                expected = lock.get('source_sha256', {}).get(tag)
                if expected is not None:
                    need(digest == expected, f'{tag} source mismatch')
                # Same non-main original module initialization as V202.
                ns = {'__name__':name[:-3], '__file__':str(x/'scripts'/name)}
                exec(compile(raw, str(x/'scripts'/name), 'exec'), ns)
                self.modules[tag] = ns
                self.hashes[tag] = digest
        self.models = joblib.load(model)

    def compute(self, features, candidates):
        import numpy as np
        n = len(candidates)
        need(features['same_filter'] is True, 'C1 filter mismatch')
        need(features['v4_status'] == ('PASS' if n else 'EMPTY_GRAPH_NOT_APPLICABLE'), 'C1 V4 status invalid')
        f = features['per_candidate']
        need(set(f) == {c['candidate_id'] for c in candidates}, 'C1 candidate binding mismatch')
        s, a = [], []
        for c in candidates:
            item = f[c['candidate_id']]
            r, v = float(item['v4_contribution']), float(item['a3_score'])
            need(math.isfinite(r) and r >= 0 and math.isfinite(v) and 0 <= v <= 1, 'Invalid C1 values')
            s.append(r); a.append(v)
        p14, p11 = self.modules['p14'], self.modules['p11']
        data = p14['features']([0]*n, s, a, [n], [sum(s)])
        result = p14['infer'](data, self.models, p11['candidate'], p11['apply_reliability'])
        counts = np.asarray(result['Joint_V32']).reshape(-1)
        need(len(counts)==1, 'Original Joint output length mismatch')
        count = float(counts[0])
        flags = np.asarray(result['accepted']).reshape(-1)
        need(len(flags)==1 and flags[0] in (0,1,False,True), 'Invalid original accepted flag')
        need(math.isfinite(count) and count >= 0, 'Invalid Joint count')
        clip = float(features['clip_cosine'])
        need(math.isfinite(clip) and -1 <= clip <= 1, 'Invalid CLIP cosine')
        return {'joint_count':count,'clip_count':count if clip>=self.threshold else 0.0,
                'joint_accepted':bool(flags[0]), 'clip_cosine':clip,'clip_threshold':self.threshold,
                'source_hashes':self.hashes,'gt_used':False}

def loc_v75(stage, image, target, baseline, v7_count, count_callback):
    """Exact V75 trigger and E2B composition; callbacks allow CPU contract tests."""
    if baseline > stage.ns['TRIGGER_BASELINE_MAX']:
        return {'eligible':False,'accepted':False,'standalone_count':baseline,'combined_count':v7_count,
                'live_macro_executed':False,'qwen_logical_calls':0,'gt_used':False}
    boxes = {f'grid{g}':stage.count_tiled(image,target,g,count_callback) for g in (4,8)}
    boxes['grid12'] = stage.count_tiled(image,target,12,count_callback) if len(boxes['grid8'])>=stage.ns['MIN_TILED'] else []
    gate = stage.live_gate(image,target,baseline,boxes)
    need(gate['gt_used'] is False, 'V75 GT flag')
    accepted = gate['rescue_accepted']
    count = gate['v75rep_count']
    need(type(accepted) is bool and type(count) is int and count>=baseline, 'Invalid V75 decision')
    need(accepted or count == baseline, 'V75 rejected but changed count')
    return {'eligible':True,'accepted':accepted,'standalone_count':count,'combined_count':count if accepted else v7_count,
            'live_macro_executed':True,'qwen_logical_calls':gate['qwen_logical_calls'],'gate':gate,'gt_used':False}

def init_detector():
    import torch, inspect
    # Reuse exact successful compatibility/flags initialization, without running the smoke script.
    source = (E7/'smoke_loc_v7_feedback.py').read_text()
    start = source.index('# Preserve original E2A compatibility bridge.')
    end = source.index('original = OriginalV7Provider(root)')
    ns = {'torch':torch, 'inspect':inspect, 'os':os, 'Path':Path, 'load':load, 'time':time}
    exec(compile(source[start:end], 'verified_detector_initialization', 'exec'),ns)
    return ns['detector']

def capture_baseline(detector, path, query, image_id):
    """Capture second-pass hs/raw exactly as C1 live, defer A3/V4/CLIP until needed."""
    engine = detector.engine
    capture, records = {}, []
    original = engine.forward
    def hook_fn(module, inputs):
        capture['hs'] = inputs[0].detach().cpu()
    def forward(caption, exemplars):
        capture.clear()
        raw = original(caption, exemplars)
        hs = capture['hs'].numpy()
        if hs.ndim == 3:
            need(hs.shape[0]==1, 'Detector batch mismatch'); hs=hs[0]
        records.append((hs.copy(),raw))
        return raw
    handle = engine.backend.model.class_embed[-1].register_forward_pre_hook(hook_fn)
    engine.forward = forward
    try:
        cs = detector.infer(path,query,image_id=image_id)
    finally:
        handle.remove(); engine.forward=original
    need(len(records)==2, 'Expected exactly two detector passes')
    return cs, records[1], deepcopy(detector.runs[-1])

def phase_a(session):
    import torch
    from PIL import Image
    from loc_v7_provider import OriginalV7Provider
    from loc_v7_acquisition import LiveV7Acquisition
    from loc_v75_provider import OriginalV75Provider
    from live_v7_adapter import LiveV7Stage
    from countlab.integrations.qwen_unary import QwenRegionUnary
    from countlab.integrations.t10_candidate_bridge import project_candidate
    from c1_live import C1Features
    need(torch.cuda.is_available(), 'CUDA unavailable')
    need(torch.cuda.mem_get_info()[0]/2**30 >= 19, 'Shared GPU: need at least 19 GiB free before phase A')
    started=time.monotonic()
    detector=init_detector()
    need(torch.cuda.mem_get_info()[0]/2**30 >= 10, 'Insufficient free VRAM for Loc Qwen after detector load')
    v7=OriginalV7Provider(ROOT); v7.bind_detector(detector)
    acquisition=LiveV7Acquisition(v7)
    verifier=QwenRegionUnary(revision=os.environ['QWEN_REVISION'])
    acquisition.bind_verifier(verifier)
    v75=OriginalV75Provider(ROOT); v75.bind_verifier(verifier)
    v7stage=LiveV7Stage(v7, acquisition, max_qwen_calls=9)
    c1=joint=None
    setup_seconds=time.monotonic()-started
    for req in load(session/'requests.json'):
        t=time.monotonic(); path=Path(req['image_path']); qid=req['query_id']; query=req['query_text']; image_id=req['image_id']
        need(sha(path)==req['image_sha256'],'Staged image changed')
        raw, (hs, raw2), base_run=capture_baseline(detector,path,query,image_id)
        candidates=[project_candidate(r) for r in raw]
        n=len(candidates)
        base={'count':n,'candidates':candidates,'detector_run':base_run,'gt_used':False}
        row={**req,'baseline_count':n,'candidates':candidates}
        baseline_seconds=time.monotonic()-t; t=time.monotonic()
        loc7=v7stage(row)
        need(loc7['gt_used'] is False,'V7 GT flag')
        tile_calls=tile_forwards=0
        with Image.open(path) as im:
            image=im.convert('RGB')
        with tempfile.TemporaryDirectory(prefix='v75_',dir=session) as td:
            tile_path=Path(td)/'tile.png'
            def count_callback(im,target,exemplar,positive,negative,threshold,other):
                nonlocal tile_calls,tile_forwards
                need(exemplar['image'] is im and exemplar['points']==[] and positive==negative==[] and threshold==v75.ns['COUNTGD_THRESH'] and other is False,'V75 callback contract')
                tile_calls+=1; im.save(tile_path,format='PNG')
                cs=detector.infer(tile_path,target,role='rescue',view_id=f'tile_{tile_calls:06d}',image_id=image_id)
                tile_forwards+=detector.runs[-1]['detector_calls']
                return [c['box_xyxy'] for c in cs],[c['confidence'] for c in cs],None
            v75res=loc_v75(v75,image,query,n,loc7['count'],count_callback)
        loc={'count':v75res['combined_count'],'v7':loc7,'v75':v75res,'tile_calls':tile_calls,'tile_detector_forwards':tile_forwards,'gt_used':False}
        loc_seconds=time.monotonic()-t; t=time.monotonic()
        thu=None
        if loc['count']==n:
            if c1 is None: c1=C1Features(); joint=JointStage()
            features=c1.compute(path,query,raw,hs,raw2)
            features['detector_protocol_sha256']=detector.config['protocol_sha256']
            features['second_stage_raw_sha256']=base_run['second_stage_raw_sha256']
            thu=joint.compute(features,raw); thu['features']=features
        timings={'BASELINE':baseline_seconds,'LOC':loc_seconds,'THU':time.monotonic()-t if thu is not None else 0.0}
        save(session/f'{qid}.phase_a.json',{'request':req,'base':base,'loc':loc,'thu':thu,'stage_seconds':timings,'gt_used':False})
        print('PHASE A COMPLETE',qid,'baseline',n,'loc',loc['count'],'V75 tiles',tile_calls,'THU',thu is not None,flush=True)
    save(session/'phase_a_report.json',{'setup_seconds':setup_seconds,'last_reset_peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'gt_used':False})

def extract_def(path, name, namespace):
    tree=ast.parse(Path(path).read_text())
    nodes=[n for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name==name]
    need(len(nodes)==1,f'Ambiguous source definition {name}')
    module=ast.Module(body=nodes,type_ignores=[]); ast.fix_missing_locations(module)
    exec(compile(module,str(path),'exec'),namespace)
    return namespace[name]

def make_pool(req,base,features,run_id):
    return {'schema':'countlab_candidate_pool_v1','image_id':req['image_id'],'query_id':req['query_id'],'query_text':req['query_text'],
            'baseline_count':base['count'],'baseline':deepcopy(base['candidates']),'rescue':[],'identity_edges':[],
            'metadata':{'image_sha256':req['image_sha256'],'r4b_live_c1':features,'source_group_id':req['image_sha256'],
                        'dataset':'LIVE_INPUT','run_id':run_id,'protocol_sha256':features['detector_protocol_sha256']}}

class NativeSession:
    def __init__(self, session):
        self.session=session; self.backend=None; self.recovery=None; self.startup_seconds=0
    def start(self):
        if self.backend is not None: return
        import e7_integrated_executor as integration
        runs=self.session/'native_jobs'; runs.mkdir()
        ns={'os':os,'sys':sys,'json':json,'time':time,'runpy':None,'hashlib':hashlib,'tempfile':tempfile,'subprocess':subprocess,'Path':Path,'e7':E7,'runs':runs}
        cls=extract_def(E7/'run_e7_full_resident_zero_v2.py','ResidentBackend',ns)
        self.integration=integration
        self.backend=cls()
        try:
            self.recovery=cls('recovery_resident_worker.py','E7_RECOVERY_READY')
        except BaseException:
            self.backend.close(); self.backend=None; raise
        self.startup_seconds=self.backend.startup_seconds+self.recovery.startup_seconds
        self.original_execute=integration.execute_native
        self.original_subprocess=integration.subprocess
        def execute(executor,action,unused):
            return self.original_execute(executor,action,self.backend,test_mode=False)
        def dispatch(args,*,check):
            need(check is True and len(args)==4 and Path(args[2]).name=='live_recovery_worker.py','Unexpected recovery invocation')
            rp=Path(args[3]).resolve()
            need(self.recovery.process.poll() is None,'Recovery worker not running')
            self.recovery.process.stdin.write(json.dumps({'request_path':str(rp)})+'\n'); self.recovery.process.stdin.flush()
            self.recovery.wait_marker('E7_RECOVERY_DONE')
            result=load(rp.parent/'result.json')
            need(result['runtime']=='PERSISTENT_DETECTOR_V3' and result['request_sha256']==sha(rp) and result['gt_used'] is False,'Recovery receipt mismatch')
            return subprocess.CompletedProcess(args,0)
        integration.execute_native=execute
        integration.subprocess=SimpleNamespace(run=dispatch)
    def close(self):
        if self.backend is None: return
        self.integration.execute_native=self.original_execute
        self.integration.subprocess=self.original_subprocess
        try: self.recovery.close()
        finally: self.backend.close()
    def run(self, req, base, loc, thu):
        from countlab.integrations import thu_t11_live_loop as t11
        from countlab.method.t09_delivery_v1 import run_t09_delivery
        from countlab.method.t03_contract_v1 import validate_candidate_pool
        from joint_reconciliation import audit
        from e7_active_policy_full import build_policy
        from e7_risk_recovery import rank_recovery_views
        from e7_integrated_executor import E7IntegratedExecutor
        qid=req['query_id']; n=base['count']; features=thu['features']
        need(sha(req['image_path'])==req['image_sha256'],'Image hash mismatch before native')
        pool=make_pool(req,base,features,self.session.name)
        validate_candidate_pool(pool)
        # Retain E7 query-level V7 routing; do not turn contact-sheet evidence into native unary events.
        ev=loc['v7']['acquisition']['original_evidence']
        v7={'observations':[],'target_evidence':ev['target_evidence'],'count_proposal':loc['v7']['count'],
            'route':loc['v7']['route'],'reason':loc['v7']['reason'],'v75':loc['v75'],'gt_used':False}
        executor=E7IntegratedExecutor(pool,req['image_path'],run_id=f'E8:{self.session.name}:{qid}',max_recovery_views=1)
        context={'v7':v7,'t09':None,'reconciliation':None,'ranking_audit':[],'recovery_count':0}
        ranking=[]
        policy=build_policy(context)
        planner=extract_def(E7/'run_e7_full_integration_zero_v2.py','plan_with_feedback',{
            'deepcopy':deepcopy,'json':json,'run_t09_delivery':run_t09_delivery,'audit':audit,'qid':qid,
            'baseline_runs':[base['detector_run']],'executor':executor,'context':context,
            'rank_recovery_views':rank_recovery_views,'recovery_ranking_audit':ranking,'policy':policy})
        self.start()
        t=time.monotonic(); old=t11.plan_next_action
        try:
            t11.plan_next_action=planner
            result=t11.run_t11_live(executor,max_actions=4,max_pair_actions=1,solver_config=None)
        finally: t11.plan_next_action=old
        need(result['gt_used'] is False and result['actions_attempted']<=4 and executor.recovery_count<=1,'Native budget/GT contract')
        final=audit({'model_detector_runs':[base['detector_run']]+executor.detector_runs,'t11_run':result})
        sy,wy=set(),set()
        for event in result['observed_events']:
            if event.get('verdict')=='YES':
                if event['op']=='REGION_SEMANTIC': sy.add(event['candidate_id'])
                if event['op']=='REGION_WHOLE': wy.add(event['candidate_id'])
        calls=sum(log.get('generation_attempts',0) for log in executor.execution_log if 'native_result' in log)
        return {'count':final['engineering_count_experimental'],'dual_yes':len(sy&wy),'native_calls':calls,
                'strict_decision':result['final_t09_result']['decision'],'strict_count':result['final_t09_result']['count'],
                'recovery_views':executor.recovery_count,'recovery_detector_forwards':sum(log.get('detector_forward_calls',0) for log in executor.execution_log if log.get('status')=='RECOVERY_COMPLETED'),
                't11_run':result,'reconciliation':final,'ranking_audit':context['ranking_audit'],'recovery_ranking_audit':ranking,
                'native_warm_seconds':time.monotonic()-t,'gt_used':False}

def phase_b(session):
    from adaptive_pipeline import run_query
    runtime=NativeSession(session); results=[]
    try:
        for req in load(session/'requests.json'):
            qid=req['query_id']; receipt=load(session/f'{qid}.phase_a.json')
            need(receipt['request']==req and receipt['gt_used'] is False,'Fresh phase A receipt mismatch')
            base,loc,thu=(receipt[k] for k in ('base','loc','thu'))
            native_detail=[]
            def native_provider(request,b,l,u):
                r=runtime.run(request,b,l,u); native_detail.append(r); return r
            def thu_provider(*args):
                need(thu is not None,'Missing live Thu receipt'); return thu
            result=run_query(req,baseline_provider=lambda *_:base,loc_provider=lambda *_:loc,
                             thu_provider=thu_provider,native_provider=native_provider)
            need(result['native_executed']==(loc['count']==base['count']),'Early-exit contract failed')
            result.update(query_id=qid,query_text=req['query_text'],image_sha256=req['image_sha256'],
                          phase_a_stage_seconds=receipt['stage_seconds'],native_detail=native_detail[0] if native_detail else None,
                          loc_qwen_logical_calls=loc['v7']['acquisition']['qwen_calls_reported']+loc['v75']['qwen_logical_calls'],
                          baseline_detector_forwards=base['detector_run']['detector_calls'],loc_feedback_detector_forwards=loc['v7']['detector_forward_calls'],
                          v75_detector_forwards=loc['tile_detector_forwards'],
                          evidence_mode='FRESH_LIVE_SAME_SESSION',benchmark_eligible=False)
            # The orchestrator's BASELINE/LOC/THU timings in phase B are receipt lookup times, not inference.
            result['orchestrator_receipt_seconds']=result.pop('stage_seconds'); result['orchestrator_wall_seconds']=result.pop('wall_seconds')
            save(session/f'{qid}.result.json',result); results.append(result)
            print('LIVE RESULT',qid,'count',result['count'],'route',result['route'],'native calls',result['native_calls'],flush=True)
    finally: runtime.close()
    save(session/'phase_b_report.json',{'queries':len(results),'routes':dict(Counter(r['route'] for r in results)),
         'native_calls':sum(r['native_calls'] for r in results),'loc_qwen_logical_calls':sum(r['loc_qwen_logical_calls'] for r in results),
         'native_startup_seconds':runtime.startup_seconds,'gt_used':False,'independent_benchmark':False})

def make_requests(args,session):
    # Input is only image + target text. Smoke uses historical roster for image identity only.
    items=[]
    if args.smoke:
        roster_path=ROOT/'outputs/E2A_LOC_V7_FSC1301/pilot_inputs.jsonl'
        need(sha(roster_path)=='b40e4c15d669bb9395b70225fb9862a3f8afff2f4874a7db265e19e2aecca7f3','Roster hash mismatch')
        wanted=['FSCQ_9c91a11ba4acbec1f091a2d8b28cb150','FSCQ_693366ddff6b2f70b5b15b0646541a59','FSCQ_10ea39751622dac764cf78f2f724a422']
        data={}
        for line in roster_path.read_text().splitlines():
            r=json.loads(line)
            if r['query_id'] in wanted:
                data[r['query_id']]={k:r[k] for k in ('query_id','image_id','image_path','image_sha256','query_text')}
        need(set(data)==set(wanted),'Smoke roster incomplete')
        for qid in wanted:
            r=data[qid]; r['image_path']=str((env_path('FSC_IMAGES')/r['image_path']).resolve()); items.append(r)
    else:
        need(args.image and args.query,'Use --image and --query, or --smoke')
        p=Path(args.image).resolve(); digest=sha(p); target=args.query.strip(); need(bool(target),'Empty query')
        ident=hashlib.sha256((digest+'\0'+target).encode()).hexdigest()
        items=[{'query_id':'FSCQ_'+ident[:32],'image_id':'live_'+digest[:24],'image_path':str(p),'image_sha256':digest,'query_text':target}]
    inbox=session/'images'; inbox.mkdir()
    for r in items:
        src=Path(r['image_path']); need(sha(src)==r['image_sha256'],'Input image hash mismatch')
        dest=inbox/(r['query_id']+src.suffix)
        shutil.copyfile(src,dest); need(sha(dest)==r['image_sha256'],'Input copy mismatch'); r['image_path']=str(dest)
    save(session/'requests.json',items)
    return inbox

def main():
    p=argparse.ArgumentParser(); p.add_argument('--preflight',action='store_true'); p.add_argument('--smoke',action='store_true'); p.add_argument('--image'); p.add_argument('--query'); p.add_argument('--session'); p.add_argument('--phase',choices=['a','b']); args=p.parse_args()
    need(Path(os.environ.get('ROOT',ROOT)).resolve()==ROOT,'ROOT mismatch'); os.environ['ROOT']=str(ROOT); os.environ['E7']=str(E7)
    if args.phase:
        check_sources(); session=Path(args.session).resolve(); need(session.is_dir(),'Missing session')
        (phase_a if args.phase=='a' else phase_b)(session); return
    preflight()
    if args.preflight: return
    need(args.smoke != bool(args.image or args.query),'Choose --smoke OR --image/--query')
    sessions=HERE/'live_sessions'; sessions.mkdir(exist_ok=True)
    session=Path(tempfile.mkdtemp(prefix='e8_',dir=sessions)).resolve(); inbox=make_requests(args,session)
    env=os.environ.copy(); env['FSC_IMAGES']=str(inbox); env['PYTHONPATH']=os.pathsep.join([str(ROOT/'src'),str(E7),env.get('PYTHONPATH','')]); env['PYTHONUNBUFFERED']='1'
    print('SESSION:',session,flush=True); t=time.monotonic()
    for phase in ('a','b'):
        subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--phase',phase,'--session',str(session)],env=env,check=True)
    report=load(session/'phase_b_report.json'); report.update(status='E8_LIVE_SESSION_COMPLETE',total_session_wall_seconds=time.monotonic()-t,phase_a=load(session/'phase_a_report.json'),policy_sha256=POLICY_HASH)
    save(session/'session_report.json',report); print(json.dumps(report,indent=2),flush=True); print('E8 LIVE SESSION COMPLETE:',session,flush=True)

if __name__=='__main__': main()
