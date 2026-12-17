#!/usr/bin/env python3
"""V3 fresh encode + verifier on locked historical detector pools; separate GT evaluation."""
import argparse, hashlib, json, math, os, subprocess, sys, tempfile, time
from pathlib import Path
from collections import Counter
from statistics import median

HERE=Path(__file__).resolve().parent
LOCKS={'lvis':'761bde55ea44f1fd1b4d9a45adcf4f615f4a792579c57d12827f3159590c6f5b','mucca':'fdadccf096f347c58ddec87ab68d4a33822feffb801b92556d951d71acefc2f2'}
V3_SUM='3891bf3a894fa598bce3ecd8814b505eb19ed4c5c4037372677d4d98cf2ecf12'
D1_SHA='2d6f7517fc9f388fd622fac637838e2c8c361d5da7222b5aae503070057be97c'

def require(x,msg):
    if not x: raise RuntimeError(msg)
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);raw=dump(x).encode()
    if p.exists():require(p.read_bytes()==raw,'REFUSE_OVERWRITE '+str(p));return
    fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.pending-')
    try:
        with os.fdopen(fd,'wb') as f:f.write(raw);f.flush();os.fsync(f.fileno())
        os.link(tmp,p)
    finally:os.unlink(tmp)

def metrics(rows):
    require(bool(rows),'EMPTY_METRICS')
    n=len(rows);ae=sum(abs(r['count']-r['gt']) for r in rows);tp=sum(r['tp'] for r in rows);fp=sum(r['count']-r['tp'] for r in rows);fn=sum(r['gt']-r['tp'] for r in rows)
    absent=[r for r in rows if r['gt']==0];present=[r for r in rows if r['gt']>0]
    return {'n':n,'mae':ae/n,'rmse':math.sqrt(sum((r['count']-r['gt'])**2 for r in rows)/n),'exact':sum(r['count']==r['gt'] for r in rows)/n,'bias':sum(r['count']-r['gt'] for r in rows)/n,'count':sum(r['count'] for r in rows),'gt_count':sum(r['gt'] for r in rows),'tp':tp,'fp':fp,'fn':fn,'ie':fp+fn,'f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,'absent_n':len(absent),'absent_fpr':sum(r['count']>0 for r in absent)/len(absent) if absent else None,'absent_mae':sum(r['count'] for r in absent)/len(absent) if absent else None,'present_falsezero':sum(r['count']==0 for r in present)/len(present) if present else None}

def context(root,ds):
    v3=root.parent/'FQIE_SHARED_REASONING_V3';d1=root.parent/'P5_ACTION_AUDIT_V1'
    require(sha(v3/'SHA256SUMS')==V3_SUM,'V3_MANIFEST_CHANGED')
    for line in (v3/'SHA256SUMS').read_text().splitlines():
        h,p=line.split(maxsplit=1);require(sha(v3/p)==h,'V3_SOURCE_CHANGED '+p)
    require(sha(d1/'audit.py')==D1_SHA,'D1_CHANGED')
    sys.path[:0]=[str(v3),str(d1),str(root/'methods')]
    import audit
    from fqie.evidence import plan_candidates
    from fqie.policy import pool_validate
    mu,lock,rows,pool,plans=audit.get_context(ds)
    replay=root/'research/P5_DECISION_REASONING_V1'/ds/'replay.json'
    require(sha(replay)==LOCKS[ds],'D4_REPLAY_CHANGED')
    r=read(replay);require(r['gt_used'] is False and r['exact_prediction_and_group_parity']==len(rows),'D4_PARITY_MISSING')
    locks={name:sha(mu.OUT/name) for name in ('lock.json','encode.seal.json','verify.seal.json','predict.seal.json')}
    for k,h in locks.items():require(r['locks'][k]==h,'HISTORICAL_LOCK_CHANGED '+k)
    require(r['locks']['method.py']==sha(mu.method.__file__),'HISTORICAL_METHOD_CHANGED')
    require(set(r['per_query'])=={x['query_id'] for x in rows},'COHORT_CHANGED')
    for x in rows:
        q=x['query_id'];cs=pool[q]['candidates'];pool_validate(cs);p=plan_candidates(cs)
        for k in ('unary','pairs','encode'):require(p[k]==plans[q][k],'PLAN_PARITY '+q+' '+k)
        require(set(mu.get('encode',q)['tokens'])==set(p['encode']),'HISTORICAL_TOKEN_COVERAGE '+q)
        require(sha(x['image_path'])==x['image_sha256'],'IMAGE_CHANGED '+q)
    return v3,mu,lock,rows,pool,plans,locks,r

def receipt(path,plan_hash,q):
    r=read(path/'receipt.json');require(r['plan_sha256']==plan_hash and r['qid']==q,'RECEIPT_BINDING '+q)
    for f,h in r['files'].items():require(sha(path/f)==h,'RECEIPT_CHANGED '+q+' '+f)
    return r

def plan_for(ds,rows,locks,batch_size):
    return {'scope':'LOCKED_DETECTOR_POOL_FRESH_SHARED_ENCODING_AND_BATCH_VERIFIER','dataset':ds,'gt_used':False,'batch_size':batch_size,'qids':[r['query_id'] for r in rows],'images':{r['query_id']:r['image_sha256'] for r in rows},'historical_locks':locks,'d4_sha256':LOCKS[ds],'v3_manifest_sha256':V3_SUM,'driver_sha256':sha(__file__)}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','run','eval']);p.add_argument('dataset',choices=LOCKS);p.add_argument('--root',type=Path,required=True);p.add_argument('--batch-size',type=int,default=8);p.add_argument('--limit',type=int,default=0);a=p.parse_args()
    root=a.root.resolve();require(Path.cwd().resolve()==root,'RUN_FROM_FQIE_ROOT');require(a.batch_size>=1 and a.limit>=0,'BAD_ARGUMENT')
    v3,mu,lock,rows,pool,plans,locks,replay=context(root,a.dataset)
    out=root/'research/FQIE_V3_COHORT_EVAL'/a.dataset;out.mkdir(parents=True,exist_ok=True)
    plan=plan_for(a.dataset,rows,locks,a.batch_size);pp=out/'plan.json'
    if a.stage=='prepare':
        save(pp,plan);cfg=out/'local.json'
        if not cfg.exists():subprocess.run([sys.executable,str(v3/'scripts/configure_server.py'),'--root',str(root.parent),'--output',str(cfg)],check=True)
        save(out/'plan.seal.json',{'plan':sha(pp),'config':sha(cfg)})
        print('V3_COHORT_PREPARE',a.dataset,len(rows),'planned_sequences',sum(x['lazy']['physical_calls'] for x in replay['per_query'].values()),sha(pp),flush=True);return
    ph=sha(pp);require(read(pp)==plan and read(out/'plan.seal.json')=={'plan':ph,'config':sha(out/'local.json')},'PLAN_OR_CONFIG_CHANGED')
    from fqie.assets import local_config
    local=local_config(out/'local.json');records=out/'records';records.mkdir(exist_ok=True)
    done={q:receipt(records/q,ph,q) for q in plan['qids'] if (records/q).exists()}
    if a.stage=='run':
        os.environ['FQIE_BATCH_SIZE']=str(a.batch_size)
        from fqie.residency import Resident
        from fqie.fast_worker import run
        enc,ver=Resident(),Resident();pending=[r for r in rows if r['query_id'] not in done]
        for r in (pending[:a.limit] if a.limit else pending):
            q=r['query_id'];cs=pool[q]['candidates'];old=mu.get('predict',q);oldt=mu.get('encode',q)['tokens'];oldv=mu.get('verify',q)
            attempts=out/'attempts';attempts.mkdir(exist_ok=True);work=Path(tempfile.mkdtemp(prefix=q+'_',dir=attempts))
            save(work/'job.json',{'local':local,'image':r['image_path'],'image_sha256':r['image_sha256'],'query':r['query'],'method':'fqie','arm':'batched','identity_mode':'pairwise'});save(work/'pool.json',cs)
            t=time.monotonic();run('encode',work,resident=enc);run('verify',work,resident=ver);wall=time.monotonic()-t
            z=read(work/'result.json');tokens=read(work/'tokens.json');raw=z['raw_evidence'];controller=raw.get('controller',{})
            require(z['count']==len(z['instances']),'COUNT_INVALID '+q)
            # Diagnostics are after fresh inference; never use historical answers to decide.
            from fqie.evidence import strict_yes
            flags={'tokens_equal':tokens==oldt,'instances_equal':z['instances']==old['arms']['F3_consolidated'],'groups_equal':z['groups']==old['trace']['identity_groups'],'count_equal':z['count']==len(old['arms']['F3_consolidated']),'admission_equal':z['retained_native']==[c['id'] for c in old['arms']['F1_unary']] and z['admitted_rescue']==[c['id'] for c in old['arms']['F2_admission'] if c['role']=='rescue'],'acquired_unary_equal':all(strict_yes(x['answer'])==mu.run.strict_yes(oldv['unary'][x['id']][('semantic','whole')[x['question']]]) for x in raw.get('unary_receipts',[])),'acquired_pair_equal':all(x['answer']['state']==oldv['pairs']['\x1f'.join(sorted(x['ids']))]['state'] for x in raw.get('pair_receipts',[]))}
            files={f:sha(work/f) for f in ('job.json','pool.json','tokens.json','result.json','encode_profile.json','verify_profile.json')}
            rec={'qid':q,'plan_sha256':ph,'flags':flags,'files':files,'wall_seconds':wall,'historical_calls':oldv['calls'],'fresh_calls':z['generation']['calls'],'expected_lazy_calls':replay['per_query'][q]['lazy']['physical_calls'],'generate_invocations':z['generation']['generate_invocations'],'count':z['count']}
            save(work/'receipt.json',rec);os.rename(work,records/q);done[q]=rec
            print('V3_COHORT_CASE',q,len(done),len(rows),'PARITY',all(flags.values()),'CALLS',rec['historical_calls'],rec['fresh_calls'],'WALL',round(wall,3),flush=True)
        print('V3_COHORT_PROGRESS',len(done),len(rows),flush=True)
        if len(done)==len(rows):
            save(out/'predictions.seal.json',{'plan_sha256':ph,'receipts':{q:sha(records/q/'receipt.json') for q in plan['qids']},'gt_used':False});print('V3_COHORT_SEALED',sha(out/'predictions.seal.json'),flush=True)
        return
    require(len(done)==len(rows),'INCOMPLETE_COHORT');seal=read(out/'predictions.seal.json');require(seal=={'plan_sha256':ph,'receipts':{q:sha(records/q/'receipt.json') for q in plan['qids']},'gt_used':False},'PREDICTION_SEAL_CHANGED')
    gtpath=mu.INPUT/'gt.json';require(sha(gtpath)==lock['gt_sha256'],'GT_CHANGED');gt=read(gtpath);require(set(gt)==set(done),'GT_COVERAGE')
    kind='points' if a.dataset=='mucca' else 'boxes';scores={}
    for th in ([.5] if kind=='points' else [.5,.75]):
        ar={'P3':[],'V3':[]};per={}
        for q in plan['qids']:
            g=gt[q];require(len(g[kind])==g['count'],'GT_COUNT_MISMATCH '+q);z=read(records/q/'result.json');old=mu.get('predict',q)['arms']['F3_consolidated'];pair={}
            for name,inst in [('P3',old),('V3',z['instances'])]:
                tp=mu.core.match_count(inst,g[kind],kind,th);v={'gt':g['count'],'count':len(inst),'tp':tp};ar[name].append(v);pair[name]=v
            per[q]=pair
        scores['point' if kind=='points' else str(int(100*th))]={'metrics':{k:metrics(v) for k,v in ar.items()},'per_query':per}
    flags=Counter(k for r in done.values() for k,v in r['flags'].items() if v);n=len(done)
    report={'scope':'EXPOSED_FIXED_DETECTOR_POOL_FRESH_SHARED_ENCODER_AND_VERIFIER_QUALITY_NOT_END_TO_END_LATENCY','dataset':a.dataset,'n':n,'plan_sha256':ph,'predictions_sha256':sha(out/'predictions.seal.json'),'gt_used_only_in_eval':True,'parity_counts':dict(flags),'all_flags_equal':sum(all(r['flags'].values()) for r in done.values()),'nonparity_qids':[q for q,r in done.items() if not all(r['flags'].values())],'cost':{'historical_calls':sum(r['historical_calls'] for r in done.values()),'fresh_calls':sum(r['fresh_calls'] for r in done.values()),'expected_lazy_calls':sum(r['expected_lazy_calls'] for r in done.values()),'generate_invocations':sum(r['generate_invocations'] for r in done.values()),'encode_verify_wall_seconds_including_startup':sum(r['wall_seconds'] for r in done.values())},'scores':scores}
    save(out/'evaluation.json',report);print('V3_COHORT_RESULT',dump({**report,'scores':{k:v['metrics'] for k,v in scores.items()}}),flush=True);print('V3_COHORT_COMPLETE',sha(out/'evaluation.json'),flush=True)
if __name__=='__main__':main()
