#!/usr/bin/env python3
"""Fresh serial vs batched verifier on the locked V2 warm benchmark inputs.
No detector/SAMTok rerun, no cached answers for inference, no GT. Both arms
are tested against the original and each other; report actual native generate
invocations and sequence count separately. No claim of end-to-end speedup.
"""
import argparse,json,os,time
from pathlib import Path
from fqie.policy import load,save,sha,require
from fqie.residency import Resident
from fqie.fast_worker import run
from benchmark import compare,call_key
from collections import Counter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--qid',default='mucca_00194');p.add_argument('--batch-size',type=int,default=8);p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args();src=a.source_run.resolve();out=a.output.resolve()
    require(a.batch_size>=1 and a.repeats>=1,'INVALID_BATCH_OR_REPEAT');require(not out.exists(),'OUTPUT_EXISTS')
    evaluation=load(src/'evaluation.json');require(evaluation['scope']=='PERSISTENT_FULL_PIPELINE_MATCHED_SMALL_BENCHMARK' and not evaluation['gt_used'],'INVALID_SOURCE_SCOPE')
    require(evaluation['plan_sha256']==sha(src/'plan.json'),'SOURCE_PLAN_CHANGED')
    rows=[r for r in evaluation['warm_records'] if r['qid']==a.qid and r['arm']=='original'];require(len(rows)>=1,'QID_NOT_FOUND')
    require(any(r['qid']==a.qid and r['pass'] for r in evaluation['parity']),'NO_SOURCE_PARITY')
    base=src/rows[0]['name'];job=load(base/'job.json');pool=load(base/'pool.json');tokens=load(base/'tokens.json');orig=load(base/'result.json')
    require(bool(tokens),'CHOOSE_NONEMPTY_VERIFIER_CASE');require(job['method']=='fqie' and job['arm']=='original' and sha(job['image'])==job['image_sha256'],'SOURCE_INPUT_MISMATCH')
    os.environ['FQIE_BATCH_SIZE']=str(a.batch_size)
    out.mkdir(parents=True)
    save(out/'plan.json',{'scope':'FIXED_POOL_FRESH_BATCH_MATCHED','gt_used':False,'qid':a.qid,'batch_size':a.batch_size,'repeats':a.repeats,'source_run':str(src),'source_hashes':{str(f.relative_to(src)):sha(f) for f in [src/'evaluation.json',src/'plan.json',base/'job.json',base/'pool.json',base/'tokens.json',base/'result.json']},'code_sha256':{str(f.relative_to(Path(__file__).resolve().parent)):sha(f) for f in Path(__file__).resolve().parent.rglob('*.py')}})
    resident=Resident();records=[];parity=[]
    def request(arm,name):
        work=out/name;work.mkdir();save(work/'job.json',{**job,'arm':arm});save(work/'pool.json',pool);save(work/'tokens.json',tokens)
        t=time.monotonic();run('verify',work,resident=resident);wall=time.monotonic()-t
        z=load(work/'result.json');prof=load(work/'verify_profile.json');v=compare(orig,z,pool,pool,tokens,tokens,full=False)
        print('BATCH_PARITY',json.dumps({'arm':arm,'name':name,**v},sort_keys=True),flush=True);require(v['pass'],'ORIGINAL_PARITY_FAILED')
        rec={'arm':arm,'name':name,'request_wall_seconds':wall,**prof};print('BATCH_REQUEST',json.dumps(rec,sort_keys=True),flush=True);return z,rec
    # Explicit cold warmup; excluded from warm timing but retained in report.
    _,cold=request('optimized','cold_start')
    for rep in range(a.repeats):
        result={}
        for arm in (('optimized','batched') if rep%2==0 else ('batched','optimized')):
            z,r=request(arm,f'r{rep:02d}_{arm}');records.append(r);result[arm]=z
        x,y=result['optimized'],result['batched']
        # Same exact D4 query multiset and generated tokens, not just subset parity.
        def generated(z):return Counter((call_key(r),tuple(r['ids'])) for r in z['generated'])
        pair={'repeat':rep,'same_prompt_and_answer_multiset':generated(x)==generated(y),'groups_equal':x['groups']==y['groups'],'instances_equal':x['instances']==y['instances'],'unary_decisions_equal':x['raw_evidence']['controller']['unary']==y['raw_evidence']['controller']['unary'],'pair_decisions_equal':x['raw_evidence']['controller']['pairs']==y['raw_evidence']['controller']['pairs']}
        pair['pass']=all(v for v in pair.values() if isinstance(v,bool));parity.append(pair);print('BATCH_MATCHED_PARITY',json.dumps(pair),flush=True);require(pair['pass'],'SERIAL_BATCH_PARITY_FAILED')
    from statistics import median
    summary={}
    for arm in ('optimized','batched'):
        r=[z for z in records if z['arm']==arm];summary[arm]={'n':len(r),'median_wall_seconds':median(z['request_wall_seconds'] for z in r),'median_compute_seconds':median(z['compute'] for z in r),'sequence_counts':[z['generation']['calls'] for z in r],'generate_invocations':[z['generation']['generate_invocations'] for z in r],'batch_sizes':[z['generation']['batch_sizes'] for z in r],'peak_reserved_gib':max(z['peak_reserved_gib'] for z in r)}
    result={'scope':'FIXED_POOL_FRESH_BATCH_MATCHED_NOT_END_TO_END','cold_start':cold,'records':records,'parity':parity,'summary':summary,'gt_used':False,'plan_sha256':sha(out/'plan.json')};save(out/'evaluation.json',result)
    print('BATCH_RESULT',json.dumps(summary,sort_keys=True),flush=True);print('BATCH_COMPLETE',sha(out/'evaluation.json'),flush=True)
if __name__=='__main__':main()
