#!/usr/bin/env python3
"""Resume failed V1 smoke with fresh verifier only; use completed input files from completed original.
No detector/encoder rerun, no ground truth, no stored VLM answer reuse. Separate output.
"""
import argparse,json,os,time,sys,hashlib
from pathlib import Path
from fqie.policy import load,save,sha,require
from fqie.assets import local_config
from benchmark import compare
from fqie.residency import Resident
from fqie.fast_worker import run

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--arms',nargs='+',choices=['original','shared','prefix','optimized'],default=['shared','prefix','optimized']);a=p.parse_args()
    src=a.source_run.resolve();out=a.output.resolve();require(not out.exists(),'OUTPUT_EXISTS');require(len(a.arms)==len(set(a.arms)),'DUP_ARM')
    plan=load(src/'benchmark_plan.json');base=src/'original';job=load(base/'job.json');pool=load(base/'pool.json');tokens=load(base/'tokens.json');ref=load(base/'result.json');require(job['arm']=='original' and job['image_sha256']==plan['image_sha256'] and job['query']==plan['query'] and job['method']==plan['method'],'SOURCE_PLAN_MISMATCH');require(sha(job['image'])==job['image_sha256'],'IMAGE_CHANGED')
    require(job['local']==local_config(src/'local.json'),'SOURCE_CONFIG_MISMATCH')
    # Shared arm already passed in server log; independently check saved outputs too.
    shared=src/'shared';z=compare(ref,load(shared/'result.json'),pool,load(shared/'pool.json'),tokens,load(shared/'tokens.json'),full=True);require(z['pass'],'SAVED_SHARED_PARITY_FAILED')
    out.mkdir(parents=True);save(out/'plan.json',{'scope':'FIXED_POOL_FRESH_VERIFIER_RESUME','source_run':str(src),'source_file_hashes':{str(f.relative_to(src)):sha(f) for f in [src/'benchmark_plan.json',src/'local.json',base/'job.json',base/'pool.json',base/'tokens.json',base/'result.json',shared/'result.json']},'arms':a.arms,'gt_used':False,'source_sha256':{str(f.relative_to(Path(__file__).resolve().parent)):sha(f) for f in Path(__file__).resolve().parent.rglob('*.py')}})
    resident=Resident();profiles={};parity={}
    for arm in a.arms:
        work=out/arm;work.mkdir();save(work/'job.json',{**job,'arm':arm});save(work/'pool.json',pool);save(work/'tokens.json',tokens)
        print('V2_RESUME_STAGE',arm,flush=True);t=time.monotonic();run('verify',work,resident=resident)
        prof=load(work/'verify_profile.json');profiles[arm]={**prof,'request_wall':time.monotonic()-t}
        z=compare(ref,load(work/'result.json'),pool,pool,tokens,tokens,full=arm!='optimized' or job['method']=='jier');parity[arm]=z
        print('V2_RESUME_PARITY',arm,json.dumps(z,sort_keys=True),flush=True);require(z['pass'],'V2_RESUME_PARITY_FAILED '+arm)
    report={'profiles':profiles,'parity':parity,'scope':'FIXED_POOL_FRESH_VERIFIER_RESUME_NOT_END_TO_END','gt_used':False,'plan_sha256':sha(out/'plan.json')};save(out/'evaluation.json',report);print('V2_RESUME_RESULT',json.dumps(report,sort_keys=True),flush=True);print('V2_RESUME_COMPLETE',sha(out/'evaluation.json'),flush=True)
if __name__=='__main__':main()
