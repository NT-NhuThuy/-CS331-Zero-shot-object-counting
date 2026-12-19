#!/usr/bin/env python3
"""Full fresh method benchmark. Each arm independently detects, encodes and verifies.
No GT, no Gradio, no training or newly imposed candidate/answer budgets.
"""
import argparse,collections,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from fqie.policy import sha,load,save,require
from fqie.assets import local_config
ROOT=Path(__file__).resolve().parent
ARMS=('original','shared','prefix','optimized')


def public_case(root,ds,qid):
    base=root/'UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_NATIVE_V2'
    src=base/'inputs'/('mucca_final2_b2' if ds=='mucca' else 'jier_lvis128_v1')/'public.json'
    exp=root/'FQIE/experiments'/('FQIE_FINAL2_MUCCA_V1' if ds=='mucca' else 'FQIE_LVIS128_V1')/'lock.json'
    lock=load(exp);require(sha(src)==lock['public_sha256'],'PUBLIC_MANIFEST_CHANGED')
    rows=load(src); by={r['query_id']:r for r in rows};require(len(by)==len(rows),'DUP_QID')
    if qid=='auto':
        # Fixed cost-stress case from D4's pre-existing four-query roster; no GT access.
        d4=root/'FQIE/research/P5_DECISION_REASONING_V1'/ds/'replay.json'
        require(sha(d4)==load(d4.with_name('replay.seal.json'))['sha256'],'D4_REPLAY_CHANGED')
        x=load(d4);qid=max(x['fresh_roster'],key=lambda q:(x['per_query'][q]['eager']['physical_calls'],q))
    require(qid in by,'UNKNOWN_QID '+qid);row=by[qid]
    require(sha(row['image_path'])==row['image_sha256'],'IMAGE_CHANGED')
    return Path(row['image_path']),row['query'],qid


def call_key(r):return (r['prompt_ids_sha256'],r['max_new_tokens'],r['output_logits'])
def compare(a,b,poola,poolb,toka,tokb,full=False):
    aa=collections.defaultdict(collections.Counter)
    for z in a['generated']:aa[call_key(z)][tuple(z['ids'])]+=1
    missing=[];changed=[]
    for z in b['generated']:
        k=call_key(z);v=tuple(z['ids'])
        if k not in aa:missing.append(k)
        elif aa[k][v]<=0:changed.append(k)
        else:aa[k][v]-=1
    remaining=sum(max(0,n) for c in aa.values() for n in c.values())
    # Compare actual admission and final representative identity, not full lazy traces.
    z={'detector_pool_equal':poola==poolb,'samtok_codes_equal':toka==tokb,'native_admission_equal':a['retained_native']==b['retained_native'],'rescue_admission_equal':a['admitted_rescue']==b['admitted_rescue'],'groups_equal':a['groups']==b['groups'],'instances_equal':a['instances']==b['instances'],'count_equal':a['count']==b['count'],'runtime_equal':a.get('runtime')==b.get('runtime'),'generated_tokens_equal_on_common_calls':not missing and not changed,'new_prompt_count':len(missing),'changed_generation_count':len(changed),'baseline_calls_not_used':remaining}
    if not full:
        base=a.get('raw_evidence',{}); fast=b.get('raw_evidence',{})
        from fqie.evidence import strict_yes
        unary=fast.get('unary_receipts',[]);pairs=fast.get('pair_receipts',[])
        z['acquired_unary_state_equal']=all(strict_yes(base['unary'][r['id']][('semantic','whole')[r['question']]])==strict_yes(r['answer']) for r in unary)
        z['acquired_pair_state_equal']=all(base['pairs']['\x1f'.join(sorted(r['ids']))]['state']==r['answer']['state'] for r in pairs)
    if full:
        z['all_generation_calls_equal']=remaining==0 and len(a['generated'])==len(b['generated'])
        # Logit differences are reported (not assumed bitwise equal); all decoded states must agree.
        def states(x):
            e=x.get('raw_evidence',{});return ({k:v['state'] for k,v in e.get('unary',{}).items()},{k:v['state'] for k,v in e.get('pairs',{}).items()})
        z['all_evidence_states_equal']=states(a)==states(b)
    # Compare raw option logits for acquired pair judgments, and joint rotations when applicable.
    old=a.get('raw_evidence',{});new=b.get('raw_evidence',{});deltas=[]
    def track(x,y):
        if isinstance(x,list) and isinstance(y,list) and len(x)==len(y):
            for u,v in zip(x,y):track(u,v)
        elif type(x) in (int,float) and type(y) in (int,float):deltas.append(abs(x-y))
    if full:
        for k,r in new.get('pairs',{}).items():
            track(old.get('pairs',{}).get(k,{}).get('rotations'),r.get('rotations'))
        for u,v in zip(old.get('joint_evidence',[]),new.get('joint_evidence',[])):
            if u['unit']==v['unit']:
                for r,t in zip(u['verdict']['traces'],v['verdict']['traces']):track(r.get('logits'),t.get('logits'))
    else:
        for r in new.get('pair_receipts',[]):
            k='\x1f'.join(sorted(r['ids']));track(old.get('pairs',{}).get(k,{}).get('rotations'),r['answer'].get('rotations'))
    z['max_abs_option_logit_delta']=max(deltas) if deltas else None
    z['compared_option_logits']=len(deltas)
    z['pass']=all(v for v in z.values() if isinstance(v,bool))
    return z


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path)
    p.add_argument('--dataset',choices=['mucca','lvis'],default='mucca');p.add_argument('--qid',default='auto')
    p.add_argument('--image',type=Path);p.add_argument('--query');p.add_argument('--method',choices=['fqie','jier'],default='fqie')
    p.add_argument('--arms',nargs='+',choices=ARMS,default=['original','optimized']);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();root=a.root.resolve();out=a.output.resolve();require(not out.exists(),'OUTPUT_EXISTS');require(a.arms[0]=='original' and len(set(a.arms))==len(a.arms),'FIRST_ARM_MUST_BE_ORIGINAL_AND_UNIQUE');require(len(a.arms)>=2,'NEED_MATCHED_ARMS')
    if a.image:
        require(bool(a.query and a.query.strip()),'QUERY_REQUIRED');image=a.image.resolve();query=a.query;qid='user_image'
    else:
        require(a.query is None,'QUERY_WITHOUT_IMAGE');image,query,qid=public_case(root,a.dataset,a.qid)
    require(image.is_file() and len(query)<=160 and not any(c in query for c in '\r\n'),'INVALID_IMAGE_OR_QUERY')
    out.mkdir(parents=True,exist_ok=False)
    cfg=a.config.resolve() if a.config else out/'local.json'
    if not a.config:subprocess.run([sys.executable,str(ROOT/'scripts/configure_server.py'),'--root',str(root),'--output',str(cfg)],check=True)
    local=local_config(cfg);imhash=sha(image)
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false')
    dep=root/'UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_RUNTIME_DEPS';require(dep.is_dir(),'MISSING_RUNTIME_DEPS')
    env['PYTHONPATH']=os.pathsep.join([str(dep),str(ROOT),env.get('PYTHONPATH','')]).rstrip(os.pathsep)
    # Detector env stays isolated from verifier-specific runtime deps.
    denv=dict(env);denv['PYTHONPATH']=str(ROOT)
    config={'query_id':qid,'image':str(image),'image_sha256':imhash,'query':query,'method':a.method,'arms':a.arms,'gt_used':False,'source_sha256':{str(f.relative_to(ROOT)):sha(f) for f in sorted(ROOT.rglob('*.py')) if '__pycache__' not in str(f)}}
    save(out/'benchmark_plan.json',config);print('SHARED_BENCHMARK_PLAN',json.dumps({k:v for k,v in config.items() if k!='source_sha256'},ensure_ascii=False),flush=True)
    profiles={};results={};pools={};tokens={};comparisons={}
    for arm in a.arms:
        work=out/arm;work.mkdir();save(work/'job.json',{'local':local,'image':str(image),'image_sha256':imhash,'query':query,'identity_mode':'joint' if a.method=='jier' else 'pairwise','arm':arm,'method':a.method})
        wall={};start=time.monotonic()
        for stage,module,exe,subenv in [('detect','fqie.worker',local['detector_python'],denv),('encode','fqie.fast_worker',local['verifier_python'],env),('verify','fqie.fast_worker',local['verifier_python'],env)]:
            print('SHARED_BENCHMARK_STAGE',arm,stage,flush=True);t=time.monotonic()
            subprocess.run([exe,'-B','-u','-m',module,stage,str(work)],cwd=ROOT,env=subenv,check=True)
            wall[stage]=time.monotonic()-t
        profiles[arm]={'full_pipeline_wall_seconds':time.monotonic()-start,'subprocess_stage_wall_seconds':wall,'encode':load(work/'encode_profile.json'),'verify':load(work/'verify_profile.json')}
        pools[arm]=load(work/'pool.json');tokens[arm]=load(work/'tokens.json');results[arm]=load(work/'result.json')
        print('SHARED_ARM_COMPLETE',arm,json.dumps(profiles[arm],sort_keys=True),flush=True)
        if arm!='original':
            z=compare(results['original'],results[arm],pools['original'],pools[arm],tokens['original'],tokens[arm],full=arm!='optimized' or a.method=='jier')
            comparisons[arm]=z;print('SHARED_PARITY',arm,json.dumps(z,sort_keys=True),flush=True)
    speed={}
    for arm in a.arms[1:]:
        orig=profiles['original']; opt=profiles[arm]
        def ratio(x,y):return x/y if y else None
        speed[arm]={'pipeline_speedup':ratio(orig['full_pipeline_wall_seconds'],opt['full_pipeline_wall_seconds']),'encode_compute_speedup':ratio(orig['encode']['compute'],opt['encode']['compute']),'verify_compute_speedup':ratio(orig['verify']['compute'],opt['verify']['compute']),'decoder_prefill_tokens_saved':orig['verify']['decoder_prefill_tokens']-opt['verify']['decoder_prefill_tokens'],'vlm_calls_saved':orig['verify']['generation']['calls']-opt['verify']['generation']['calls']}
    outdata={'speed':speed,'scope':'FRESH_SINGLE_QUERY_FULL_PIPELINE_COMPARISON_NOT_HELDOUT_ACCURACY','plan_sha256':sha(out/'benchmark_plan.json'),'qid':qid,'method':a.method,'gt_used':False,'profiles':profiles,'parity':comparisons,'all_pass':all(z['pass'] for z in comparisons.values())}
    save(out/'benchmark.json',outdata);save(out/'benchmark.seal.json',{'sha256':sha(out/'benchmark.json')})
    print('SHARED_BENCHMARK_RESULT',json.dumps(outdata,sort_keys=True),flush=True)
    print('SHARED_BENCHMARK_COMPLETE',sha(out/'benchmark.json'),flush=True)
    require(outdata['all_pass'],'OPTIMIZED_METHOD_PARITY_FAILED_DO_NOT_DEPLOY')
if __name__=='__main__':main()
