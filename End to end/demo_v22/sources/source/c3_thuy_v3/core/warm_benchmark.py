#!/usr/bin/env python3
"""Actual persistent end-to-end benchmark, all candidates and original prompts. No Gradio.
Separate worker processes keep weights resident concurrently; explicitly fails if GPU cannot fit.
Cold startup reported separately. Every request reruns detection, encoding and verification.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from fqie.policy import load,save,sha,require
from fqie.assets import local_config
from benchmark import public_case,compare
ROOT=Path(__file__).resolve().parent
class Worker:
    def __init__(self,stage,exe,env):
        self.stage=stage;self.proc=subprocess.Popen([exe,'-B','-u','-m','fqie.resident_worker',stage],cwd=ROOT,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=None,text=True,bufsize=1)
    def call(self,work):
        t=time.monotonic();self.proc.stdin.write(json.dumps({'work':str(work)})+'\n');self.proc.stdin.flush()
        for line in self.proc.stdout:
            if line.startswith('RESIDENT_REPLY '):
                z=json.loads(line[len('RESIDENT_REPLY '):]);require(z['stage']==self.stage and z['work']==str(work),'WORKER_REPLY_MISMATCH');return {**z,'parent_wall_seconds':time.monotonic()-t}
            print(line,end='',flush=True)
        raise RuntimeError(f'RESIDENT_WORKER_FAILED {self.stage} exit={self.proc.wait()} (check GPU memory and preceding traceback)')
    def close(self):
        if self.proc.poll() is None:
            try:self.proc.stdin.write('{"stop":true}\n');self.proc.stdin.flush();self.proc.wait(timeout=15)
            except (OSError,subprocess.TimeoutExpired):self.proc.kill();self.proc.wait()
        self.proc.stdin.close();self.proc.stdout.close()

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--dataset',choices=['mucca','lvis'],default='mucca');p.add_argument('--qids',nargs='+',default=['mucca_00449','auto']);p.add_argument('--method',choices=['fqie','jier'],default='fqie');p.add_argument('--image',type=Path);p.add_argument('--query');p.add_argument('--repeats',type=int,default=1);p.add_argument('--optimized-arm',choices=['optimized','batched'],default='optimized');p.add_argument('--batch-size',type=int,default=8);a=p.parse_args();require(a.batch_size>=1,'INVALID_BATCH_SIZE');require(a.optimized_arm!='batched' or a.method=='fqie','BATCHED_FQIE_ONLY');os.environ['FQIE_BATCH_SIZE']=str(a.batch_size)
    root=a.root.resolve();out=a.output.resolve();require(not out.exists(),'OUTPUT_EXISTS');require(a.repeats>=1,'INVALID_REPEATS')
    if a.image:
        require(bool(a.query and a.query.strip()),'QUERY_REQUIRED');cases=[(a.image.resolve(),a.query,'user_image')]
    else:
        require(a.query is None,'QUERY_WITHOUT_IMAGE');cases=[public_case(root,a.dataset,q) for q in a.qids]
    for im,q,qid in cases:require(im.is_file() and len(q)<=160 and not any(c in q for c in '\r\n'),'INVALID_IMAGE_OR_QUERY')
    out.mkdir(parents=True);cfg=out/'local.json';subprocess.run([sys.executable,str(ROOT/'scripts/configure_server.py'),'--root',str(root),'--output',str(cfg)],check=True);local=local_config(cfg)
    dep=root/'UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_RUNTIME_DEPS';require(dep.is_dir(),'MISSING_RUNTIME_DEPS');env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false');env['PYTHONPATH']=os.pathsep.join([str(dep),str(ROOT)]);denv=dict(env,PYTHONPATH=str(ROOT))
    save(out/'plan.json',{'scope':'PERSISTENT_FULL_PIPELINE_MATCHED','cases':[{'image':str(im),'image_sha256':sha(im),'query':q,'qid':qid} for im,q,qid in cases],'method':a.method,'optimized_arm':a.optimized_arm,'batch_size':a.batch_size,'repeats':a.repeats,'gt_used':False,'source_sha256':{str(f.relative_to(ROOT)):sha(f) for f in ROOT.rglob('*.py')}})
    workers={};records=[];parity=[]
    try:
        for stage,exe,e in [('detect',local['detector_python'],denv),('encode',local['verifier_python'],env),('verify',local['verifier_python'],env)]:workers[stage]=Worker(stage,exe,e)
        def request(im,q,qid,arm,name):
            work=out/name;work.mkdir();save(work/'job.json',{'local':local,'image':str(im),'image_sha256':sha(im),'query':q,'identity_mode':'joint' if a.method=='jier' else 'pairwise','method':a.method,'arm':arm});t=time.monotonic();st={}
            for stage,w in workers.items():st[stage]=w.call(work)
            rec={'name':name,'qid':qid,'arm':arm,'wall_seconds':time.monotonic()-t,'stages':st,'encode':load(work/'encode_profile.json'),'verify':load(work/'verify_profile.json')};save(work/'request_profile.json',rec);print('WARM_REQUEST',json.dumps(rec,sort_keys=True),flush=True);return work,rec
        # Explicit startup measurement; discarded only from warm latency, not hidden.
        cold,coldrec=request(*cases[0],'original','cold_start');require(coldrec['encode']['candidates']>0,'WARMUP_CASE_HAS_NO_CANDIDATES_CHOOSE_ANOTHER_FIRST_CASE')
        for rep in range(a.repeats):
            for i,(im,q,qid) in enumerate(cases):
                pair={};order=('original',a.optimized_arm) if (rep+i)%2==0 else (a.optimized_arm,'original')
                for arm in order:
                    w,r=request(im,q,qid,arm,f'r{rep:02d}_q{i:02d}_{arm}');pair[arm]=w;records.append(r)
                x=pair['original'];y=pair[a.optimized_arm];z=compare(load(x/'result.json'),load(y/'result.json'),load(x/'pool.json'),load(y/'pool.json'),load(x/'tokens.json'),load(y/'tokens.json'),full=a.method=='jier');parity.append({'qid':qid,'repeat':rep,**z});print('WARM_PARITY',json.dumps(parity[-1],sort_keys=True),flush=True);require(z['pass'],'WARM_PARITY_FAILED_DO_NOT_DEPLOY')
        from statistics import median
        summary={arm:{'n':len([r for r in records if r['arm']==arm]),'sum_wall_seconds':sum(r['wall_seconds'] for r in records if r['arm']==arm),'median_wall_seconds':median(r['wall_seconds'] for r in records if r['arm']==arm)} for arm in ('original',a.optimized_arm)}
        report={'scope':'PERSISTENT_FULL_PIPELINE_MATCHED_SMALL_BENCHMARK','cold_start':coldrec,'warm_records':records,'summary':summary,'parity':parity,'gt_used':False,'plan_sha256':sha(out/'plan.json')};save(out/'evaluation.json',report);print('WARM_RESULT',json.dumps({'summary':summary,'cold_start_seconds':coldrec['wall_seconds'],'parity_pass':len(parity)},sort_keys=True),flush=True);print('WARM_COMPLETE',sha(out/'evaluation.json'),flush=True)
    finally:
        for w in workers.values():w.close()
if __name__=='__main__':main()
