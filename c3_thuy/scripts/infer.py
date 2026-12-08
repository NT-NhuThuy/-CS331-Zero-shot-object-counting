#!/usr/bin/env python3
"""Run one GT-blind FQIE / JIER deployment candidate query; output instances with trace."""
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fqie.assets import local_config
from fqie.policy import sha, save, load

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--config',type=Path,required=True);p.add_argument('--image',type=Path);p.add_argument('--query');p.add_argument('--output',type=Path);p.add_argument('--method',choices=['fqie','jier'],default='fqie');p.add_argument('--preflight',action='store_true');p.add_argument('--keep-workdir',type=Path,help='optional new directory for raw evidence and stage files');a=p.parse_args()
    local=local_config(a.config)
    for k in ('detector_python','verifier_python'):
        if not Path(local[k]).is_file():p.error('missing interpreter '+k)
    if not a.preflight:
        if a.image is None or a.output is None or not a.query or not a.query.strip() or len(a.query)>160 or any(c in a.query for c in '\r\n'):p.error('provide --image, --query (1–160 characters, no line breaks), --output')
        if not a.image.is_file():p.error('image not found')
        if a.output.exists():p.error('output already exists; refusing overwrite')
    def execute(work):
        save(work/'job.json',{'local':local,'image':str(a.image.resolve()) if a.image else None,'image_sha256':sha(a.image) if a.image else None,'query':a.query,'identity_mode':'joint' if a.method=='jier' else 'pairwise'})
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        timings={}
        def stage(s,py):
            stage_env=dict(env)
            if s in ('check-verifier','encode','verify') and env.get('FQIE_VERIFIER_PYTHONPATH'):
                stage_env['PYTHONPATH']=os.pathsep.join(filter(None,[env['FQIE_VERIFIER_PYTHONPATH'],env.get('PYTHONPATH')]))
            print('FQIE_STAGE',s,flush=True); start=time.monotonic(); subprocess.run([py,'-B','-m','fqie.worker',s,str(work)],cwd=ROOT,env=stage_env,check=True); timings[s]=time.monotonic()-start
        if a.preflight:
            stage('check-detector',local['detector_python']);stage('check-verifier',local['verifier_python']);return
        stage('detect',local['detector_python']);stage('encode',local['verifier_python']);stage('verify',local['verifier_python']);stage('final',sys.executable)
        result=load(work/'result.json');result.update({'schema':'c3-demo-evidence-v1','origin':'live-neural-candidate','pool':load(work/'pool.json'),'stage_wall_seconds':timings});save(a.output.resolve(),result);print('FQIE_COUNT',result['count']);print('OUTPUT',a.output)
    if a.keep_workdir:
        w=a.keep_workdir.resolve();w.mkdir(parents=True,exist_ok=False);execute(w)
    else:
        with tempfile.TemporaryDirectory(prefix='fqie_') as w:execute(Path(w))

if __name__=='__main__':main()
