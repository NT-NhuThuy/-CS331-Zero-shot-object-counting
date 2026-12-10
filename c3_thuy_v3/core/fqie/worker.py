"""Separate detector, encoder, verifier processes to avoid GPU residency overlap."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',COUNTGD_TORCH_DEFORM_ATTN='1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse
from pathlib import Path
from .policy import load, save, sha, require, pool_validate
from .assets import detector_config, verifier_assets, check_detector_env
from .evidence import plan_candidates, verify as verify_pairwise
from .joint import verify
from .reconciliation import infer, decode_pairs

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['check-detector','check-verifier','detect','encode','verify','final']);p.add_argument('job',type=Path);a=p.parse_args()
    job=load(a.job/'job.json'); local=job['local']; image=job['image']; query=job['query']
    mode=job.get('identity_mode','pairwise'); require(mode in ('pairwise','joint'),'INVALID_IDENTITY_MODE')
    if a.stage=='check-detector':
        check_detector_env(); detector_config(local); print('DETECTOR_ASSETS_PASS'); return
    if a.stage=='check-verifier':
        verifier_assets(local)
        require((Path(local['cycle_source'])/'projects/transformers/vq_sam2/sam2/sam2_configs/sam2.1_hiera_l.yaml').is_file(),'MISSING_SAM2_YAML')
        import importlib.util
        for name in ('torch','torchvision','transformers','hydra','numpy','PIL','iopath','portalocker'):
            require(importlib.util.find_spec(name) is not None,'MISSING_MODULE '+name)
        print('VERIFIER_ASSETS_PASS'); return
    require(sha(image)==job['image_sha256'],'IMAGE_CHANGED')
    if a.stage=='detect':
        from .detector import detect
        cs=detect(image,query,local); pool_validate(cs); save(a.job/'pool.json',cs); return
    cs=load(a.job/'pool.json'); pool_validate(cs); plan=plan_candidates(cs)
    if a.stage=='encode':
        import torch
        from .runtime import load_vq
        from .region_encoder import encode_rectangle_region_native
        tokens={}; by={c['id']:c for c in cs}
        if plan['encode']:
            vq=load_vq(verifier_assets(local),0)
            with torch.inference_mode():
                for cid in plan['encode']:tokens[cid]=encode_rectangle_region_native(image,by[cid]['box'],vq)['mask_tokens']
            torch.cuda.synchronize()
        save(a.job/'tokens.json',tokens); return
    if a.stage=='verify':
        tokens=load(a.job/'tokens.json');require(set(tokens)==set(plan['encode']),'ENCODE_COVERAGE_CHANGED')
        if plan['encode']:
            from .long_context import LongContextLM
            lm=LongContextLM(verifier_assets(local),a.job/'long_context.jsonl'); z=verify(lm,image,query,plan,tokens,cs) if mode=='joint' else verify_pairwise(lm,image,query,plan,tokens)
            lm.torch.cuda.synchronize()
        else:z={'unary':{},'pairs':{},'calls':0}
        save(a.job/'evidence.json',z); return
    z=load(a.job/'evidence.json'); unary={cid:v['state'] for cid,v in z['unary'].items()}; require(set(unary)==set(plan['unary']),'UNARY_COVERAGE_CHANGED')
    relations=decode_pairs(z,plan['pairs']); result=infer(cs,unary,relations)
    require({c['id'] for c in cs if c['role']=='baseline'}==set(plan['native']),'NATIVE_PARITY_FAILED')
    audit=a.job/'long_context.jsonl'
    import json
    save(a.job/'result.json',{'method':'JIER_V1_CANDIDATE' if mode=='joint' else 'FQIE_V1_RELEASE_CANDIDATE','query':query,'image_sha256':job['image_sha256'],**result,'unary':unary,'relations':[{'a':a,'b':b,'state':v} for (a,b),v in sorted(relations.items())],'vlm_generations':z['calls'],'joint_evidence':z.get('joint_evidence',[]),'identity_cost':z.get('identity_cost',{}),'long_context_events':[json.loads(x) for x in audit.read_text().splitlines()] if audit.exists() else []})

if __name__=='__main__':main()
