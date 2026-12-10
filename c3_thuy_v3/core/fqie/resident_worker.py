"""Serial private worker over stdin. One model per process; no cross-request evidence cache."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',COUNTGD_TORCH_DEFORM_ATTN='1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse,json,sys,time
from pathlib import Path
from .policy import load,save,sha,require,pool_validate
from .residency import Resident

def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['detect','encode','verify']);a=p.parse_args();r=Resident()
    for line in sys.stdin:
        z=json.loads(line)
        if z.get('stop'):break
        work=Path(z['work']);t=time.monotonic();job=load(work/'job.json');require(sha(job['image'])==job['image_sha256'],'IMAGE_CHANGED')
        if a.stage=='detect':
            from .detector import detect
            import torch
            hit=r.model is not None;cs=detect(job['image'],job['query'],job['local'],resident=r);pool_validate(cs);save(work/'pool.json',cs)
            save(work/'detect_profile.json',{'resident_hit':hit,'stage_internal_wall':time.monotonic()-t,'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30})
        else:
            from .fast_worker import run
            run(a.stage,work,resident=r)
        import torch
        print('RESIDENT_REPLY '+json.dumps({'stage':a.stage,'work':str(work),'wall_seconds':time.monotonic()-t,'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30}),flush=True)
if __name__=='__main__':main()
