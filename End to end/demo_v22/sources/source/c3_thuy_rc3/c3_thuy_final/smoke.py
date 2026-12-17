"""Persistent live smoke; run from repository root with python -m c3_thuy_final.smoke."""
import argparse
import json
from .session import PersistentFQIE

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--work-root',required=True)
    p.add_argument('--image',required=True);p.add_argument('--query',required=True)
    p.add_argument('--warmup-image');p.add_argument('--warmup-query')
    p.add_argument('--policy',choices=['v3','global','wc','combined'],required=True)
    p.add_argument('--batch-size',type=int,default=8);p.add_argument('--repeats',type=int,default=2)
    a=p.parse_args()
    if a.repeats<1:p.error('repeats must be positive')
    with PersistentFQIE(a.config,a.work_root,batch_size=a.batch_size,policy=a.policy) as svc:
        cold=svc.start(a.warmup_image or a.image,a.warmup_query or a.query)
        print('FQIE_FINAL_READY',json.dumps({'startup_wall_seconds':cold['startup_wall_seconds'],'work_dir':cold['work_dir']}),flush=True)
        for i in range(a.repeats):
            r=svc.predict(a.image,a.query)
            print('FQIE_FINAL_PREDICTION',json.dumps({k:r[k] for k in ('count','native_count','work_dir','request_wall_seconds','generation','final_policy')}),flush=True)
if __name__=='__main__':main()
