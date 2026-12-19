"""Matched fresh pipeline latency test; separate resident sessions (no extra resident models)."""
import argparse,json,time,statistics
from pathlib import Path
from .session import PersistentFQIE
from .core.fqie.policy import save,sha,require,load

def public_case(root,ds,qid):
    d=root/"UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_NATIVE_V2/inputs/mucca_final2_b2/public.json"
    lock=root/"FQIE/experiments/FQIE_FINAL2_MUCCA_V1/lock.json"
    require(sha(d)==load(lock)["public_sha256"],"PUBLIC_MANIFEST_CHANGED")
    r={z["query_id"]:z for z in load(d)}[qid]; require(sha(r["image_path"])==r["image_sha256"],"IMAGE_CHANGED")
    return Path(r["image_path"]),r["query"],qid

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--policy',choices=['global','wc','combined'],required=True);p.add_argument('--repeats',type=int,default=2);p.add_argument('--qids',nargs='+',default=['mucca_00184','mucca_00023']);a=p.parse_args();require(a.repeats>0,'BAD_REPEATS');a.out.mkdir(parents=True,exist_ok=True)
    inputs=[public_case(a.root,'mucca',q) for q in a.qids];records={}
    for arm in ('v3',a.policy):
        with PersistentFQIE(a.config,a.out/arm,policy=arm) as s:
            image,q,_=inputs[0];cold=s.start(image,q);rows=[]
            print('COLD',arm,cold['startup_wall_seconds'],flush=True)
            for i in range(a.repeats):
                for image,q,qid in inputs:
                    t=time.monotonic();r=s.predict(image,q);elapsed=time.monotonic()-t
                    z={'qid':qid,'repeat':i,'count':r['count'],'host_seconds':elapsed,'request_seconds':r['request_wall_seconds'],'generation':r['generation'],'work_dir':r['work_dir'],'instances':r['instances'],'pool':r['pool'],'c3_final':r.get('c3_final')}
                    rows.append(z);print('WARM',arm,qid,i,elapsed,'count',r['count'],'calls',r['generation']['calls'],flush=True)
            records[arm]={'cold_seconds':cold['startup_wall_seconds'],'rows':rows,'median_host_seconds':statistics.median(z['host_seconds'] for z in rows),'mean_host_seconds':statistics.mean(z['host_seconds'] for z in rows)}
    baseline=records['v3'];candidate=records[a.policy]
    require(all(a['qid']==b['qid'] and a['repeat']==b['repeat'] and a['pool']==b['pool'] for a,b in zip(baseline['rows'],candidate['rows'])),'DETECTOR_PARITY_FAIL')
    report={'scope':'FRESH_SMALL_WARM_LATENCY_SCREEN_NOT_SLA','records':records,'median_nonworse':candidate['median_host_seconds']<=baseline['median_host_seconds'],'mean_nonworse':candidate['mean_host_seconds']<=baseline['mean_host_seconds']}
    save(a.out/'latency.json',report);print('FINAL_LATENCY_SCREEN',{k:v for k,v in report.items() if k!='records'},flush=True);print('FINAL_BENCH_COMPLETE',sha(a.out/'latency.json'),flush=True)
if __name__=='__main__':main()
