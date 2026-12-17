"""Full historical MUCCA/LVIS replay. No inference-time GT, no GPU.
Reconstructs lazy policy using frozen answers, not fresh neural latency.
"""
import argparse, math, time
from pathlib import Path
from collections import Counter,defaultdict
from .core.fqie.policy import load,save,sha,require,edge
from .core.fqie.decision_controller import controller,prompts
from .core.fqie.batch_reasoning import two_wave,acquired_native_whole
from .core.fqie.evidence import strict_yes
from .core.fqie.final_policy import apply,global_partition,geometry_budget

SPECS={
 'mucca':('mucca_final2_b2',510,'fee3db1e1d750f5b26b8d89d6064b079597e72ac91a9c54d5ab2f6dac81cdc04','c0119f6678896c9546c7f36c4d36a2afab38053f4c86acdad26af39984de538e'),
 'lvis':('jier_lvis128_v1',128,'8027f627ae182f6f69135e547188375b9f51790bab2e88609cdfe1afc344b4dc','4eaa6efb0552203ab01622a8c4e3e6777e9e7949239450189d8d3e8f458ac440')}

def construct(z):
    by={i:{'id':i,**{k:c[k] for k in ('box','role','confidence')}} for i,c in z['candidates'].items()}
    cs=list(by.values()); evidence=z['candidates']; rel={edge(p['a'],p['b']):p['prediction'] for p in z['pairs']}
    require(len(rel)==len(z['pairs']),'DUP_PAIR')
    # Synthetic distinct prompt IDs only reproduce decision states, NOT generation call counts.
    tokens={i:i for i in by}; plan={'unary':sorted(by),'pairs':[list(k) for k in sorted(rel)]}
    def au(i,j,prompt):return evidence[i]['semantic' if j==0 else 'whole']
    def ap(a,b,prompt):return rel[edge(a,b)]
    ids=lambda cs:[c['id'] for c in cs]
    prompt_answers={prompt:{'raw':evidence[i][kind].lower(),'tokens':1,'limit':8} for i in by for prompt,kind in zip(prompts(tokens[i],'replay'),('semantic','whole'))}
    def result(whole):
        cache=two_wave(cs,plan,tokens,'replay',lambda qs:{p:prompt_answers[p] for p in qs},native_whole=whole)
        extra=acquired_native_whole(cs,plan,tokens,'replay',cache) if whole else False
        zz=controller(cs,plan,tokens,'replay',lambda i,j,p:cache[p],ap,strict_yes,native_whole=extra)
        for k,vs in zz['arms'].items():require(set(ids(vs))==set(z['arms'][k]),'HISTORICAL_'+k+'_PARITY_FAIL')
        reps=zz['arms']['F3_consolidated']
        return {'instances':reps,'count':len(reps),'groups':zz['groups'],'raw_evidence':{'controller':zz}}
    base=result(False); extended=result(True)
    full_unary={i:{'semantic':c['semantic'],'whole':c['whole'],'whole_acquired':True} for i,c in evidence.items()}
    lazy=geometry_budget(extended['instances'],extended['raw_evidence']['controller']['unary']); eager=geometry_budget(extended['instances'],full_unary)
    require(lazy['budget']==eager['budget'] and lazy['removed']==eager['removed'],'WC_LAZY_EAGER_PARITY')
    arms={**z['arms']}
    full,_,_=global_partition([by[i] for i in z['arms']['F2_admission']],rel)
    arms['GLOBAL_FULL_REFERENCE']=ids(full)
    traces={}
    for name,r,p in [('GLOBAL_LAZY',base,'global'),('WC_GEOMETRY',extended,'wc'),('COMBINED',extended,'combined')]:
        final=apply(r,p); arms[name]=ids(final['instances']); traces[name]=final['c3_final']
    return {'image_sha256':z['image_sha256'],'arms':arms,'by':by,'trace':traces}

def metric(ids,by,gt,threshold):
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    n=len(ids);g=gt['count'];tp=0
    if n and g:
        a=np.array([by[i]['box'] for i in ids],float)
        b=np.array(gt['points' if threshold is None else 'boxes'],float)
        if threshold is None: ok=((a[:,None,:2]<=b[None,:,:])&(a[:,None,2:]>=b[None,:,:])).all(-1)
        else:
            x=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(-1)
            u=(a[:,2:]-a[:,:2]).prod(-1)[:,None]+(b[:,2:]-b[:,:2]).prod(-1)[None,:]-x
            ok=(u>0)&(x>=threshold*u)
        tp=int((maximum_bipartite_matching(csr_matrix(ok),perm_type='column')>=0).sum())
    return {'n':n,'gt':g,'tp':tp,'fp':n-tp,'fn':g-tp,'ie':n+g-2*tp,'ae':abs(n-g),'se':(n-g)**2}

def run(root,out):
    import numpy as np
    r=root/'FQIE/research';data=root/'UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_NATIVE_V2/inputs'
    out.mkdir(parents=True,exist_ok=True)
    sources={}; prepared={}
    for ds,(folder,n,ph,gh) in SPECS.items():
        path=r/'Q1_AUTO_INSTANCE_AUDIT_V1'/ds/'plan.json';require(sha(path)==ph,'PLAN_SHA '+ds)
        plan=load(path);require(plan['gt_read'] is False and len(plan['queries'])==n,'PLAN_SCOPE')
        rows={q:construct(z) for q,z in sorted(plan['queries'].items())}
        dest=out/(ds+'_predictions.json');save(dest,rows);prepared[ds]=rows;sources[ds]={'plan':ph,'predictions':sha(dest)}
        print('PREDICTIONS_SEALED',ds,sha(dest),flush=True)
    save(out/'prediction_seal.json',sources)
    # GT accessed after all outputs sealed.
    report={}
    for ds,rows in prepared.items():
        folder,n,ph,gh=SPECS[ds];path=data/folder/'gt.json';require(sha(path)==gh,'GT_SHA');gt=load(path);require(set(gt)==set(rows),'GT_QIDS')
        report[ds]={}
        for th in ([None] if ds=='mucca' else [.5,.75]):
            totals=defaultdict(Counter); pairs=defaultdict(Counter); group=defaultdict(lambda:defaultdict(list)); per={}
            for q,z in rows.items():
                m={k:metric(v,z['by'],gt[q],th) for k,v in z['arms'].items()};per[q]=m;b=m['F3_consolidated']
                for k,a in m.items():
                    totals[k].update(a);d=a['ie']-b['ie'];pairs[k].update(win=int(d<0),loss=int(d>0),tie=int(d==0),delta_ie=d,delta_tp=a['tp']-b['tp'],delta_fp=a['fp']-b['fp']);group[k][z['image_sha256']].append(d)
            summary={k:{**v,'mae':v['ae']/n,'rmse':math.sqrt(v['se']/n)} for k,v in totals.items()};ci={}
            for k,g in group.items():
                sums=np.array([sum(v) for v in g.values()]);sizes=np.array([len(v) for v in g.values()]);idx=np.random.default_rng(42).integers(0,len(g),size=(10000,len(g)));ci[k]=np.quantile(sums[idx].sum(1)/sizes[idx].sum(1),[.025,.975]).tolist()
            label='POINT' if th is None else f'IOU{int(th*100)}';expected={('mucca','POINT'):(6186,6340,6338),('lvis','IOU50'):(105,117,117),('lvis','IOU75'):(137,153,153)}[(ds,label)]
            require(tuple(summary[k]['ie'] for k in ('F1_unary','F3_consolidated','GLOBAL_FULL_REFERENCE'))==expected,'REFERENCE_METRIC_PARITY')
            report[ds][label]={'summary':summary,'paired_vs_f3':dict(pairs),'delta_ie_ci95':ci,'per_query':per}
            print('SCOPE',ds,label,flush=True)
            for k,m in summary.items():print(k,m,'CI95',ci[k],flush=True)
            print('PAIRED',dict(pairs),flush=True)
    # Explicit quality gate: no tuning, no claim of deployment. Need fresh latency too.
    gates={}
    for k in ('GLOBAL_LAZY','WC_GEOMETRY','COMBINED'):
        m=report['mucca']['POINT']['summary']; l50=report['lvis']['IOU50']['summary'];l75=report['lvis']['IOU75']['summary']
        gates[k]={'mucca_ie_strictly_better':m[k]['ie']<m['F3_consolidated']['ie'],'mucca_mae_nonworse':m[k]['mae']<=m['F3_consolidated']['mae'],'lvis_ie_nonworse':all(a[k]['ie']<=a['F3_consolidated']['ie'] for a in (l50,l75)),'lvis_mae_nonworse':l50[k]['mae']<=l50['F3_consolidated']['mae']}
        gates[k]['quality_screen_pass']=all(gates[k].values())
    save(out/'evaluation.json',{'scope':'EXPOSED_HISTORICAL_EVIDENCE_REPLAY_NOT_FRESH_INFERENCE','sources':sources,'report':report,'gates':gates,'new_gpu_calls':0})
    print('QUALITY_SCREEN',gates);print('FINAL_REPLAY_COMPLETE',sha(out/'evaluation.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();run(a.root.resolve(),a.out.resolve())
