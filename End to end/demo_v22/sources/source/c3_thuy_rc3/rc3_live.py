"""RC3 experimental verifier. Run from thuy with the locked verifier interpreter.
Default is CPU inventory only. --gpu compares the same frozen stage inputs.
This never launches detection or reads labels. No evidence survives requests.
"""
import argparse, collections, contextlib, copy, hashlib, json, os, re, sys, time
from pathlib import Path

MASK = re.compile(r'<\|mt_\d{4}\|>')
SUMMARY = '1c561487e5ed297efdb4dde8c3a669a29f10eb76997c0602d0820d6b7487b07f'
AUDIT = '0dbaef4332a2c8f385077a343f843be895e66e013a6fd9c31d151e84e33f2b1b'
def check(x, msg):
    if not x: raise RuntimeError(str(msg))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_bytes())
def save(p,x):
    with p.open('x') as f: json.dump(x,f,indent=2,allow_nan=False)

class Templates:
    """Each layout is initialized by the original multimodal processor.
    Only contiguous atomic special tokens between mt_start/end can vary.
    """
    def __init__(self):
        self.entries={}
        self.ref=None
        self.vocab=None
        self.stats=collections.Counter()
    def inputs(self,original,lm,ref,prompt):
        if self.ref is not ref:
            self.entries.clear()
            self.ref=ref
            self.vocab=None
        codes=MASK.findall(prompt)
        layout=MASK.sub('<MASK_SLOT>',prompt)
        if (len(codes) not in (2,4) or '<MASK_SLOT>' in prompt or
            layout.count('<|mt_start|><MASK_SLOT><MASK_SLOT><|mt_end|>') != len(codes)//2):
            self.stats['fallback']+=1
            return original(lm,ref,prompt)
        tok=lm.proc.tokenizer
        if self.vocab is None:
            self.vocab={str(t):i for i,t in tok.added_tokens_decoder.items()
                        if isinstance(t,str) or (not getattr(t,'lstrip',False) and not getattr(t,'rstrip',False))}
        v=self.vocab
        if any(t not in v for t in codes):
            self.stats['fallback']+=1
            return original(lm,ref,prompt)
        if layout not in self.entries:
            x=original(lm,ref,prompt)
            self.stats['build']+=1
            ids=x['input_ids'][0].tolist()
            if len(ids)>8192 or set(x)-{'input_ids','attention_mask','pixel_values','image_grid_thw','mm_token_type_ids'}:
                return x
            starts=[j for j,t in enumerate(ids) if t==tok.convert_tokens_to_ids('<|mt_start|>')]
            if len(starts)*2!=len(codes) or any(j+3>=len(ids) or ids[j+3]!=tok.convert_tokens_to_ids('<|mt_end|>') for j in starts):
                return x
            slots=[j+k for j in starts for k in (1,2)]
            if [ids[j] for j in slots]!=[v[t] for t in codes]: return x
            self.entries[layout]=(copy.copy(x),slots)
            return x
        base,slots=self.entries[layout]
        y=copy.copy(base)
        # BatchFeature and UserDict may share the underlying dictionary.
        if hasattr(base,'data'): y.data=base.data.copy()
        check(y is not base,'FEATURE_ALIAS')
        ids=base['input_ids'].clone()
        for j,t in zip(slots,codes): ids[0,j]=v[t]
        y['input_ids']=ids
        self.stats['hit']+=1
        return y

@contextlib.contextmanager
def accelerated():
    from fqie.long_context import LongContextLM
    original=LongContextLM.inputs
    cache=Templates()
    def inputs(lm,ref,prompt):
        with lm.torch.inference_mode():
            return cache.inputs(original,lm,ref,prompt)
    LongContextLM.inputs=inputs
    try: yield cache.stats
    finally: LongContextLM.inputs=original

def signature(result):
    # Preserve multiplicity even when changing batch order. Compare actual tokens.
    fields=('prompt_ids_sha256','input_tokens','max_new_tokens','output_logits','ids')
    generated=sorted(json.dumps([x[k] for k in fields]) for x in result['generated'])
    return dict(generated=generated,controller=result['raw_evidence'].get('controller'),
                pairs=result['raw_evidence'].get('pair_receipts'),instances=result['instances'],
                groups=result['groups'],count=result['count'],native=result['retained_native'],
                rescue=result['admitted_rescue'])

def inventory(r):
    b=r/'FQIE_RC2_BENCHMARK/matched_1797435341875172636'
    a=r/'FQIE_RC2_CLOSURE/c06a_final_integrity_1797471196225907384.json'
    check(sha(a)==AUDIT,'C06A changed')
    items=load(a)['benchmark_inventory']
    check(len(items)==444,'inventory size')
    for item in items:
        p=r/item['path']
        check(p.resolve().is_relative_to(b.resolve()) and sha(p)==item['sha256'],p)
    registered={(r/x['path']).resolve() for x in items}
    check(registered=={p.resolve() for p in b.rglob('*') if p.is_file()},'benchmark drift')
    check(sha(b/'summary.json')==SUMMARY,'summary changed')
    check(sha(b/'design.json')==load(b/'summary.json')['design_sha256'],'design changed')
    cases=load(b/'design.json')['cases']
    rows=[]
    for p in b.glob('block_*_RC2/*.json'):
        x=load(p)
        if isinstance(x,dict) and x.get('arm')=='RC2' and 'repeat' in x and 'key' in x:
            rows.append(x)
    check(len(rows)==18 and len({(x['key'],x['repeat']) for x in rows})==18,'receipt coverage')
    import numpy as np
    for stage in ('detect','encode','verify'):
        stage_values=[x.get('stages',{}).get(stage) for x in rows]
        vs=[v.get('parent_wall_seconds',v.get('wall_seconds')) if isinstance(v,dict) else v for v in stage_values]
        if all(v is not None for v in vs):
            print(stage,'mean/p50/p95 seconds',np.round([np.mean(vs),*np.percentile(vs,[50,95])],3))
    jobs={}
    for row in sorted(rows,key=lambda x:x['repeat']):
        key=row['key']
        if key in jobs: continue
        w=Path(row['work_dir'])
        if not w.is_absolute(): w=Path.cwd()/w
        if not (w/'job.json').is_file():
            matches=[p.parent for p in b.rglob('job.json') if p.parent.name==w.name]
            check(len(matches)==1,('work_dir',w))
            w=matches[0]
        job=load(w/'job.json')
        image=Path(job['image'])
        if not image.exists(): image=w/image.name
        check(sha(image)==job['image_sha256'],key)
        check(image.resolve() in registered,'unregistered image')
        if 'image' in row and isinstance(row['image'],str) and len(row['image'])==64:
            check(row['image']==job['image_sha256'],'image mismatch')
        check(job['arm']=='batched' and job['final_policy']=='global',job.get('final_policy'))
        for name in ('job.json','pool.json','tokens.json','result.json'):
            check((w/name).resolve() in registered,w/name)
        job['image']=str(image.resolve())
        jobs[key]=(w,job)
    case_keys=set(cases) if isinstance(cases,dict) else {c['key'] if isinstance(c,dict) else c for c in cases}
    check(set(jobs)==case_keys and len(jobs)==6,'case mismatch')
    return jobs

def worker():
    """Verifier-only subprocess, one template cache per request."""
    from fqie import fast_worker,resident_worker
    run=fast_worker.run
    def fast(stage,work,resident=None):
        check(stage=='verify','unexpected stage')
        with experiment('P3') as stats:
            run(stage,work,resident=resident)
        save(work/'rc3_p3b_receipt.json',dict(stats))
    fast_worker.run=fast
    sys.argv=[sys.argv[0],'verify']
    resident_worker.main()

@contextlib.contextmanager
def live_session():
    """Enter before starting a single RC2 session. Keep RC2 detector/adapter intact."""
    import subprocess
    from c3_thuy_final import session
    base=session._Worker
    class RC3Worker(base):
        def __init__(self,stage,exe,env):
            if stage!='verify':
                super().__init__(stage,exe,env)
                return
            self.stage=stage
            self.proc=subprocess.Popen([exe,'-B','-u',str(Path(__file__).resolve()),'--worker'],
                cwd=session.CORE,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=None,text=True,encoding='utf-8',bufsize=1)
    from rc2_live import RC2
    g = RC2.start.__globals__
    previous = g["_Worker"]
    check(previous is base, "WORKER_BINDING_MISMATCH")
    session._Worker = RC3Worker
    g["_Worker"] = RC3Worker
    try:
        yield
    finally:
        g["_Worker"] = previous
        session._Worker = base


@contextlib.contextmanager
def experiment(arm):
    import torch
    from fqie.shared_compute import PrefixGenerate,replace

    init=PrefixGenerate.__init__

    with accelerated() as stats:

        def setup(g,model,enabled):
            init(g,model,enabled)
            native=g.fn

            def decode(**kw):
                ids=kw["input_ids"]
                b,n=ids.shape

                if (
                    b<2
                    or kw.get("max_new_tokens")!=8
                    or kw.get("output_logits")
                ):
                    return native(**kw)

                cache=kw["past_key_values"]
                size=cache.get_seq_length()
                delta=model.model.rope_deltas.clone()
                pos=kw["position_ids"][...,-1:]

                stats["attempted_batches"]+=1

                def fallback():
                    stats["fallback_batches"]+=1
                    cache.crop(size)
                    model.model.rope_deltas=delta

                    check(
                        cache.get_seq_length()==size,
                        "FALLBACK_CACHE_LENGTH"
                    )

                    return native(**kw)

                proc=[]
                get=model._get_logits_processor

                def observe(*a,**k):
                    z=get(*a,**k)
                    proc.append(len(z))
                    return z

                with replace(
                    model,
                    "_get_logits_processor",
                    observe
                ):
                    y=native(**dict(
                        kw,max_new_tokens=1
                    ))

                if proc!=[0]:
                    stats["processor_fallback"]+=1
                    return fallback()

                if cache.get_seq_length()!=n:
                    stats["cache_fallback"]+=1
                    return fallback()

                def step(tokens,offset):
                    length=tokens.shape[1]

                    offsets=torch.arange(
                        offset,
                        offset+length,
                        device=ids.device
                    )

                    z=model(
                        input_ids=tokens,
                        position_ids=pos+offsets,
                        attention_mask=ids.new_ones(
                            (b,n+offset+length-1)
                        ),
                        past_key_values=cache,
                        use_cache=True,
                        return_dict=True
                    )

                    check(
                        z.logits.shape[:2]==tokens.shape,
                        "LOGIT_SHAPE"
                    )

                    return z.logits.argmax(-1)

                draft=ids.new_tensor(
                    [151667,271,151668,271]
                ).expand(b,-1).contiguous()

                pred=step(draft,1)

                verified=torch.cat(
                    [y.sequences[:,-1:],pred[:,:3]],
                    dim=1
                )

                if not torch.equal(verified,draft):
                    stats["prefix_fallback"]+=1
                    return fallback()

                ans=pred[:,-1:].contiguous()

                if not bool(
                    ((ans==2152)|(ans==9693)).all()
                ):
                    stats["answer_format_fallback"]+=1
                    return fallback()

                eos=step(ans,5)

                if not bool((eos==151645).all()):
                    stats["eos_fallback"]+=1
                    return fallback()

                check(
                    cache.get_seq_length()==n+5,
                    "FINAL_CACHE_LENGTH"
                )

                y.sequences=torch.cat(
                    [ids,draft,ans,eos],
                    dim=1
                )

                stats["accepted_rows"]+=b
                stats["accepted_batches"]+=1

                return y

            g.fn=decode

        with replace(
            PrefixGenerate,
            "__init__",
            setup if arm=="P3" else init
        ):
            yield stats

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--gpu',action='store_true')
    ap.add_argument('--repeats',type=int,default=3,choices=range(1,7))
    args=ap.parse_args()
    root=Path.cwd()
    r=root/'FQIE/research'
    jobs=inventory(r)
    print('INPUTS_OK',len(jobs))
    if not args.gpu: return
    exe=Path(next(iter(jobs.values()))[1]['local']['verifier_python'])
    if os.path.abspath(sys.executable)!=os.path.abspath(exe):
        check(not os.getenv('RC3_REEXEC'),'wrong verifier interpreter')
        os.execve(str(exe),[str(exe),'-B','-u',*sys.argv],dict(os.environ,RC3_REEXEC='1'))
    rc=root/'FQIE_FINAL_RC1'
    sys.path[:0]=[str(rc),str(rc/'c3_thuy_final/core')]
    from c3_thuy_final.session import verify_core
    verify_core()
    dep=root/'UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_RUNTIME_DEPS'
    check(dep.is_dir(),dep)
    sys.path.insert(0,str(dep))
    from fqie.fast_worker import run
    from fqie.residency import Resident
    import numpy as np
    import torch
    out=r/('RC3_P3B_'+str(time.time_ns()))
    out.mkdir()
    print('OUTPUT',out)
    save(out/'plan.json',dict(source=sha(Path(__file__)),scope='VERIFIER_ONLY_EXPOSED',
                               cases=list(jobs),repeats=args.repeats,reference=SUMMARY))
    resident=Resident()
    def trial(key,arm,rep):
        src,job=jobs[key]
        w=out/(str(rep)+'_'+arm+'_'+key.replace('/','_'))
        w.mkdir()
        save(w/'job.json',job)
        for name in ('pool.json','tokens.json'):
            (w/name).write_bytes((src/name).read_bytes())
        os.environ['FQIE_BATCH_SIZE']=str(load(src/'live_result.json')['batch_size'] if (src/'live_result.json').exists() else 8)
        check(os.environ['FQIE_BATCH_SIZE']=='8','BATCH')
        ctx=experiment(arm)
        torch.cuda.synchronize()
        t=time.perf_counter()
        with ctx as stats:
            run('verify',w,resident=resident)
        torch.cuda.synchronize()
        sec=time.perf_counter()-t
        z=load(w/'result.json')
        ref=signature(load(src/'result.json'))
        actual=signature(z)
        diff=[k for k in ref if ref[k]!=actual[k]]
        row=dict(key=key,arm=arm,repeat=rep,seconds=sec,cache=dict(stats),
                 generation=z['generation']['generation_wall_seconds'],differences=diff)
        save(w/'measurement.json',row)
        print('TRIAL',row,flush=True)
        check(not diff,'PARITY_FAILED '+str(w)+' '+str(diff))
        return row
    keys=sorted(jobs)
    warm=next(k for k in keys if load(jobs[k][0]/'tokens.json'))
    for arm in ('P1','P3'): trial(warm,arm,-1)
    results=[]
    for rep in range(args.repeats):
        for i,key in enumerate(keys):
            for arm in (('P1','P3') if (rep+i)%2==0 else ('P3','P1')):
                results.append(trial(key,arm,rep))
    d={}
    for arm in ('P1','P3'):
        rows=[x for x in results if x['arm']==arm]
        s=np.array([x['seconds'] for x in rows])
        d[arm]=dict(mean=float(s.mean()),p50=float(np.median(s)),p95=float(np.percentile(s,95)),
                    hits=sum(x['cache'].get('hit',0) for x in rows))
    check(d['P3']['hits']>0,'No template reuse - inspect TRIAL cache')
    d['speedup_verify_only']=d['P1']['mean']/d['P3']['mean']
    d['accepted']=sum(
        x['cache'].get('accepted_rows',0)
        for x in results
    )
    d['fallback_batches']=sum(
        x['cache'].get('fallback_batches',0)
        for x in results
    )
    check(d['accepted']>0,'NO_ACCELERATED_ROWS')
    d['requests']=len(results)
    d['scope']='WARM_VERIFY_ONLY_NO_END_TO_END_CLAIM'
    save(out/'summary.json',d)
    print('RC3_P3B_VERIFY_PARITY_PASS',json.dumps(d),flush=True)

if __name__=='__main__':
    if sys.argv[1:]==['--worker']: worker()
    else: main()
