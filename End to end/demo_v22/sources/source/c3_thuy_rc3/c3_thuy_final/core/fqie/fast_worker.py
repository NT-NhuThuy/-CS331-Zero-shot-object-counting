"""Isolated GPU stages for a real, uncapped (relative to P3) method benchmark."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1',TOKENIZERS_PARALLELISM='false',COUNTGD_TORCH_DEFORM_ATTN='1')
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF','expandable_segments:True')
import argparse,time,hashlib
from pathlib import Path
from contextlib import ExitStack
from .policy import load, save, sha, require, pool_validate
from .stage_assets import assets_for_stage
from .evidence import plan_candidates, strict_yes, verify as pairwise_verify
from .reconciliation import infer, decode_pairs
from .shared_compute import Memo,PrefixGenerate,replace
from .region_shared import encode_all


def run(stage,work,resident=None):
    import torch
    job=load(work/'job.json'); local=job['local']; image=job['image']; query=job['query']; arm=job['arm']; method=job['method']
    require(sha(image)==job['image_sha256'],'IMAGE_CHANGED')
    require(arm in ('original','shared','prefix','optimized','batched'),'INVALID_ARM')
    require(method in ('fqie','jier'),'INVALID_METHOD')
    cs=load(work/'pool.json');pool_validate(cs);p=plan_candidates(cs)
    shared=arm!='original'; prefix=arm in ('prefix','optimized','batched'); lazy=arm in ('optimized','batched') and method=='fqie'
    batched=arm=='batched'
    require(not batched or method=='fqie','BATCHED_FQIE_ONLY')
    from .final_policy import POLICIES, apply
    final_policy=job.get('final_policy','v3')
    require(final_policy in POLICIES,'BAD_FINAL_POLICY')
    require(final_policy=='v3' or (batched and method=='fqie'),'FINAL_REQUIRES_BATCHED_FQIE')
    native_whole=final_policy in ('wc','combined')
    timing={};start=time.monotonic();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    if stage=='encode':
        from .runtime import load_vq
        boxes={c['id']:c['box'] for c in cs};boxes={cid:boxes[cid] for cid in p['encode']}
        if boxes:
            if resident is None:
                t=time.monotonic();assets=assets_for_stage(local,stage,shared);timing['asset_validation']=time.monotonic()-t
                t=time.monotonic();vq=load_vq(assets,0);torch.cuda.synchronize();timing['model_load']=time.monotonic()-t
            else:
                vq,init=resident.get(local,stage,lambda assets:load_vq(assets,0));timing.update(init)
            t=time.monotonic();tokens,stats=encode_all(image,boxes,vq,shared);torch.cuda.synchronize();timing['compute']=time.monotonic()-t
        else: tokens={};stats={'requests':0,'actual_forwards':0,'hits':0,'region_forwards':0,'raster_cache_hits':0};timing.update(asset_validation=0,model_load=0,compute=0)
        require(set(tokens)==set(p['encode']),'ENCODE_COVERAGE_CHANGED')
        save(work/'tokens.json',tokens)
        result={'stats':stats,'candidates':len(tokens)}
    elif stage=='verify':
        from .long_context import LongContextLM
        from .runtime import image_ref
        from .decision_controller import controller,DESCRIPTIONS
        from . import joint
        tokens=load(work/'tokens.json');require(set(tokens)==set(p['encode']),'ENCODE_COVERAGE_CHANGED')
        if not tokens:
            result={'instances':[],'count':0,'groups':[],'retained_native':[],'admitted_rescue':[],'generated':[],'generation':{'calls':0,'prefix_hits':0,'reused_prefill_tokens':0,'prefix_length':0,'generation_wall_seconds':0,'generate_invocations':0,'batch_sizes':[]},'vision':{'requests':0,'actual_forwards':0,'hits':0},'processor':{'requests':0,'actual_forwards':0,'hits':0},'decoder_forward_tokens':0,'decoder_prefill_tokens':0,'raw_evidence':{}}
            timing.update(asset_validation=0,model_load=0,compute=0)
        else:
            if resident is None:
                t=time.monotonic();assets=assets_for_stage(local,stage,shared);timing['asset_validation']=time.monotonic()-t
                t=time.monotonic();lm=LongContextLM(assets,work/'long_context.jsonl');torch.cuda.synchronize();timing['model_load']=time.monotonic()-t
            else:
                lm,init=resident.get(local,stage,lambda assets:LongContextLM(assets,work/'long_context.jsonl'));timing.update(init)
                lm.audit_path=work/'long_context.jsonl';lm.calls=0;lm.seconds=0.0
                if hasattr(lm.model.model,'rope_deltas'):lm.model.model.rope_deltas=None
            # Both baseline and optimized use the same native generate implementation.
            # Count actual forwards including six-way joint judgments.
            vis=lm.model.model.visual; lang=lm.model.model.language_model
            vismemo=Memo(vis.forward,shared and not prefix)
            proc=lm.proc.image_processor
            prememo=Memo(proc.preprocess,shared)
            generation=PrefixGenerate(lm.model,prefix)
            generation.batch_sizes=[]
            sizes=[];call_starts=[]
            underlying_generate=generation.fn
            def profiled_generate(**kw):
                call_starts.append(len(sizes));return underlying_generate(**kw)
            generation.fn=profiled_generate
            def prehook(module,args,kwargs):
                x=kwargs.get('input_ids');x=kwargs.get('inputs_embeds') if x is None else x
                if x is None and args:x=args[0]
                if x is None:raise RuntimeError('CANNOT_MEASURE_DECODER_INPUT')
                # Input ids shape [B,L]; embeddings [B,L,D].
                sizes.append(int(x.shape[0]*x.shape[1]))
            ref=image_ref(image)
            t=time.monotonic()
            with ExitStack() as stack:
                stack.enter_context(replace(vis,'forward',vismemo));stack.enter_context(replace(proc,'preprocess',prememo));stack.enter_context(replace(lm.model,'generate',generation))
                handle=lang.register_forward_pre_hook(prehook,with_kwargs=True);stack.callback(handle.remove)
                if lazy:
                    raw_u=[];raw_p=[];prefetched=None
                    if batched:
                        from .batch_reasoning import two_wave,generate_many,acquired_native_whole
                        batch_size=int(os.environ.get('FQIE_BATCH_SIZE','8'))
                        prefetched=two_wave(cs,p,tokens,query,lambda qs:generate_many(lm,generation,ref,qs,batch_size),native_whole=native_whole)
                    whole_ids=acquired_native_whole(cs,p,tokens,query,prefetched) if native_whole else False
                    def au(cid,j,prompt):
                        a=prefetched[prompt] if batched else lm.gen(ref,prompt,8);raw_u.append({'id':cid,'question':j,'answer':a});return a
                    def ap(a,b,prompt):
                        z=lm.judge(ref,prompt,('SAME','DIFFERENT','UNRESOLVED'),DESCRIPTIONS);raw_p.append({'ids':[a,b],'answer':z});return z['state']
                    z=controller(cs,p,tokens,query,au,ap,strict_yes,eager=False,native_whole=whole_ids)
                    arms=z['arms'];final=arms['F3_consolidated'];groups=z['groups']
                    retained=[c['id'] for c in arms['F1_unary']];rescue=[c['id'] for c in arms['F2_admission'] if c['role']=='rescue']
                    raw={'controller':z,'unary_receipts':raw_u,'pair_receipts':raw_p}
                    require(generation.calls==z['cost']['physical_calls'],'LAZY_CALL_COUNT_MISMATCH')
                else:
                    z=joint.verify(lm,image,query,p,tokens,cs) if method=='jier' else pairwise_verify(lm,image,query,p,tokens)
                    decision=infer(cs,{cid:v['state'] for cid,v in z['unary'].items()},decode_pairs(z,p['pairs']))
                    final=decision['instances'];groups=decision['trace']['identity_groups']
                    rejected=set(decision['trace']['rejected_native']);retained=[c['id'] for c in cs if c['role']=='baseline' and c['id'] not in rejected]
                    rescue=decision['trace']['admitted_rescue'];raw=z
                    require(generation.calls==z['calls'],'EAGER_CALL_COUNT_MISMATCH')
            torch.cuda.synchronize();timing['compute']=time.monotonic()-t
            if prefix and generation.calls:
                require(generation.hits==generation.calls-1,'PREFIX_HITS_MISMATCH')
                require(vismemo.calls==1,'PREFIX_VISION_FORWARD_MISMATCH')
                # All generated suffixes are still processed. Prove the claimed prefill work count.
                require(len(call_starts)==generation.calls-sum(b-1 for b in generation.batch_sizes) and len(sizes)>=len(call_starts),'DECODER_TRACE_MISSING')
                if batched:
                    require(sum(sizes[i] for i in call_starts)==sum(r['input_tokens'] for r in generation.generated)-generation.reused_tokens,'BATCH_PREFILL_LENGTH_MISMATCH')
                else:
                    for i,record in enumerate(generation.generated):
                        expected=record['input_tokens']-(generation.length if i else 0)
                        require(sizes[call_starts[i]]==expected,'DECODER_PREFILL_LENGTH_MISMATCH')
            result={'instances':final,'count':len(final),'groups':groups,'retained_native':retained,'admitted_rescue':rescue,'generated':generation.generated,'generation':{**generation.stats(),'generate_invocations':len(call_starts),'batch_sizes':generation.batch_sizes},'vision':vismemo.stats(),'processor':prememo.stats(),'decoder_forward_tokens':sum(sizes),'decoder_prefill_tokens':sum(sizes[i] for i in call_starts),'decoder_forward_lengths':sizes,'raw_evidence':raw}
        if tokens:
            import inspect,transformers
            from transformers.generation import utils as generation_utils
            result['runtime']={'torch':str(torch.__version__),'transformers':str(transformers.__version__),'gpu':torch.cuda.get_device_name(0),'modeling_sha256':sha(inspect.getfile(type(lm.model))),'generation_utils_sha256':sha(generation_utils.__file__)}
        else:result['runtime']={}
        if final_policy!='v3':
            t_final=time.monotonic()
            result=apply(result,final_policy)
            timing['final_policy_seconds']=time.monotonic()-t_final
        save(work/'result.json',result)
    else: raise RuntimeError('BAD_STAGE')
    timing['stage_internal_wall']=time.monotonic()-start
    result_stats={**timing,'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}
    if stage=='encode':result_stats.update(result)
    else:result_stats.update({k:result[k] for k in ('generation','vision','processor','decoder_forward_tokens','decoder_prefill_tokens','count','runtime')})
    save(work/(stage+'_profile.json'),result_stats)
    print('SHARED_STAGE',arm,stage,result_stats,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['encode','verify']);p.add_argument('work',type=Path);a=p.parse_args();run(a.stage,a.work)
if __name__=='__main__':main()
