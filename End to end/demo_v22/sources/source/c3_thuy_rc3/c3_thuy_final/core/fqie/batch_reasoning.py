"""Two-wave D4 unary scheduling with independent native HF greedy decoding.
No answer approximation, prompt change, candidate cap, or cross-request cache.
Same-length batches avoid padding the input or shifting MRoPE. Output padding
is removed at the first configured EOS, as in independent generation.
"""
from collections import defaultdict
import copy, hashlib, time
from .policy import require
from .shared_compute import equal
from .decision_controller import prompts
from .evidence import strict_yes


def unique(xs):
    return list(dict.fromkeys(xs))


def two_wave(cs, plan, tokens, query, generate_many, native_whole=False):
    by = {c['id']:c for c in cs}
    selected = plan['unary']
    sem = {cid:prompts(tokens[cid],query)[0] for cid in selected}
    answers = generate_many(unique(sem.values()))
    require(set(answers)==set(sem.values()), 'SEMANTIC_BATCH_COVERAGE')
    whole = []
    Y={cid:by[cid] for cid in selected if by[cid]['role']=='baseline' and strict_yes(answers[sem[cid]])=='YES'}
    if native_whole:
        from .final_policy import overlap_endpoints,geometry_budget
        active=overlap_endpoints(Y)
    else: active=set()
    for cid in selected:
        need = 'NO' if by[cid]['role']=='baseline' else 'YES'
        if strict_yes(answers[sem[cid]]) == need or cid in active:
            whole.append(prompts(tokens[cid],query)[1])
    todo = [p for p in unique(whole) if p not in answers]
    more = generate_many(todo)
    require(set(more)==set(todo), 'WHOLE_BATCH_COVERAGE')
    answers.update(more)
    if native_whole and active:
        # Isolated YES vertices cannot change the geometry budget. Only ones
        # preceding the known kth editable can change the deletion identities.
        evidence={}
        for cid in Y:
            w=prompts(tokens[cid],query)[1]
            evidence[cid]={'semantic':'YES','whole':strict_yes(answers[w]) if w in answers else None,'whole_acquired':w in answers}
        stage=geometry_budget(list(Y.values()),evidence,allow_pending=True)
        todo=unique([prompts(tokens[cid],query)[1] for cid in stage['pending_required'] if prompts(tokens[cid],query)[1] not in answers])
        if todo:
            more=generate_many(todo)
            require(set(more)==set(todo),'PREFIX_WHOLE_BATCH_COVERAGE')
            answers.update(more)
    return answers


def acquired_native_whole(cs,plan,tokens,query,answers):
    by={c['id']:c for c in cs}
    return {i for i in plan['unary'] if by[i]['role']=='baseline' and strict_yes(answers[prompts(tokens[i],query)[0]])=='YES' and prompts(tokens[i],query)[1] in answers}

def stop_ids(model, tok):
    cfg=model.generation_config
    eos=getattr(cfg,'eos_token_id',None)
    if eos is None:eos=getattr(model.config,'eos_token_id',None)
    if eos is None:eos=getattr(model.config.text_config,'eos_token_id',None)
    require(eos is not None,'BATCH_EOS_CONFIG_UNAVAILABLE')
    eos=[eos] if isinstance(eos,int) else list(eos)
    require(bool(eos) and all(isinstance(t,int) for t in eos),'INVALID_EOS_IDS')
    pad=getattr(cfg,'pad_token_id',None)
    if pad is None:pad=getattr(model.config,'pad_token_id',None)
    if pad is None:pad=getattr(model.config.text_config,'pad_token_id',None)
    if pad is None:pad=eos[0]
    return set(eos),pad


def trim_row(ids, eos, pad, limit):
    require(0<len(ids)<=limit,'BATCH_GENERATED_LENGTH')
    for i,t in enumerate(ids):
        if t in eos:
            require(all(k==pad for k in ids[i+1:]),'NONPAD_AFTER_EOS')
            return ids[:i+1]
    require(len(ids)==limit,'BATCH_EARLY_STOP_WITHOUT_EOS')
    return ids


def generate_many(lm, g, ref, questions, batch_size):
    """Return each unique original unary answer, with actual model receipts.
    Bootstrap the exact V2 prefix with the first query. Subsequent chunks use
    independent copies of that cache, native generate, and exact full positions.
    Pairwise judgments are unchanged and use the existing serial prefix path.
    """
    import torch
    require(batch_size>=1,'INVALID_BATCH_SIZE')
    require(len(questions)==len(set(questions)),'DUP_BATCH_QUESTION')
    if not questions:return {}
    require(g.enabled,'BATCH_REQUIRES_PREFIX')
    out={}; pending=list(questions)
    if g.cache is None:
        q=pending.pop(0);out[q]=lm.gen(ref,q,8)
    if not pending:return out
    buckets=defaultdict(list)
    for q in pending:
        # Keep only token/position data; do not retain a copy of pixel tensor per question.
        with torch.inference_mode():
            x=lm.inputs(ref,q);ids=x['input_ids'];mask=x['attention_mask'];n=ids.shape[-1];l=g.length
            require(ids.shape==(1,n) and n>l and bool(mask.eq(1).all()),'BATCH_UNPADDED_INPUT_REQUIRED')
            require(equal(g.prefix,ids[:,:l]),'BATCH_PREFIX_MISMATCH')
            require(not bool((ids[:,l:]==lm.model.config.image_token_id).any()),'BATCH_SUFFIX_IMAGE_TOKEN')
            require(equal(g.image,(x['pixel_values'],x['image_grid_thw'])),'BATCH_IMAGE_MISMATCH')
            require(x['mm_token_type_ids'].shape==ids.shape,'BATCH_MM_TYPES_MISMATCH')
            poskw={k:x[k] for k in ('attention_mask','image_grid_thw','mm_token_type_ids','video_grid_thw') if k in x}
            poskw['input_ids']=ids
            pos=lm.model._prepare_position_ids_for_generation(ids,poskw)
            require(pos.shape==(4,1,n) and equal(g.prefix_pos,pos[...,:l]),'BATCH_POSITION_MISMATCH')
            delta=lm.model.model.rope_deltas
            require(delta is not None and delta.shape==(1,1),'BATCH_ROPE_DELTA_MISSING')
            buckets[n].append((q,ids.clone(),pos.clone(),delta.clone()))
            del x,poskw,ids,mask,pos,delta
    model=lm.model; tok=lm.proc.tokenizer;eos,pad=stop_ids(model,tok)
    for n,rows in buckets.items():
        for start in range(0,len(rows),batch_size):
            chunk=rows[start:start+batch_size];b=len(chunk)
            if b==1:
                # Use the already-validated serial V2 path for singleton buckets.
                q=chunk[0][0];out[q]=lm.gen(ref,q,8);continue
            with torch.inference_mode():
                require(g.cache.get_seq_length()==g.length,'BATCH_CACHE_LENGTH')
                cache=copy.deepcopy(g.cache)
                require(type(cache).__name__=='DynamicCache' and callable(getattr(cache,'batch_repeat_interleave',None)),'BATCH_CACHE_API')
                cache.batch_repeat_interleave(b)
                ids=torch.cat([r[1] for r in chunk],dim=0)
                pos=torch.cat([r[2] for r in chunk],dim=1)
                old_delta=model.model.rope_deltas
                model.model.rope_deltas=torch.cat([r[3] for r in chunk],dim=0)
                try:
                    t=time.monotonic()
                    y=g.fn(input_ids=ids,attention_mask=torch.ones_like(ids),position_ids=pos,past_key_values=cache,use_cache=True,do_sample=False,max_new_tokens=8,return_dict_in_generate=True)
                    if ids.is_cuda:torch.cuda.synchronize(ids.device)
                    dt=time.monotonic()-t
                    require(y.sequences.shape[0]==b and equal(y.sequences[:,:n],ids),'BATCH_OUTPUT_PREFIX_MISMATCH')
                    generated=[trim_row(r,eos,pad,8) for r in y.sequences[:,n:].tolist()]
                    for i,(q,*_) in enumerate(chunk):
                        actual=generated[i];keep=actual[:-1] if actual[-1]==tok.eos_token_id else actual
                        raw=tok.decode(keep,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                        out[q]={'raw':raw,'tokens':len(actual),'limit':8,'seconds':dt/b}
                        h=hashlib.sha256(ids[i:i+1].detach().cpu().contiguous().numpy().tobytes()).hexdigest()
                        g.generated.append({'ids':actual,'input_tokens':n,'prompt_ids_sha256':h,'max_new_tokens':8,'output_logits':False})
                    g.calls+=b;g.hits+=b;g.reused_tokens+=b*g.length;g.seconds+=dt
                    lm.calls+=b;lm.seconds+=dt
                    g.batch_sizes.append(b)
                finally:
                    model.model.rope_deltas=old_delta
                del y,cache,ids,pos
            require(g.cache.get_seq_length()==g.length,'BATCH_MUTATED_BASE_CACHE')
    require(set(out)==set(questions),'BATCH_COVERAGE')
    return out
