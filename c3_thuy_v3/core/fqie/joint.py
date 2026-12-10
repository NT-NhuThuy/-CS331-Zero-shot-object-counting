"""R04/R06 joint identity acquisition, separate deployment candidate.
No GT. The inherited FQIE shortlist, unary policy and reconciliation are unchanged.
"""
import math
import re
import time
from collections import defaultdict
from itertools import combinations, permutations
from . import policy as core
from . import evidence as inherited

U = 'UNRESOLVED'
PARTS = {'ABC': ('ABC',), 'AB_C': ('AB','C'), 'AC_B': ('AC','B'),
         'A_BC': ('A','BC'), 'A_B_C': ('A','B','C')}
DESC = {
    'ABC': 'A, B and C refer to one physical target object.',
    'AB_C': 'A and B refer to one object; C refers to a different object.',
    'AC_B': 'A and C refer to one object; B refers to a different object.',
    'A_BC': 'B and C refer to one object; A refers to a different object.',
    'A_B_C': 'A, B and C refer to three distinct physical target objects.',
    U: 'Identity is ambiguous, a region is not a target, or multiple possible targets exist.'}
PAIR_DESC = {'SAME':'the same physical object',
             'DIFFERENT':'two distinct physical objects of the requested category',
             U:'insufficient evidence or one region not a target'}

def schedule_edges(edges):
    """Deterministic R05 triangle / two-edge / pair packing."""
    es = {core.edge(*e) for e in edges}
    core.require(len(es)==len(edges) and all(a!=b for a,b in es),'BAD_EDGE_SET')
    rem=defaultdict(set)
    for a,b in sorted(es): rem[a].add(b); rem[b].add(a)
    units=[]
    def add(kind,vs,owned):
        for a,b in owned: rem[a].remove(b); rem[b].remove(a)
        units.append({'kind':kind,'regions':sorted(vs),'owned_edges':[list(e) for e in sorted(owned)]})
    for a in sorted(rem):
        for b,c in combinations(sorted(b for b in rem[a] if b>a),2):
            if b in rem[a] and c in rem[a] and c in rem[b]:
                add('triangle',(a,b,c),(core.edge(a,b),core.edge(a,c),core.edge(b,c)))
    for a in sorted(rem):
        while len(rem[a])>=2:
            b,c=sorted(rem[a])[:2]
            add('two_edge',(a,b,c),(core.edge(a,b),core.edge(a,c)))
    for a,b in sorted({core.edge(a,b) for a in rem for b in rem[a]}):
        add('pair',(a,b),((a,b),))
    owned=[tuple(e) for u in units for e in u['owned_edges']]
    core.require(len(owned)==len(set(owned)) and set(owned)==es,'EDGE_OWNERSHIP_FAILED')
    return units

def active_schedule(candidates, unary, plan):
    admitted={c['id'] for c in candidates if
              (c['role']=='baseline' and unary.get(c['id'])!='NON_TARGET') or
              (c['role']=='rescue' and unary.get(c['id'])=='TARGET')}
    edges=[e for e in plan['pairs'] if set(e)<=admitted]
    return [u for u in schedule_edges(edges) if u['kind']!='pair']

def project(unit, state):
    core.require(state in PARTS or state==U,'INVALID_PARTITION')
    vs=unit['regions']; core.require(len(vs)==3 and len(set(vs))==3,'BAD_TRIPLET')
    labels=dict(zip(vs,'ABC')); result={}
    for a,b in unit['owned_edges']:
        core.require(a in labels and b in labels and a!=b,'BAD_OWNED_EDGE')
        result[core.edge(a,b)] = U if state==U else ('SAME' if any(labels[a] in g and labels[b] in g for g in PARTS[state]) else 'DIFFERENT')
    core.require(len(result)==len(unit['owned_edges']),'DUPLICATE_OWNED_EDGE')
    return result

def score(lm,ref,prompt,letters):
    """R04 full-context scoring; strict answer parser; no new threshold."""
    tok=lm.proc.tokenizer; option_ids=[]
    for a in letters:
        ids=tok.encode(a,add_special_tokens=False)
        core.require(len(ids)==1 and tok.decode(ids).strip()==a,'OPTION_TOKEN_INVALID')
        option_ids.extend(ids)
    core.require(len(set(option_ids))==len(letters),'OPTION_TOKEN_COLLISION')
    start=time.monotonic()
    msg=[{'role':'user','content':[{'type':'image','image':ref},{'type':'text','text':prompt}]}]
    x=lm.proc.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt')
    n=int(x.input_ids.shape[-1]); cfg=lm.model.config
    limit=getattr(getattr(cfg,'text_config',cfg),'max_position_embeddings',None)
    core.require(isinstance(limit,int) and limit>0,'MODEL_CONTEXT_LIMIT_UNAVAILABLE')
    core.require(n+24<=limit,'MODEL_CONTEXT_EXCEEDED')
    x=x.to(lm.model.device)
    with lm.torch.inference_mode():
        y=lm.model.generate(**x,max_new_tokens=24,do_sample=False,return_dict_in_generate=True,output_logits=True)
    lm.torch.cuda.synchronize()
    ids=y.sequences[0,n:].tolist(); generated=len(ids)
    complete=bool(ids) and ids[-1]==tok.eos_token_id
    if complete: ids=ids[:-1]
    text=tok.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    ans=re.sub(r'^<think>\s*</think>\s*','',text.strip(),count=1).strip()
    z={'raw':text,'answer':ans,'status':'INVALID','logits':None,'input_tokens':n,'generated_tokens':generated,'long_context':n>8192,'seconds':time.monotonic()-start}
    if not complete or ans not in list(letters) or not ids or ids[-1]!=option_ids[letters.index(ans)]: return z
    step=len(ids)-1
    prefix=tok.decode(ids[:step],skip_special_tokens=False,clean_up_tokenization_spaces=False)
    if re.sub(r'^<think>\s*</think>\s*','',prefix.strip(),count=1).strip(): return z
    logits=y.logits[step][0,option_ids].float().cpu().tolist()
    if not all(math.isfinite(v) for v in logits): return z
    return {**z,'status':'VALID','logits':logits}

def acquire(lm,ref,category,tokens):
    states=tuple(DESC); letters='ABCDEF'; traces=[]; votes=[]
    orders=list(permutations('ABC'))
    for i,regions in enumerate(orders):
        order=[states[(i+j)%6] for j in range(6)]
        prompt=(f'The requested counting category is {category!r}.\n'
                +'\n'.join(f'Region {k}: {tokens[k]}' for k in regions)
                +'\nDetermine which marked regions refer to the same specific physical target object. '
                'A part may refer to an object if its identity is unambiguous. Do not decide '
                'identity merely from overlap or category. Choose one partition of A, B, C.'
                +'\n'+'\n'.join(f'{a}. {DESC[s]}' for a,s in zip(letters,order))
                +'\nAnswer with exactly one uppercase letter: '+', '.join(letters)+'.')
        z=score(lm,ref,prompt,letters)
        vote=order[letters.index(z['answer'])] if z['status']=='VALID' else U
        traces.append({**z,'option_order':order,'decoded_state':vote}); votes.append(vote)
    logits=[z['logits'] for z in traces]
    state,scores=(U,None) if any(x is None for x in logits) else core.decide(logits,states)
    return {'state':state,'scores':scores,'single':votes[0],'strict':votes[0] if len(set(votes))==1 else U,'votes':votes,'traces':traces}

def verify(lm,image_path,query,plan,tokens,candidates):
    """Acquire unary once, joint on owned admitted edges, inherited pairwise elsewhere.
    R06 controls not run. No change to FQIE evidence budgets or final solver.
    """
    base=inherited.verify(lm,image_path,query,{**plan,'pairs':[]},tokens)
    unary={k:v['state'] for k,v in base['unary'].items()}
    units=active_schedule(candidates,unary,plan)
    ref=inherited.image_ref(image_path); records={}; traces=[]
    for unit in units:
        t={k:tokens[cid] for k,cid in zip('ABC',unit['regions'])}
        verdict=acquire(lm,ref,query,t)
        for e,state in project(unit,verdict['state']).items():
            k='\x1f'.join(e);core.require(k not in records,'DUPLICATE_OWNER')
            records[k]={'state':state,'source':'joint'}
        traces.append({'unit':unit,'verdict':verdict})
    before=lm.calls
    for a,b in plan['pairs']:
        k='\x1f'.join(core.edge(a,b))
        if k in records: continue
        prompt=(f'For category {query!r}, do regions {tokens[a]} and {tokens[b]} represent the '
                'same specific physical instance? Assess identity, not just same category.')
        records[k]=lm.judge(ref,prompt,('SAME','DIFFERENT',U),PAIR_DESC)
    expected={'\x1f'.join(core.edge(a,b)) for a,b in plan['pairs']}
    core.require(set(records)==expected,'PAIR_COVERAGE_MISMATCH')
    fallback_calls=lm.calls-before; joint_calls=6*len(units)
    core.require(fallback_calls+joint_calls<=3*len(expected),'IDENTITY_CALL_BUDGET_EXCEEDED')
    return {**base,'pairs':records,'calls':base['calls']+fallback_calls+joint_calls,
            'joint_evidence':traces,'identity_cost':{'pairwise_calls':fallback_calls,'joint_calls':joint_calls,'original_pairwise_calls':3*len(expected)}}
