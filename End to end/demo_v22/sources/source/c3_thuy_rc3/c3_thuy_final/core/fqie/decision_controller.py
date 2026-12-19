"""Decision-directed evidence acquisition for the locked P3 policy.
No GT, no scoring thresholds. Conditional equivalence to eager P3 given identical
answers for identical questions. Skipped evidence is absent, never fabricated.
"""
from collections import Counter
from itertools import combinations

STATES={'YES','NO','UNRESOLVED','UNKNOWN','UNCERTAIN'}
REL={'SAME','DIFFERENT','UNRESOLVED'}
ARMS=('F0_native','F1_unary','F2_admission','F3_consolidated')

def require(b,m):
    if not b: raise RuntimeError(m)
def key(a,b): return tuple(sorted((a,b)))
def priority(c): return (c['role']!='baseline',-float(c['confidence']),c['id'])
def prompts(t,q):
    return (f"Does region {t} depict an instance of '{q}'? Answer only yes, no, or uncertain.",
            f"Does region {t} depict exactly one complete, countable instance of '{q}', rather than only a part, texture, background, or multiple objects? Answer only yes, no, or uncertain.")
def pair_prompt(a,b,q):
    return (f"For category {q!r}, do regions {a} and {b} represent the same specific physical instance? Assess identity, not just same category.")
DESCRIPTIONS={'SAME':'the same physical object','DIFFERENT':'two distinct physical objects of the requested category','UNRESOLVED':'insufficient evidence or one region not a target'}

def controller(cs,plan,tokens,q,ask_unary,ask_pair,parse,eager=False,native_whole=False):
    by={c['id']:c for c in cs}; require(len(by)==len(cs),'DUP_ID')
    native=[c for c in cs if c['role']=='baseline']; rescue=[c for c in cs if c['role']=='rescue']
    require(len(native)+len(rescue)==len(cs),'ROLE')
    selected=plan['unary']; require(len(set(selected))==len(selected) and set(selected)<=set(tokens)<=set(by),'UNARY_PLAN')
    require({c['id'] for c in native}<=set(selected),'NATIVE_COVERAGE')
    pairs={key(*e):tuple(e) for e in plan['pairs']};require(len(pairs)==len(plan['pairs']) and all(a!=b and a in tokens and b in tokens for a,b in pairs),'PAIR_PLAN')
    cache={}; records={}; pair_records={}; state={}; calls=Counter()
    def get_unary(cid,i):
        p=prompts(tokens[cid],q)[i]; k=(p,8)
        calls['logical_unary_requests']+=1
        if k not in cache: cache[k]=ask_unary(cid,i,p);calls['physical_unary_calls']+=1
        else: calls['unary_cache_hits']+=1
        return parse(cache[k])
    for cid in selected:
        a=get_unary(cid,0);role=by[cid]['role']; target='NO' if role=='baseline' else 'YES'
        need=eager or a==target or (role=='baseline' and a=='YES' and (native_whole is True or (native_whole is not False and cid in native_whole)))
        b=get_unary(cid,1) if need else None
        if not need: calls['whole_skipped']+=1
        admitted=not(a=='NO' and b=='NO') if role=='baseline' else (a=='YES' and b=='YES')
        state[cid]=admitted
        records[cid]={'semantic':a,'whole':b,'whole_acquired':need,'admitted':admitted,'reason':'dual_check' if need else 'semantic_decides_admission'}
    kept=[c for c in native if state[c['id']]]; recovered=[c for c in rescue if state.get(c['id'],False)]; admitted=kept+recovered
    def get_pair(k):
        if k not in pair_records:
            a,b=pairs[k]; r=ask_pair(a,b,pair_prompt(tokens[a],tokens[b],q)); require(r in REL,'INVALID_RELATION');pair_records[k]=r;calls['physical_pair_calls']+=3
        return pair_records[k]
    if eager:
        for k in pairs:get_pair(k)
    groups=[]; decisions=[]
    for c in sorted(admitted,key=priority):
        cid=c['id']; compatible=[]
        for idx,g in enumerate(groups):
            edges=[key(cid,x['id']) for x in g]
            # Missing planned edges and already-observed negative states rule out a group.
            if any(e not in pairs for e in edges): continue
            if any(e in pair_records and pair_records[e]!='SAME' for e in edges):continue
            if all(get_pair(e)=='SAME' for e in edges):compatible.append(idx)
            # A unique compatible group is required; two witnesses suffice to reject a forced merge.
            if len(compatible)>=2 and not eager: break
        if len(compatible)==1: groups[compatible[0]].append(c);decisions.append((cid,'MERGE',compatible[0]))
        else: groups.append([c]);decisions.append((cid,'NEW_OR_AMBIGUOUS',len(groups)-1))
    final=[min(g,key=priority) for g in groups]
    require(all(pair_records.get(key(a['id'],b['id']))=='SAME' for g in groups for a,b in combinations(g,2)),'UNSUPPORTED_MERGE')
    calls['physical_calls']=calls['physical_unary_calls']+calls['physical_pair_calls'];calls['planned_pairs']=len(pairs);calls['acquired_pairs']=len(pair_records);calls['skipped_pairs']=len(pairs)-len(pair_records)
    return {'arms':dict(zip(ARMS,(native,kept,admitted,final))), 'groups':[[c['id'] for c in g] for g in groups], 'unary':records,'pairs':{'\x1f'.join(k):v for k,v in pair_records.items()},'decisions':decisions,'cost':dict(calls)}
