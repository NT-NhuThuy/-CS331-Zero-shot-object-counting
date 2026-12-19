"""C3 post-V3 candidate policies. No GT, external model, or new numeric threshold.
WC is the earlier geometry-budget control, NOT mask-WCIR or a proof of identity.
Global uses only acquired SAME edges: unqueried relations remain unresolved.
"""
from itertools import combinations
from functools import lru_cache
from .policy import edge, inter, require
from .decision_controller import priority

POLICIES=('v3','global','wc','combined')

def global_partition(cs, relations):
    by={c['id']:c for c in cs}; require(len(by)==len(cs),'DUP_ID')
    adj={i:set() for i in by}
    for (a,b),s in relations.items():
        require(a!=b and s in ('SAME','DIFFERENT','UNRESOLVED'),'BAD_RELATION')
        if a in by and b in by and s=='SAME':
            adj[a].add(b); adj[b].add(a)
    unseen=set(by); groups=[]; trace=[]
    while unseen:
        a=min(unseen); unseen.remove(a); todo=[a]; comp=[]
        while todo:
            i=todo.pop(); comp.append(i)
            for j in sorted(adj[i]&unseen): unseen.remove(j); todo.append(j)
        comp=tuple(sorted(comp))
        if len(comp)==1: groups.append(list(comp)); continue
        # Original V3 planned pair budget is four, so live SAME components <=5.
        @lru_cache(None)
        def solve(rem):
            if not rem: return 0,frozenset(),1
            if all(b in adj[a] for a,b in combinations(rem,2)):
                return 1,frozenset(edge(a,b) for a,b in combinations(rem,2)),1
            a=rem[0]; peers=sorted(adj[a]&set(rem)); best=len(rem)+1; forced=None; count=0
            for size in range(len(peers)+1):
                for sub in combinations(peers,size):
                    clique=(a,)+sub
                    if not all(b in adj[c] for b,c in combinations(clique,2)): continue
                    k,child,n=solve(tuple(i for i in rem if i not in clique)); k+=1
                    common=child|frozenset(edge(b,c) for b,c in combinations(clique,2))
                    if k<best: best,forced,count=k,common,n
                    elif k==best: forced=forced&common; count+=n
            return best,forced,count
        opt,forced,n=solve(comp); solve.cache_clear()
        parent={i:i for i in comp}
        def find(i):
            while parent[i]!=i: i=parent[i]
            return i
        for a,b in sorted(forced): parent[find(b)]=find(a)
        block={}
        for i in comp: block.setdefault(find(i),[]).append(i)
        for g in block.values():
            require(all(relations.get(edge(a,b))=='SAME' for a,b in combinations(g,2)),'UNSUPPORTED_MERGE')
            groups.append(g)
        trace.append({'component':list(comp),'optimal_groups':opt,'optimal_partitions':n,'forced_edges':[list(e) for e in sorted(forced)]})
    groups.sort(key=lambda g:priority(min((by[i] for i in g),key=priority)))
    reps=[min((by[i] for i in g),key=priority) for g in groups]
    return reps,groups,trace

def overlap_endpoints(by):
    """All vertices with a positive-area overlap, independent of whole labels."""
    ids=sorted(by); active=set()
    for i,j in combinations(ids,2):
        if inter(by[i]['box'],by[j]['box'])>0: active.update((i,j))
    return active


def geometry_budget(instances, unary, *, allow_pending=False):
    """RC1 geometry budget with exact decision-directed acquisition.
    Missing whole labels are allowed ONLY if they provably cannot alter budget or
    the confidence-ordered deleted set. allow_pending is planning-only, never output.
    """
    by={c['id']:c for c in instances}; require(len(by)==len(instances),'DUP_ID')
    Y={}; E=set(); P=set(); missing=set()
    for i,c in by.items():
        if c['role']!='baseline': continue
        require(i in unary,'MISSING_UNARY')
        u=unary[i]
        if u.get('semantic')!='YES': continue
        Y[i]=c
        if not u.get('whole_acquired') or u.get('whole') is None: missing.add(i)
        elif u['whole']=='NO': E.add(i)
        elif u['whole']=='YES': P.add(i)
    active=overlap_endpoints(Y)
    require(not active&missing,'OVERLAP_WHOLE_MISSING')
    route=set()
    for i in E:
        b=by[i]['box']; overlap=[by[j]['box'] for j in P if inter(b,by[j]['box'])>0]
        contained=[a for a in overlap if a[0]<=b[0] and a[1]<=b[1] and a[2]>=b[2] and a[3]>=b[3]]
        if len(contained)==1 or len(overlap)==1: route.add(i)
    key=lambda i:(by[i]['confidence'],i)
    order=sorted(E,key=key); k=len(route)
    pending={i for i in missing if k and key(i)<key(order[k-1])}
    require(allow_pending or not pending,'CONFIDENCE_PREFIX_WHOLE_MISSING')
    removed=order[:k]
    require(set(removed)<=E and not set(removed)&P,'PROTECTED_CHANGED')
    return {'editable':sorted(E),'protected':sorted(P),'geometry_route':sorted(route),'budget':k,'removed':removed,'unqueried_semantic_yes':sorted(missing),'pending_required':sorted(pending),'evidence_type':'geometry_budget_control_not_mask_identity'}

def apply(result, policy):
    require(policy in POLICIES,'BAD_POLICY')
    if policy=='v3': return result
    out=dict(result); base=result['instances']; groups=result['groups']
    require(result['count']==len(base)==len(groups),'BASE_COUNT_GROUP_MISMATCH')
    z=result.get('raw_evidence',{}).get('controller',{})
    require(not base or bool(z),'MISSING_CONTROLLER')
    trace={'policy':policy,'base_count':len(base),'base_representatives':[c['id'] for c in base], 'base_groups':groups,'global':None,'wc':None}
    if policy in ('global','combined') and z:
        rel={edge(*k.split('\x1f')):s for k,s in z['pairs'].items()}
        reps,groups,t=global_partition(z['arms']['F2_admission'],rel)
        require({c['id'] for c in reps if c['role']=='baseline'}=={c['id'] for c in z['arms']['F1_unary']},'GLOBAL_NATIVE_PRESERVATION')
        trace['global']={'components':t,'count':len(reps),'acquired_pairs':len(rel),'scope':'lazy_observed_edges'}
    else: reps=list(base); groups=list(groups)
    if policy in ('wc','combined'):
        tr=geometry_budget(reps,z.get('unary',{})); trace['wc']=tr
        removed=set(tr['removed']); keep={c['id'] for c in reps}-removed
        reps=[c for c in reps if c['id'] in keep]
        groups=[g for g in groups if set(g)&keep]
    rep_ids={c['id'] for c in reps}
    require(len(rep_ids)==len(reps)==len(groups) and all(len(rep_ids.intersection(g))==1 for g in groups),'FINAL_GROUP_MISMATCH')
    out.update(instances=reps,groups=groups,count=len(reps),c3_final=trace)
    return out
