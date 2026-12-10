"""Frozen candidate selection and evidence decision primitives, extracted from core.py."""
from __future__ import annotations
import math, hashlib, json, os, tempfile
from pathlib import Path
STATES=("TARGET","NON_TARGET","UNRESOLVED")
def require(ok,msg):
    if not ok: raise ValueError(msg)

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(x,indent=2,ensure_ascii=False,sort_keys=True,allow_nan=False)+'\n').encode()
    if p.exists():
        require(p.read_bytes()==data,f'REFUSE_OVERWRITE {p}');return
    fd,n=tempfile.mkstemp(dir=p.parent,prefix='.pending-')
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.link(n,p)
    finally:os.unlink(n)

def box(b):
    require(len(b)==4 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in b) and b[2]>b[0] and b[3]>b[1],'INVALID_BOX');return list(map(float,b))

def area(b):return (b[2]-b[0])*(b[3]-b[1])

def inter(a,b):return max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))

def iou(a,b):return inter(a,b)/(area(a)+area(b)-inter(a,b))

def edge(a,b):return tuple(sorted((a,b)))

def candidate(c,role=None):
    z={'id':str(c.get('id',c.get('candidate_id',c.get('instance_id','')))), 'box':box(c.get('box',c.get('box_xyxy',c.get('box_xyxy_original')))), 'confidence':float(c['confidence']), 'role':role or c['role']}
    require(z['id'] and z['id']!='None' and 0<=z['confidence']<=1 and z['role'] in ('baseline','rescue'),'BAD_CANDIDATE');return z

def pool_validate(cs):
    require(len({c['id'] for c in cs})==len(cs),'DUPLICATE_CANDIDATE_ID')
    for c in cs:require(candidate(c)==c,'NONCANONICAL_CANDIDATE')

def select(cs,budget,pair_budget):
    """Resource caps, NOT semantic thresholds. Same candidates for all arms.
    Lowest native scores for removal; highest recovery scores for additions.
    Identical rectangles are removed from rescue shortlist only (not from baseline).
    """
    pool_validate(cs);require(type(budget)==int and budget>=1 and type(pair_budget)==int and pair_budget>=0,'BAD_BUDGET')
    base=sorted((c for c in cs if c['role']=='baseline'),key=lambda c:(c['confidence'],c['id']))
    res=sorted((c for c in cs if c['role']=='rescue'),key=lambda c:(-c['confidence'],c['id']))
    chosen_b=base[:budget]; chosen_r=[]; seen={tuple(c['box']) for c in base}
    for c in res:
        if tuple(c['box']) not in seen:
            chosen_r.append(c);seen.add(tuple(c['box']))
        if len(chosen_r)>=budget:break
    selected=chosen_b+chosen_r;links={}
    for r in chosen_r:
        for c in base+chosen_r:
            if r['id']!=c['id'] and inter(r['box'],c['box'])>0:
                links[edge(r['id'],c['id'])]=iou(r['box'],c['box'])
    pairs=[list(k) for k in sorted(links,key=lambda k:(-links[k],k))[:pair_budget]]
    return {'selected':[c['id'] for c in selected],'pairs':pairs,'all_overlap_pairs':[list(k) for k in sorted(links)]}

def decide(scores,states=STATES):
    """Three cyclic rotations: each state appears at each label once.
    Exact ties abstain; probabilities are not calibrated correctness estimates.
    """
    n=len(states);require(len(scores)==n,'ROTATION_COUNT');terms={s:[] for s in states}
    for i,z in enumerate(scores):
        require(len(z)==n and all(math.isfinite(v) for v in z),'NONFINITE_LOGITS')
        shift=max(z);norm=shift+math.log(sum(math.exp(v-shift) for v in z))
        for j,v in enumerate(z):terms[states[(i+j)%n]].append(v-norm)
    total={s:math.fsum(v)/n for s,v in terms.items()}
    m=max(total.values());w=[s for s,v in total.items() if v==m]
    return (w[0] if len(w)==1 else 'UNRESOLVED'),total

def dual(a,b):return 'TARGET' if (a,b)==('YES','YES') else 'NON_TARGET' if (a,b)==('NO','NO') else 'UNRESOLVED'
