"""Original synthetic diagrams and manually authored evidence, NOT model outputs."""
from PIL import Image, ImageDraw
from fqie.evidence import plan_candidates
from fqie.reconciliation import key, infer
from fqie.joint import active_schedule, project

CASES = ['3 apples — duplicate + missed object + wrong category', 'Absent target — two wrong detections', 'Conflicting relations — no transitive merge']

def _c(id, box, conf, role='baseline'):
    return dict(id=id,box=list(map(float,box)),confidence=conf,role=role)

def _fruit(d, cx, cy, color):
    d.ellipse((cx-47,cy-47,cx+47,cy+47), fill=color, outline='#742d24', width=2)
    d.line((cx,cy-42,cx+5,cy-60),fill='#604731',width=5)
    d.ellipse((cx+3,cy-62,cx+25,cy-48),fill='#4b8d50')

def example(case, method):
    im=Image.new('RGB',(720,400),'#f5f0e8');d=ImageDraw.Draw(im)
    d.text((20,20),'SYNTHETIC TEACHING EXAMPLE — NOT MODEL OUTPUT',fill='#374151')
    if case==CASES[0]:
        for x in (140,220,410):_fruit(d,x,190,'#d75048')
        _fruit(d,580,190,'#f2a83b')
        cs=[_c('N1',[91,140,190,240],.88),_c('N2',[361,140,460,240],.81),_c('N3',[531,140,630,240],.58),_c('R1',[95,136,195,239],.87,'rescue'),_c('R2',[171,140,270,240],.80,'rescue')]
        unary={c['id']:('NON_TARGET' if c['id']=='N3' else 'TARGET') for c in cs}
        rel={key('N1','R1'):'SAME',key('N1','R2'):'DIFFERENT',key('R1','R2'):'DIFFERENT'}
        partition='AB_C'  # sorted N1 R1 R2
        query='apple'
    elif case==CASES[1]:
        for x in (180,470):_fruit(d,x,190,'#f2a83b')
        cs=[_c('N1',[130,140,230,240],.61),_c('N2',[420,140,520,240],.52)]
        unary={'N1':'NON_TARGET','N2':'NON_TARGET'};rel={};partition=None;query='apple'
    elif case==CASES[2]:
        for x in (140,220):_fruit(d,x,190,'#d75048')
        cs=[_c('N1',[91,140,190,240],.88),_c('R1',[100,136,207,239],.87,'rescue'),_c('R2',[171,140,270,240],.80,'rescue')]
        unary={c['id']:'TARGET' for c in cs}
        rel={key('N1','R1'):'SAME',key('N1','R2'):'DIFFERENT',key('R1','R2'):'SAME'}
        partition='AB_C';query='apple'
    else:raise ValueError('Unknown example')
    p=plan_candidates(cs);assert set(rel)=={key(*x) for x in p['pairs']}
    units=active_schedule(cs,unary,p) if method=='jier' else []
    if method=='jier':
        for u in units:rel.update(project(u,partition))
    z=infer(cs,unary,rel)
    cost=3*len(p['pairs'])-sum(3 for u in units if u['kind']=='triangle')
    return im,{'schema':'c3-demo-evidence-v1','origin':'synthetic-manual-evidence','method':method,'query':query,'pool':cs,'unary':unary,'relations':[dict(a=a,b=b,state=v) for (a,b),v in sorted(rel.items())],**z,'illustrative_identity_calls':cost,'illustrative_pairwise_calls':3*len(p['pairs']),'illustrative_joint_units':units}
