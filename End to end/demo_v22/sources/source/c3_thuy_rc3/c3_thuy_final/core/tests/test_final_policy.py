import unittest, random
from collections import Counter
from itertools import combinations
from fqie.final_policy import global_partition,geometry_budget,apply
from fqie.policy import edge,inter
from fqie.decision_controller import controller,prompts
from fqie.batch_reasoning import two_wave,acquired_native_whole
from fqie.evidence import strict_yes,plan_candidates


def candidate(i,b,confidence=.5,role='baseline'):
    return {'id':i,'role':role,'box':list(b),'confidence':confidence}


def complete_partitions(xs):
    if not xs:
        yield []; return
    a=xs[0]
    for p in complete_partitions(xs[1:]):
        yield [[a]]+[list(g) for g in p]
        for j in range(len(p)):
            yield [([a]+g if k==j else list(g)) for k,g in enumerate(p)]


class FinalTests(unittest.TestCase):
    def test_global_against_bruteforce(self):
        rng=random.Random(100)
        for n in range(1,7):
            ids=list('ABCDEF'[:n]);cs=[candidate(i,(0,0,1,1)) for i in ids]
            for _ in range(30):
                rel={edge(a,b):rng.choice(('SAME','DIFFERENT','UNRESOLVED')) for a,b in combinations(ids,2)}
                pp=[p for p in complete_partitions(ids) if all(rel[edge(a,b)]=='SAME' for g in p for a,b in combinations(g,2))]
                m=min(map(len,pp)); opts=[{edge(a,b) for g in p for a,b in combinations(g,2)} for p in pp if len(p)==m]
                forced=set.intersection(*opts); _,groups,_=global_partition(cs,rel)
                self.assertEqual({edge(a,b) for g in groups for a,b in combinations(g,2)},forced)
                _,rev,_=global_partition(list(reversed(cs)),rel);self.assertEqual(groups,rev)
    def test_prefix_must_be_acquired(self):
        cs=[candidate('E',(0,0,2,2),.4),candidate('P',(0,0,3,3),.8),candidate('L',(8,8,9,9),.1),candidate('H',(10,10,11,11),.9)]
        u={i:{'semantic':'YES','whole':w,'whole_acquired':w is not None} for i,w in [('E','NO'),('P','YES'),('L',None),('H',None)]}
        self.assertEqual(geometry_budget(cs,u,allow_pending=True)['pending_required'],['L'])
        with self.assertRaisesRegex(ValueError,'CONFIDENCE_PREFIX'):geometry_budget(cs,u)
        u['L'].update(whole='NO',whole_acquired=True)
        self.assertEqual(geometry_budget(cs,u)['removed'],['L'])
    def test_missing_overlap_evidence_fails(self):
        cs=[candidate('A',(0,0,2,2)),candidate('B',(1,1,3,3))]
        u={i:{'semantic':'YES','whole':None,'whole_acquired':False} for i in ('A','B')}
        with self.assertRaisesRegex(ValueError,'OVERLAP_WHOLE'):geometry_budget(cs,u)
    def test_exact_lazy_geometry_and_calls(self):
        rng=random.Random(199);saved=0;checked=0
        for _ in range(400):
            cs=[]
            for i in range(9):
                x=rng.randrange(10);y=rng.randrange(10)
                cs.append(candidate(str(i),(x,y,x+2,y+2),rng.choice([.1,.4,.8]),'baseline' if i<7 else 'rescue'))
            p=plan_candidates(cs);tokens={i:'t'+str(rng.randrange(7)) for i in p['encode']};q='target'
            ans={prompt:{'raw':rng.choice(['yes','no','uncertain']),'tokens':1,'limit':8} for i in p['unary'] for prompt in prompts(tokens[i],q)}
            rel={edge(*e):rng.choice(['SAME','DIFFERENT','UNRESOLVED']) for e in p['pairs']}
            a=lambda i,j,p:ans[p];b=lambda i,j,p:rel[edge(i,j)]
            eager=controller(cs,p,tokens,q,a,b,strict_yes,native_whole=True)
            waves=[]
            def gm(qs):waves.extend(qs);return {s:ans[s] for s in qs}
            cache=two_wave(cs,p,tokens,q,gm,native_whole=True);extra=acquired_native_whole(cs,p,tokens,q,cache)
            calls=[]
            def au(i,j,prompt):calls.append(prompt);return cache[prompt]
            lazy=controller(cs,p,tokens,q,au,b,strict_yes,native_whole=extra)
            self.assertEqual(Counter(calls),Counter(waves));self.assertEqual(lazy['arms'],eager['arms']);self.assertEqual(lazy['pairs'],eager['pairs'])
            def result(z):return {'instances':z['arms']['F3_consolidated'],'groups':z['groups'],'count':len(z['groups']),'raw_evidence':{'controller':z}}
            for arm in ('wc','combined'):
                l=apply(result(lazy),arm);e=apply(result(eager),arm)
                self.assertEqual(l['instances'],e['instances']);self.assertEqual(l['groups'],e['groups']);self.assertEqual(l['c3_final']['wc']['budget'],e['c3_final']['wc']['budget']);self.assertEqual(l['c3_final']['wc']['removed'],e['c3_final']['wc']['removed'])
            saved+=eager['cost']['physical_unary_calls']-lazy['cost']['physical_unary_calls'];checked+=1
        self.assertEqual(checked,400);self.assertGreater(saved,0)
        print('SYNTHETIC_LAZY_WC_PARITY',checked,'saved_unary_calls',saved)
    def test_empty(self):
        z={'instances':[],'groups':[],'count':0,'raw_evidence':{}}
        for arm in ('global','wc','combined'):self.assertEqual(apply(z,arm)['count'],0)
    def test_protected_rescue_and_exact_budget_reference(self):
        rng=random.Random(205)
        for _ in range(150):
            cs=[];u={}
            for j in range(12):
                x,y=rng.randrange(7),rng.randrange(7);i=str(j)
                cs.append(candidate(i,(x,y,x+2,y+2),rng.random(),'baseline' if j<10 else 'rescue'))
                u[i]={'semantic':rng.choice(['YES','NO','UNKNOWN']),'whole':rng.choice(['YES','NO','UNKNOWN']),'whole_acquired':True}
            E=[c for c in cs if c['role']=='baseline' and u[c['id']]['semantic']=='YES' and u[c['id']]['whole']=='NO'];P=[c for c in cs if c['role']=='baseline' and u[c['id']]['semantic']=='YES' and u[c['id']]['whole']=='YES']
            k=0
            for c in E:
                b=c['box'];ov=[a['box'] for a in P if inter(b,a['box'])>0];ct=[a for a in ov if a[0]<=b[0] and a[1]<=b[1] and a[2]>=b[2] and a[3]>=b[3]]
                k+=int(len(ct)==1 or len(ov)==1)
            expected=[c['id'] for c in sorted(E,key=lambda c:(c['confidence'],c['id']))[:k]]
            self.assertEqual(geometry_budget(cs,u)['removed'],expected)

if __name__=='__main__':unittest.main()
