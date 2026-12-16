import unittest
from itertools import combinations
from unittest.mock import patch
from fqie import joint
from fqie.reconciliation import infer, decode_pairs
from fqie.evidence import plan_candidates

def candidate(cid,role='baseline',score=.5,box=None):
    return {'id':cid,'role':role,'confidence':score,'box':box or [0.,0.,10.,10.]}

class JointTests(unittest.TestCase):
    def test_all_five_vertex_graphs(self):
        es=list(combinations('abcde',2))
        for mask in range(1<<len(es)):
            edges=[e for i,e in enumerate(es) if mask>>i&1]
            units=joint.schedule_edges(edges)
            self.assertEqual(units,joint.schedule_edges(list(reversed(edges))))
            owned=[tuple(e) for u in units for e in u['owned_edges']]
            self.assertEqual(sorted(owned),sorted(edges))
            t=sum(u['kind']=='triangle' for u in units)
            cost=sum(3 if u['kind']=='pair' else 6 for u in units)
            self.assertEqual(3*len(edges)-cost,3*t)
    def test_projection(self):
        unit=joint.schedule_edges([('a','b'),('b','c'),('a','c')])[0]
        for state,groups in joint.PARTS.items():
            rel=joint.project(unit,state)
            self.assertEqual(sum(v=='SAME' for v in rel.values()),sum(len(g)*(len(g)-1)//2 for g in groups))
            cs=[candidate(k) for k in 'abc']
            self.assertEqual(infer(cs,{},rel)['count'],len(groups))
        self.assertEqual(set(joint.project(unit,joint.U).values()),{joint.U})
    def test_wedge_missing_edge(self):
        u=joint.schedule_edges([('a','b'),('b','c')])[0]
        rel=joint.project(u,'ABC')
        self.assertNotIn(('a','c'),rel)
        self.assertGreaterEqual(infer([candidate(k) for k in 'abc'],{},rel)['count'],2)
    def test_excluded_rescue(self):
        cs=[candidate('a'),candidate('b'),candidate('r','rescue')]
        plan={'pairs':[['a','r'],['b','r']]}
        self.assertEqual(joint.active_schedule(cs,{'r':'NON_TARGET'},plan),[])
    @patch('fqie.evidence.image_ref',return_value='mock')
    @patch('fqie.joint.score')
    def test_mocked_joint_pipeline(self,score,ref):
        calls=[]
        def fake_score(lm,ref,prompt,letters):
            # ABC occurs in option positions 0,5,4,3,2,1.
            i=len(calls)%6; j=(-i)%6; calls.append(prompt)
            return {'status':'VALID','answer':letters[j],'logits':[5. if k==j else 0. for k in range(6)]}
        score.side_effect=fake_score
        class LM:
            calls=0
            def gen(self,*args):
                self.calls+=1; return {'raw':'yes','tokens':1,'limit':8}
            def judge(self,*args):
                self.calls+=3; return {'state':'DIFFERENT'}
        cs=[candidate('a'),candidate('b',box=[1.,1.,11.,11.]),candidate('r','rescue',box=[2.,2.,12.,12.])]
        plan=plan_candidates(cs)
        self.assertEqual(len(plan['pairs']),2)
        z=joint.verify(LM(),'mock','apples',plan,{k:'token'+k for k in plan['encode']},cs)
        self.assertEqual(z['calls'],12)
        self.assertEqual(z['identity_cost'],{'pairwise_calls':0,'joint_calls':6,'original_pairwise_calls':6})
        self.assertEqual(len(calls),6)
        rel=decode_pairs(z,plan['pairs']);self.assertEqual(set(rel.values()),{'SAME'})
        self.assertNotIn(('a','b'),rel)
        self.assertGreaterEqual(infer(cs,{k:v['state'] for k,v in z['unary'].items()},rel)['count'],2)
    @patch('fqie.joint.score',return_value={'status':'INVALID','answer':'','logits':None})
    def test_invalid_rotations(self,_):
        self.assertEqual(joint.acquire(None,'mock','q',dict(A='a',B='b',C='c'))['state'],joint.U)

if __name__=='__main__':unittest.main()
