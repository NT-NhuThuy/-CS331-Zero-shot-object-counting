import unittest
from unittest.mock import patch
from fqie.policy import select, dual, decide
from fqie.recovery import bounded_pool, tile_bounds
from fqie.evidence import plan_candidates, verify, strict_yes
from fqie.reconciliation import infer, decode_pairs
from fqie.region_encoder import pixel_bounds_from_xyxy, native_region_token

def c(k,role='baseline',score=.5,box=None):
    return dict(id=k,role=role,confidence=score,box=list(box or [0.,0.,10.,10.]))

class TestMethod(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(infer([],{},{}),{'instances':[],'count':0,'trace':{'rejected_native':[],'unresolved_native':[],'admitted_rescue':[],'withheld_rescue':[],'identity_groups':[],'representatives':[]}})
    def test_unknown_admission(self):
        cs=[c('a'),c('b'),c('r','rescue'),c('s','rescue')]
        z=infer(cs,{'a':'NON_TARGET','b':'UNRESOLVED','r':'UNRESOLVED','s':'TARGET'}, {})
        self.assertEqual(z['trace']['representatives'],['b','s'])
    def test_complete_link(self):
        cs=[c(k) for k in 'abc']; u={k:'TARGET' for k in 'abc'}
        self.assertEqual(infer(cs,u,{('a','b'):'SAME',('b','c'):'SAME'})['count'],2)
        self.assertEqual(infer(cs,u,{('a','b'):'SAME',('b','c'):'SAME',('a','c'):'DIFFERENT'})['count'],2)
        self.assertEqual(infer(cs,u,{('a','b'):'SAME',('b','c'):'SAME',('a','c'):'SAME'})['count'],1)
    def test_ambiguous_groups(self):
        cs=[c(k) for k in 'abc']; self.assertEqual(infer(cs,{}, {('a','c'):'SAME',('b','c'):'SAME'})['count'],3)
    def test_native_priority(self):
        cs=[c('z',score=.1),c('a','rescue',score=.99)]; self.assertEqual(infer(cs,{'a':'TARGET'},{('a','z'):'SAME'})['trace']['representatives'],['z'])
    def test_shortlist(self):
        cs=[c('a'),c('b',box=[20.,20.,30.,30.]),c('r','rescue',.99),c('s','rescue',.8,[1.,1.,11.,11.]),c('t','rescue',.7,[2.,2.,12.,12.]),c('u','rescue',.6,[3.,3.,13.,13.])]
        bounded=bounded_pool(cs,2); self.assertEqual({x['id'] for x in bounded},{'a','b','s','t'}); p=plan_candidates(bounded); self.assertEqual(set(p['unary']),{'a','b','s','t'}); self.assertTrue(all('s' in pair or 't' in pair for pair in p['pairs'])); self.assertLessEqual(len(p['pairs']),4)
    def test_yes_strict(self):
        self.assertEqual(strict_yes({'tokens':2,'limit':8,'raw':'<think></think>yes'}),'YES'); self.assertEqual(strict_yes({'tokens':8,'limit':8,'raw':'yes'}),'UNKNOWN'); self.assertEqual(dual('YES','NO'),'UNRESOLVED')
    def test_rotations(self):
        self.assertEqual(decide([[2.,0.,0.],[0.,0.,2.],[0.,2.,0.]],('SAME','DIFFERENT','UNRESOLVED'))[0],'SAME');self.assertEqual(decide([[0.]*3]*3)[0],'UNRESOLVED')
    def test_pair_validation(self):
        self.assertEqual(decode_pairs({'pairs':{'a\x1fb':{'state':'SAME'}}},[['a','b']]),{('a','b'):'SAME'})
        with self.assertRaises(RuntimeError):decode_pairs({'pairs':{}},[['a','b']])
    def test_pixel_geometry(self):
        self.assertEqual(pixel_bounds_from_xyxy([.1,.2,9.4,9.9],10,10),(0,0,10,10));self.assertEqual(len(tile_bounds(100,100)),4);self.assertEqual(native_region_token(0,255),'<|mt_start|><|mt_0000|><|mt_0511|><|mt_end|>')
    @patch('fqie.evidence.image_ref',return_value='fake-image-ref')
    def test_mocked_evidence_pipeline(self,_):
        class FakeLM:
            calls=0
            def gen(self,ref,prompt,n):
                self.calls+=1; return {'raw':'yes','tokens':1,'limit':n}
            def judge(self,ref,prompt,states,descriptions):
                self.calls+=3; self.last=(ref,prompt,states,descriptions); return {'state':'SAME'}
        cs=[c('a'),c('r','rescue',.8,[1.,1.,11.,11.])]; p=plan_candidates(cs); lm=FakeLM(); ev=verify(lm,'mock.jpg','apples',p,{'a':'tokA','r':'tokR'}); self.assertEqual(ev['calls'],7);self.assertIn('same specific physical instance',lm.last[1]); z=infer(cs,{k:v['state'] for k,v in ev['unary'].items()},decode_pairs(ev,p['pairs'])); self.assertEqual(z['count'],1);self.assertNotIn('arms',z)
if __name__=='__main__':unittest.main()
