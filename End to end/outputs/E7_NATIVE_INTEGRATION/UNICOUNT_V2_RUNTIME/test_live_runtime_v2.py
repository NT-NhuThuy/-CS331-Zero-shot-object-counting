"""CPU tests for adapter logic; no checkpoints, no GPU, no dataset labels."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

# Tests run after installation or in a local copy of the supplied bundle.
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import live_runtime_v2 as rt
from decision_policy import decide
from adaptive_pipeline import run_query

class FakeV75:
    ns={'TRIGGER_BASELINE_MAX':3,'MIN_TILED':6}
    def __init__(self,n8,accepted):
        self.n8=n8; self.accepted=accepted; self.grids=[]
    def count_tiled(self,image,target,grid,callback):
        self.grids.append(grid)
        return [{}]*({4:8,8:self.n8,12:18}[grid])
    def live_gate(self,image,target,baseline,boxes):
        assert len(boxes['grid12']) == (18 if self.n8>=6 else 0)
        return {'gt_used':False,'rescue_accepted':self.accepted,'v75rep_count':15 if self.accepted else baseline,'qwen_logical_calls':2 if self.n8>=6 else 0}

class TestRuntime(unittest.TestCase):
    def test_above_trigger_preserves_v7(self):
        s=FakeV75(12,True)
        r=rt.loc_v75(s,None,'target',4,0,None)
        self.assertEqual(r['combined_count'],0); self.assertEqual(s.grids,[]); self.assertFalse(r['live_macro_executed'])
    def test_accepted_overrides_v7(self):
        s=FakeV75(12,True)
        r=rt.loc_v75(s,None,'target',3,0,None)
        self.assertEqual(r['combined_count'],15); self.assertEqual(s.grids,[4,8,12]); self.assertTrue(r['accepted'])
    def test_rejected_preserves_v7(self):
        s=FakeV75(12,False)
        r=rt.loc_v75(s,None,'target',3,1,None)
        self.assertEqual(r['combined_count'],1); self.assertEqual(s.grids,[4,8,12])
    def test_optional_grid(self):
        s=FakeV75(5,False)
        r=rt.loc_v75(s,None,'target',0,0,None)
        self.assertEqual(r['combined_count'],0); self.assertEqual(s.grids,[4,8]); self.assertEqual(r['qwen_logical_calls'],0)
    def test_early_exit(self):
        def forbidden(*args): raise AssertionError('Provider should not run')
        r=run_query({},baseline_provider=lambda *_:{'count':10,'gt_used':False},loc_provider=lambda *_:{'count':0,'gt_used':False},thu_provider=forbidden,native_provider=forbidden)
        self.assertEqual(r['count'],0); self.assertEqual(r['native_calls'],0); self.assertEqual(r['certification']['decision'],'ABSTAIN')
    def test_structural(self):
        r=run_query({},baseline_provider=lambda *_:{'count':20,'gt_used':False},loc_provider=lambda *_:{'count':20,'gt_used':False},thu_provider=lambda *_:{'clip_count':15.7,'joint_accepted':True,'gt_used':False},native_provider=lambda *_:{'count':20,'dual_yes':1,'native_calls':4,'strict_decision':'ABSTAIN','strict_count':None,'gt_used':False})
        self.assertEqual(r['count'],16); self.assertEqual(r['route'],'THU_JOINT_STRUCTURAL')
    def test_presence_guard(self):
        self.assertEqual(decide(77,77,75,0,0.0,False)['route'],'THU_PRESENCE_VETO')
        self.assertEqual(decide(77,77,75,1,0.0,False)['count'],75)
    def test_joint_feature_mapping(self):
        import numpy as np
        j=rt.JointStage.__new__(rt.JointStage); j.threshold=.22; j.hashes={}; j.models={}
        def features(g,s,a,n,v):
            self.assertEqual((g,s,a,n,v),([0,0],[.7,.8],[.6,.9],[2],[1.5])); return {'x':True}
        j.modules={'p14':{'features':features,'infer':lambda *args:{'Joint_V32':np.array([1.4]),'accepted':np.array([1])}},'p11':{'candidate':None,'apply_reliability':None}}
        f={'same_filter':True,'v4_status':'PASS','clip_cosine':.23,'per_candidate':{'b':{'v4_contribution':.8,'a3_score':.9},'a':{'v4_contribution':.7,'a3_score':.6}}}
        r=j.compute(f,[{'candidate_id':'a'},{'candidate_id':'b'}]); self.assertEqual(r['clip_count'],1.4); self.assertTrue(r['joint_accepted'])
        f['clip_cosine']=.21; self.assertEqual(j.compute(f,[{'candidate_id':'a'},{'candidate_id':'b'}])['clip_count'],0)
    def test_joint_empty_mapping(self):
        j=rt.JointStage.__new__(rt.JointStage); j.threshold=.22; j.hashes={}; j.models={}
        def features(g,s,a,n,v):
            self.assertEqual((g,s,a,n,v),([],[],[],[0],[0])); return {}
        j.modules={'p14':{'features':features,'infer':lambda *args:{'Joint_V32':[0.0],'accepted':[0]}},'p11':{'candidate':None,'apply_reliability':None}}
        r=j.compute({'same_filter':True,'v4_status':'EMPTY_GRAPH_NOT_APPLICABLE','clip_cosine':.3,'per_candidate':{}},[])
        self.assertEqual(r['clip_count'],0)
    def test_exact_extracted_functions(self):
        cls=rt.extract_def(rt.E7/'run_e7_full_resident_zero_v2.py','ResidentBackend',{})
        self.assertEqual(cls.__name__,'ResidentBackend')
        fn=rt.extract_def(rt.E7/'run_e7_full_integration_zero_v2.py','plan_with_feedback',{})
        self.assertEqual(fn.__name__,'plan_with_feedback')
    def test_original_sources(self):
        self.assertEqual(len(rt.check_sources()['files']),27)

if __name__=='__main__': unittest.main(verbosity=2)
