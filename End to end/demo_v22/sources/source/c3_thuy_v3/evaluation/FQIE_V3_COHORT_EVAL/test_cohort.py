import unittest,tempfile,os,sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import cohort as c

class Tests(unittest.TestCase):
    def test_metrics(self):
        z=c.metrics([{'gt':2,'count':3,'tp':2},{'gt':0,'count':1,'tp':0},{'gt':1,'count':0,'tp':0}])
        self.assertEqual((z['tp'],z['fp'],z['fn'],z['ie']), (2,2,1,3));self.assertEqual(z['mae'],1);self.assertEqual(z['rmse'],1);self.assertEqual(z['absent_fpr'],1);self.assertEqual(z['present_falsezero'],.5)
    def test_no_absent(self):
        self.assertIsNone(c.metrics([{'gt':1,'count':1,'tp':1}])['absent_fpr'])
    def test_sealed_receipt(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);c.save(p/'result.json',{'count':0});r={'qid':'q','plan_sha256':'p','files':{'result.json':c.sha(p/'result.json')}};c.save(p/'receipt.json',r);self.assertEqual(c.receipt(p,'p','q'),r)
            with self.assertRaises(RuntimeError):c.receipt(p,'other','q')
            (p/'result.json').write_text('{}')
            with self.assertRaises(RuntimeError):c.receipt(p,'p','q')
    def test_no_overwrite(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/'x.json';c.save(p,{'a':1});c.save(p,{'a':1})
            with self.assertRaises(RuntimeError):c.save(p,{'a':2})
    def test_mock_end_to_end_resume_and_seal(self):
        from fqie.assets import KEYS
        with tempfile.TemporaryDirectory() as t:
            root=Path(t)/'FQIE';root.mkdir();out=root/'research/FQIE_V3_COHORT_EVAL/lvis';out.mkdir(parents=True);c.save(out/'local.json',{k:str(root/k) for k in KEYS})
            gt=root/'gt.json';c.save(gt,{'a':{'count':0,'boxes':[]},'b':{'count':0,'boxes':[]}})
            rows=[{'query_id':q,'image_sha256':q,'image_path':str(root/q),'query':'x'} for q in ('a','b')]
            old={'arms':{'F3_consolidated':[],'F1_unary':[],'F2_admission':[]},'trace':{'identity_groups':[]}}
            mu=SimpleNamespace(INPUT=root,core=SimpleNamespace(match_count=lambda *a:0),get=lambda stage,q:{'encode':{'tokens':{}},'verify':{'calls':0},'predict':old}[stage]);replay={'per_query':{q:{'lazy':{'physical_calls':0}} for q in ('a','b')}}
            ctx=(root,mu,{'gt_sha256':c.sha(gt)},rows,{q:{'candidates':[]} for q in ('a','b')},{},{},replay)
            def run(stage,work,resident=None):
                if stage=='encode':c.save(work/'tokens.json',{})
                else:c.save(work/'result.json',{'instances':[],'count':0,'groups':[],'raw_evidence':{},'retained_native':[],'admitted_rescue':[],'generation':{'calls':0,'generate_invocations':0}})
                c.save(work/(stage+'_profile.json'),{})
            cwd=Path.cwd();os.chdir(root)
            def invoke(stage,limit=0):
                with patch.object(sys,'argv',['cohort.py',stage,'lvis','--root',str(root),'--limit',str(limit)]):c.main()
            try:
                with patch.object(c,'context',return_value=ctx),patch('fqie.fast_worker.run',side_effect=run) as fn:
                    invoke('prepare');invoke('run',1)
                    with self.assertRaisesRegex(RuntimeError,'INCOMPLETE_COHORT'):invoke('eval')
                    invoke('run');invoke('run');self.assertEqual(fn.call_count,4);invoke('eval')
                    z=c.read(out/'evaluation.json');self.assertEqual(z['all_flags_equal'],2);self.assertEqual(z['scores']['50']['metrics']['V3']['mae'],0)
            finally:os.chdir(cwd)
if __name__=='__main__':unittest.main()
