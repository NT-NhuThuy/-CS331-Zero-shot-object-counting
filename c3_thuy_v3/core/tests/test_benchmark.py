import unittest,tempfile,hashlib,json
from pathlib import Path
from benchmark import public_case,compare
from fqie.policy import save,sha
from fqie.stage_assets import assets_for_stage
from unittest.mock import patch

class BenchTests(unittest.TestCase):
    def test_public_manifest_locked_cost_stress_selection(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); image=root/'i.png';image.write_bytes(b'dummy'); h=sha(image)
            p=root/'UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS/FQIEPP_NATIVE_V2/inputs/mucca_final2_b2/public.json'
            rows=[dict(query_id=q,query='apples',image_path=str(image),image_sha256=h) for q in ('a','b')];save(p,rows)
            save(root/'FQIE/experiments/FQIE_FINAL2_MUCCA_V1/lock.json',dict(public_sha256=sha(p)))
            r=root/'FQIE/research/P5_DECISION_REASONING_V1/mucca/replay.json'
            save(r,dict(fresh_roster=['a','b'],per_query={'a':{'eager':{'physical_calls':2}},'b':{'eager':{'physical_calls':19}}}))
            save(r.with_name('replay.seal.json'),{'sha256':sha(r)})
            self.assertEqual(public_case(root,'mucca','auto'),(image,'apples','b'))
            image.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'IMAGE_CHANGED'):public_case(root,'mucca','auto')
    def test_acquired_pair_mismatch_fails_even_if_final_same(self):
        a=dict(generated=[],retained_native=['a'],admitted_rescue=['b'],groups=[['a'],['b']],instances=[{'id':'a'},{'id':'b'}],count=2,raw_evidence={'pairs':{'a\x1fb':{'state':'DIFFERENT'}}})
        b={**a,'raw_evidence':{'pair_receipts':[{'ids':['a','b'],'answer':{'state':'UNRESOLVED'}}]}}
        self.assertFalse(compare(a,b,[],[],{}, {},False)['pass'])
    def test_stage_assets_full_union_no_duplicate_hashing(self):
        cfg={'cycle_source':'/s','cycle_model':'/m','samtok_aux':'/a'}
        with patch('fqie.stage_assets.verify_files') as v:
            assets_for_stage(cfg,'encode',True);assets_for_stage(cfg,'verify',True)
            self.assertEqual(v.call_count,3)
            self.assertEqual(str(v.call_args_list[0].args[0]),'/s')
            self.assertEqual(str(v.call_args_list[1].args[0]),'/a')
            self.assertEqual(str(v.call_args_list[2].args[0]),'/m')
if __name__=='__main__':unittest.main()
