import unittest
from unittest.mock import patch
from types import SimpleNamespace
from test_shared import FakeLM,gen_input
from fqie.shared_compute import PrefixGenerate
from fqie.residency import Resident
class V2Tests(unittest.TestCase):
    @patch('importlib.metadata.version',return_value='5.16.1')
    def test_unset_or_disabled_cache_explicit_override(self,_):
        for value in (None,False,True):
            m=FakeLM();m.generation_config=SimpleNamespace(use_cache=value,num_beams=None,prefill_chunk_size=None,cache_implementation=None)
            native=m.generate;args=[]
            def capture(**kw):args.append(kw.get('use_cache'));return native(**kw)
            m.generate=capture;f=PrefixGenerate(m,True);f(**gen_input());f(**gen_input((13,14,15)))
            self.assertEqual(args,[True,True]);self.assertIs(m.generation_config.use_cache,value);self.assertEqual(f.hits,1)
            self.assertIs(f.stats()['original_use_cache'],value)
    def test_resident_detector_load_once(self):
        r=Resident();calls=[]
        def load():calls.append(1);return object()
        a=r.get_detector({'x':1},load);b=r.get_detector({'x':1},load);self.assertIs(a,b);self.assertEqual(calls,[1])
        with self.assertRaisesRegex(ValueError,'RESIDENT_CONFIG'):r.get_detector({'x':2},load)
    @patch('fqie.stage_assets.assets_for_stage',return_value={'ok':1})
    @patch('torch.cuda.synchronize')
    def test_resident_verifier_load_once(self,sync,validate):
        r=Resident();calls=[]
        def load(assets):calls.append(assets);return object()
        a,p=r.get({'x':1},'verify',load);b,q=r.get({'x':1},'verify',load)
        self.assertIs(a,b);self.assertEqual(len(calls),1);self.assertEqual(validate.call_count,1);self.assertFalse(p['resident_hit']);self.assertTrue(q['resident_hit']);self.assertEqual(q['asset_validation'],0.)
        with self.assertRaisesRegex(ValueError,'RESIDENT_CONFIG'):r.get({'x':1},'encode',load)
if __name__=='__main__':unittest.main()
