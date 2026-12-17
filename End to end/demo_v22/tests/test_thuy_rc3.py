import os, sys, unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch, MagicMock
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'website_v22'))
with patch.dict(os.environ, {'NEW':str(ROOT)}):
    import member_adapter as adapter
import thuy_rc3_adapter as bridge
class Integration(unittest.TestCase):
    def test_dispatch(self):
        with patch.dict(os.environ, {'THUY_METHOD_VERSION':'rc3'}), patch.object(bridge,'run_rc3',return_value={'method_version':'rc3'}) as run:
            self.assertEqual(adapter.run_c3(None,None,None)['method_version'],'rc3'); run.assert_called_once()
        with patch.dict(os.environ, {'THUY_METHOD_VERSION':'v3'}), patch.object(adapter,'run_c3_v3',return_value={'count':1}):
            self.assertEqual(adapter.run_c3(None,None,None)['method_version'],'v3')
        with patch.dict(os.environ, {'THUY_METHOD_VERSION':'bad'}):
            with self.assertRaises(ValueError): adapter.run_c3(None,None,None)
    def test_route_and_restore(self):
        sys.path.insert(0,str(ROOT/'sources/source/c3_thuy_rc3'))
        from c3_thuy_final import session
        from rc2_live import RC2
        from rc3_live import live_session
        session.verify_core()
        original=session._Worker; g=RC2.start.__globals__
        with patch('subprocess.Popen') as pop:
            with live_session():
                self.assertIs(g['_Worker'],session._Worker)
                g['_Worker']('verify','python',{})
                self.assertEqual(pop.call_args.args[0][-1],'--worker')
                g['_Worker']('encode','python',{})
                self.assertEqual(pop.call_args.args[0][-2:],['fqie.resident_worker','encode'])
            self.assertIs(g['_Worker'],original); self.assertIs(session._Worker,original)
    def test_response_and_cleanup(self):
        with tempfile.TemporaryDirectory() as t:
            w=Path(t); a=SimpleNamespace(query='cat',sha='abc')
            for n in ('warm','request'):
                (w/n).mkdir(); (w/n/'rc3_p3b_receipt.json').write_text('{}')
            service=MagicMock(); service.__enter__.return_value=service
            service.start.return_value={'work_dir':str(w/'warm'),'startup_wall_seconds':2}
            service.predict.return_value={'schema':'fqie-rc2-live-v1','global_before':{'origin':'fresh-neural-inference','warmup':False},'query':'cat','image_sha256':'abc','count':0,'instances':[],'detector_forwards':6,'work_dir':str(w/'request'),'request_wall_seconds':1}
            sys.path.insert(0,str(ROOT/'sources/source/c3_thuy_rc3'))
            import rc2_live,rc3_live
            from contextlib import nullcontext
            with patch.dict(os.environ,{'THUY_RC3_DEPS':'dummy'}), patch.object(rc2_live,'RC2',return_value=service), patch.object(rc3_live,'live_session',side_effect=nullcontext):
                z=bridge.run_rc3(a,w/'image',w,ROOT,ROOT/'sources/source',lambda p,x:None)
                self.assertEqual(z['count'],0); self.assertEqual(z['method_version'],'rc3'); service.__exit__.assert_called_once()
                (w/'request'/'rc3_p3b_receipt.json').unlink()
                with self.assertRaises(FileNotFoundError): bridge.run_rc3(a,w/'image',w,ROOT,ROOT/'sources/source',lambda p,x:None)
                self.assertEqual(service.__exit__.call_count,2)
if __name__=='__main__': unittest.main()
