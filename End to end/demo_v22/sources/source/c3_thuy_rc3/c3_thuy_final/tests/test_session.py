import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from c3_thuy_final import session


class FakeWorker:
    created=[]
    empty=False
    fail=False
    def __init__(self, stage, exe, env):
        self.stage=stage; self.exe=exe; self.env=env; self.calls=[]; self.closed=False
        self.created.append(self)
    def call(self, work):
        self.calls.append(work)
        job=json.loads((work/'job.json').read_text())
        assert Path(job['image']).is_file() and job['arm']=='batched' and job['method']=='fqie'
        if self.fail and self.stage=='verify': raise RuntimeError('mock GPU failure')
        pool=[] if self.empty else [{'id':'n1','role':'baseline','box':[1,2,3,4],'confidence':.9}]
        if self.stage=='detect': session._write(work/'pool.json',pool)
        if self.stage=='encode': session._write(work/'encode_profile.json',{'candidates':len(pool)})
        if self.stage=='verify':
            session._write(work/'result.json',{'count':len(pool),'instances':pool,'generation':{'calls':len(pool)}})
            session._write(work/'verify_profile.json',{'generation':{'calls':len(pool)}})
        return {'stage':self.stage,'work':str(work)}
    def close(self): self.closed=True


class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name); (self.root/'deps').mkdir(); (self.root/'target').touch()
        (self.root/'python').symlink_to(self.root/'target')
        self.cfg=self.root/'local.json'; self.cfg.write_text(json.dumps({k:'python' if k.endswith('_python') else 'deps' for k in session.KEYS}))
        self.img=self.root/'image.png'; self.img.write_bytes(b'mock image bytes')
        FakeWorker.created=[]; FakeWorker.empty=False; FakeWorker.fail=False
        p=patch.object(session,'_Worker',FakeWorker); p.start(); self.addCleanup(p.stop)
    def service(self):
        z=session.PersistentFQIE(self.cfg,self.root/'work',verifier_pythonpath=self.root/'deps'); self.addCleanup(z.close); return z
    def test_core_integrity(self): session.verify_core()
    def test_not_ready(self):
        with self.assertRaisesRegex(RuntimeError,'not ready'): self.service().predict(self.img,'cat')
    def test_residency_and_distinct_requests(self):
        svc=self.service(); warm=svc.start(self.img,'cat'); a=svc.predict(self.img,'cat'); b=svc.predict(self.img,'dog')
        self.assertTrue(svc.ready); self.assertEqual(len(FakeWorker.created),3)
        self.assertEqual([len(w.calls) for w in FakeWorker.created],[3,3,3])
        self.assertEqual([w.stage for w in FakeWorker.created],['detect','encode','verify'])
        self.assertEqual(len({warm['work_dir'],a['work_dir'],b['work_dir']}),3)
        self.assertEqual(a['image_sha256'],session._sha(self.img)); self.assertEqual(a['count'],1)
        self.assertEqual(b['query'],'dog'); self.assertEqual(a['schema'],'fqie-v3-live-v1')
        self.assertEqual(FakeWorker.created[0].exe,str(self.root/'python'))
        self.assertEqual(FakeWorker.created[0].env['PYTHONPATH'],str(session.CORE))
        self.assertEqual(FakeWorker.created[1].env['FQIE_BATCH_SIZE'],'8')
        svc.close(); self.assertTrue(all(w.closed for w in FakeWorker.created))
    def test_empty_warmup_fails_closed(self):
        svc=self.service(); FakeWorker.empty=True
        with self.assertRaisesRegex(RuntimeError,'WARMUP_EMPTY'): svc.start(self.img,'cat')
        self.assertFalse(svc.ready); self.assertTrue(all(w.closed for w in FakeWorker.created))
    def test_empty_request_after_warmup_valid(self):
        svc=self.service();svc.start(self.img,'cat');FakeWorker.empty=True
        self.assertEqual(svc.predict(self.img,'cat')['count'],0);self.assertTrue(svc.ready)
    def test_worker_failure_invalidates_session(self):
        svc=self.service();svc.start(self.img,'cat');FakeWorker.fail=True
        with self.assertRaisesRegex(RuntimeError,'mock GPU failure'):svc.predict(self.img,'cat')
        self.assertFalse(svc.ready);self.assertTrue(all(w.closed for w in FakeWorker.created))
    def test_batch_size_invalid(self):
        with self.assertRaises(ValueError):session.PersistentFQIE(self.cfg,self.root/'work',verifier_pythonpath=self.root/'deps',batch_size=0)
