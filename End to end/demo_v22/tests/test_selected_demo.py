"""CPU-only contract tests. All model outputs here are explicit test fixtures."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import urllib.request
from http.server import ThreadingHTTPServer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "website_v22"))
import app
import worker
from demo_contract import KEYS, requested_keys, validate_selection, selection


class SelectionTests(unittest.TestCase):
    def test_requested(self):
        for method in ("unicount_v2", "thu", "loc", "thuy"):
            self.assertEqual(requested_keys(method), ("baseline", method))
        self.assertEqual(requested_keys("all"), KEYS)
        self.assertEqual(selection({}), ("all", "stable"))
        self.assertEqual(validate_selection("unicount_v2", "p23"), ("unicount_v2", "p23"))

    def test_reject_invalid(self):
        for method, profile in (("baseline", "stable"), ("thu", "p23"), ("all", "p23"),
                                ("xxx", "stable"), ("unicount_v2", "unknown")):
            with self.subTest(method=method, profile=profile):
                with self.assertRaises(ValueError):
                    validate_selection(method, profile)


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.new = Path(self.tmp.name)
        self.web = self.new / "website_v22"
        self.rid = "a"*32
        self.folder = self.web / "jobs" / self.rid
        self.folder.mkdir(parents=True)
        self.session = self.new / "port_stage/runtime_bridge/generalized_sessions/e84_test"
        self.session.mkdir(parents=True)
        self.image = self.folder / "input.png"
        self.image.write_bytes(b"test bytes")
        self.calls = []
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(worker, "WEB", self.web))
        self.stack.enter_context(patch.object(worker, "NEW", self.new))
        self.stack.enter_context(patch.object(sys, "argv", ["worker.py", str(self.folder)]))
        self.stack.enter_context(patch.dict(os.environ, {"UNICOUNT_RESUME_RID": ""}))
        self.stack.enter_context(patch("sys.stdout", new_callable=io.StringIO))
        self.stack.enter_context(patch.object(worker, "execute", side_effect=self.fake_execute))

    def init(self, method, profile="stable"):
        self.meta = {"request_id": self.rid, "query": "test",
                     "image_sha256": worker.sha(self.image), "started_at": 0,
                     "status":"RUNNING", "stage":"ACCEPTED",
                     "selected_method": method, "native_profile": profile,
                     "results": {k: {**app.empty(), "status": "WAITING" if k in requested_keys(method) else "SKIPPED"} for k in KEYS}}
        worker.save(self.folder / "job.json", self.meta)

    def read(self):
        return worker.load(self.folder / "job.json")

    def receipt(self, method):
        d = {"schema": "unicount.gpu152.selected.v1", "status": "COMPLETE",
             "request_id": self.rid, "query": self.meta["query"],
             "image_sha256": self.meta["image_sha256"], "query_id": "query-test",
             "detector_protocol_sha256": "locked-fixture", "method": method,
             "session": str(self.session), "gt_used": False, "count": 3, "runtime_seconds": 1.0}
        if method != "baseline":
            d.update(count=2, runtime_seconds=2.0, shared_baseline=True)
        if method == "unicount_v2":
            d.update(route="KEEP_BASELINE", native_profile_requested=self.meta["native_profile"],
                     native_profile_effective="p23" if self.meta["native_profile"] == "p23" else "stable")
        return d

    def fake_execute(self, cmd, log, limit, fds):
        self.calls.append((Path(cmd[1]).name, cmd[2]))
        if Path(cmd[1]).name == "run_selected_web.sh":
            phase = cmd[2]
            if phase != "baseline":
                assert self.read()["results"]["baseline"]["status"] == "COMPLETE"
            path = self.folder / ("baseline_response.json" if phase == "baseline" else "selected_response.json")
            worker.save(path, self.receipt(phase))
        elif Path(cmd[1]).name == "run_member_web.sh":
            method = cmd[2]
            assert self.read()["results"]["baseline"]["status"] == "COMPLETE"
            output = Path(cmd[cmd.index("--work")+1])
            output.mkdir()
            worker.save(output / "response.json", dict(status="COMPLETE", method=method,
                request_id=self.rid, image_sha256=self.meta["image_sha256"], query=self.meta["query"],
                count=7, startup_seconds=2, inference_seconds=1, evidence="fixture",
                gpu_only_verified=True, effective_policy="resident"))
        elif Path(cmd[1]).name == "run_group_a_web.sh":
            evidence = self.new / "runs" / "group_a.fixture"
            evidence.mkdir(parents=True)
            log.write_text("EVIDENCE DIRECTORY: "+str(evidence)+"\n")
            worker.save(evidence / "group_a_result.json", dict(
                status="COMPLETED_LIVE", image_sha256=self.meta["image_sha256"],
                query=self.meta["query"], gt_used=False, shared_fresh_baseline=True,
                counts={"countgd_baseline":3, "unicount_v2":2, "thu":3},
                baseline_seconds=1, c1_seconds=1, unicount_completed_stage_seconds=2,
                unicount_route="KEEP_BASELINE"))
        else:
            raise AssertionError(cmd)
        return 3.0

    def check_pair(self, method, profile="stable"):
        self.init(method, profile)
        worker.main()
        d = self.read()
        self.assertEqual(d["status"], "COMPLETE", d)
        self.assertEqual(d["results"]["baseline"]["count"], 3)
        self.assertEqual(d["results"][method]["status"], "COMPLETE")
        self.assertEqual({k for k,v in d["results"].items() if v["status"]=="COMPLETE"}, {"baseline", method})
        self.assertEqual({k for k,v in d["results"].items() if v["status"]=="SKIPPED"}, set(KEYS)-{"baseline", method})
        expected = "run_selected_web.sh" if method in ("unicount_v2","thu") else "run_member_web.sh"
        self.assertEqual(self.calls, [("run_selected_web.sh","baseline"),(expected,method)])
        return d

    def test_unicount_stable(self): self.check_pair("unicount_v2")
    def test_unicount_p23(self):
        d=self.check_pair("unicount_v2","p23")
        self.assertEqual(d["results"]["unicount_v2"]["native_profile_effective"],"p23")
    def test_thu(self): self.check_pair("thu")
    def test_loc(self): self.check_pair("loc")
    def test_thuy(self): self.check_pair("thuy")

    def test_legacy_all(self):
        self.init("all")
        self.meta.pop("selected_method"); self.meta.pop("native_profile")
        worker.save(self.folder / "job.json",self.meta)
        # Legacy member execution begins after the group A record is published.
        worker.main()
        self.assertEqual(self.read()["status"],"COMPLETE")
        self.assertEqual(len(self.calls),3)

    def test_selected_failure_preserves_baseline(self):
        self.init("unicount_v2", "p23")
        def execute(cmd, *args):
            if cmd[2] == "baseline": return self.fake_execute(cmd, *args)
            raise RuntimeError("experimental native failed")
        with patch.object(worker,"execute", side_effect=execute):
            worker.main()
        d=self.read()
        self.assertEqual(d["status"],"PARTIAL")
        self.assertEqual(d["results"]["baseline"]["status"],"COMPLETE")
        self.assertEqual(d["results"]["unicount_v2"]["status"],"FAILED")
        self.assertEqual(len(self.calls),1)

    def test_preflight_retry_only(self):
        log=self.folder/"blocked.log"; out=self.folder/"output"
        calls=[]
        def execute(*args):
            calls.append(1)
            if len(calls)==1:
                log.write_text("BLOCKED_RESOURCE\n")
                raise RuntimeError("Method failed: exit=2, log=blocked.log")
            return 1.0
        states=[]
        with patch.object(worker,"execute",side_effect=execute), patch.object(worker.time,"sleep"):
            self.assertEqual(worker.retry_selected([],log,1,(),out,lambda:states.append("wait"),lambda:states.append("run")),1)
        self.assertEqual(states,["wait","run"])
        self.assertEqual(len(calls),2)

    def test_no_retry_after_output(self):
        log=self.folder/"blocked.log"; log.write_text("BLOCKED_RESOURCE\n")
        out=self.folder/"output"; out.touch()
        with patch.object(worker,"execute",side_effect=RuntimeError("exit=2, blocked")) as fake:
            with self.assertRaises(RuntimeError):
                worker.retry_selected([],log,1,(),out,lambda:None,lambda:None)
        self.assertEqual(fake.call_count,1)


class HttpTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name); jobs=root/"jobs"; jobs.mkdir(); (root/"locks").mkdir()
        self.stack=contextlib.ExitStack(); self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(app,"JOBS",jobs))
        self.stack.enter_context(patch.object(app,"NEW",root))
        self.spawn=self.stack.enter_context(patch.object(app.subprocess,"Popen"))
        self.spawn.return_value.wait.return_value=0
        self.server=ThreadingHTTPServer(("127.0.0.1",0),app.Handler)
        self.thread=threading.Thread(target=self.server.serve_forever,daemon=True);self.thread.start()
        self.addCleanup(self.server.shutdown);self.addCleanup(self.server.server_close)
        from PIL import Image
        buf=io.BytesIO();Image.new("RGB",(2,2)).save(buf,format="PNG");self.image=buf.getvalue()
        self.base=f"http://127.0.0.1:{self.server.server_port}"

    def post(self, rid="b"*32, **kwargs):
        q=urllib.parse.urlencode({"request_id":rid,"query":"apple",**kwargs})
        req=urllib.request.Request(self.base+"/jobs?"+q,data=self.image,method="POST")
        try:
            with urllib.request.urlopen(req,timeout=5) as r: return r.status,json.load(r)
        except urllib.error.HTTPError as e: return e.code,json.load(e)

    def test_selection_persist_and_conflict(self):
        self.assertEqual(self.post(method="thu")[0],202)
        with urllib.request.urlopen(self.base+"/jobs/"+"b"*32,timeout=5) as r: d=json.load(r)
        self.assertEqual(d["selected_method"],"thu")
        self.assertEqual(d["methods"]["loc"]["status"],"SKIPPED")
        self.assertEqual(self.post(method="loc")[0],409)
        self.assertEqual(self.post(method="thu")[0],202)
        self.assertEqual(self.spawn.call_count,1)

    def test_invalid_profile(self):
        self.assertEqual(self.post(method="thu",native_profile="p23")[0],400)
        self.assertEqual(self.post(method="bogus")[0],400)
        self.assertEqual(self.spawn.call_count,0)


if __name__ == "__main__":
    unittest.main()
