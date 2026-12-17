"""Exercise actual bridge orchestration against fake frozen runtime stages."""
import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "port_stage/runtime_bridge/selected_web_pipeline.py"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.deploy=root/"port_stage"
        self.private=self.deploy/"runtime_bridge"
        self.sessions=self.private/"generalized_sessions"
        self.sessions.mkdir(parents=True)
        self.session=self.sessions/"e84_fixture"; self.session.mkdir()
        self.job=root/"website_v22/jobs"/("c"*32); self.job.mkdir(parents=True)
        self.image=self.job/"input.png"; self.image.write_bytes(b"fixture")
        self.meta={"request_id":self.job.name,"query":"apples","image_sha256":self.sha(self.image),
                   "status":"RUNNING","selected_method":"unicount_v2","native_profile":"stable"}
        self.config=root/"config.json";self.write(self.config,{"official_countgd":{"protocol_sha256":"protocol"}})
        self.request={"query_id":"fixture-q","query_text":"apples","image_sha256":self.sha(self.image)}
        self.base={"count":3,"detector_protocol_sha256":"protocol"}
        self.gate_count=3
        self.stages=[];self.native_runners=[];self.finish_count=0;self.skip_trace=False
        self.bridge=SimpleNamespace(
            DEPLOY=self.deploy, PRIVATE=self.private, PRIVATE_WORK=self.deploy/"runtime_fixed/WORK",
            NF4_HASH=self.sha(self.image), NATIVE_RUNNER=self.private/"ws165_runtime_fix.py",
            sha=self.sha, require_direct_gpu152=lambda:None,
        )
        self.bridge.NATIVE_RUNNER.touch()
        self.bridge.PRIVATE_WORK.mkdir(parents=True)
        (self.bridge.PRIVATE_WORK/"native_smoke.lock").touch()
        self.runner=self.bridge.NATIVE_RUNNER
        here=root/"frozen";here.mkdir()
        (here/"e84_qwen_4bit_pilot.py").write_bytes(self.image.read_bytes())
        self.bridge.rt=SimpleNamespace(preflight=lambda:None, HERE=here, load=self.load)
        def read_stage(session,stage):
            assert session==self.session and stage in self.stages
            return self.base if stage=="baseline" else ({"count":self.gate_count} if stage=="gate" else {})
        self.bridge.g=SimpleNamespace(request=lambda session:self.request,read_stage=read_stage,
            receipt_path=lambda session,stage:session/(stage+".json"),create_session=lambda args:self.session,
            finish=self.finish)
        self.bridge.run_stage=self.run_stage
        spec=importlib.util.spec_from_file_location("selected_web_pipeline_test",PATH)
        self.module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{"unicount_ws165_live":self.bridge}):
            spec.loader.exec_module(self.module)
        self.stack=contextlib.ExitStack();self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.dict(os.environ,{"CONFIG":str(self.config)}))

    @staticmethod
    def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    @staticmethod
    def write(path,data):Path(path).write_text(json.dumps(data))
    @staticmethod
    def load(path):return json.loads(Path(path).read_text())

    def run_stage(self,session,stage,fd):
        self.assertEqual(session,self.session)
        self.stages.append(stage)
        self.write(session/(stage+".json"),{"wall_seconds":1})
        if stage=="native":
            self.native_runners.append(self.bridge.NATIVE_RUNNER.name)
            if self.bridge.NATIVE_RUNNER.name=="p23_web_native.py" and not self.skip_trace:
                (self.job/"p23_native_trace.jsonl").write_text(
                    json.dumps({"stage":"encode","resident_hits":0})+"\n"+
                    json.dumps({"stage":"infer","resident_hits":1})+"\n")

    def finish(self,session):
        self.finish_count+=1
        self.write(session/"final_result.json",{
            "status":"E8_GENERALIZED_COMPLETE","full_pipeline_complete":True,"gt_used":False,
            "image_sha256":self.meta["image_sha256"],"query_text":self.meta["query"],
            "final_unicount_count":self.gate_count,"completed_stage_seconds":len(self.stages),
            "route":"KEEP_BASELINE","native_executed":"native" in self.stages,
            "stage_wall_seconds":dict.fromkeys(self.stages,1)})

    def baseline(self):
        self.module.run_baseline(self.job,self.image,self.meta)
        r=self.load(self.job/"baseline_response.json")
        self.assertEqual(r["method"],"baseline")
        self.assertEqual(r["count"],3)
        self.assertEqual(self.stages,["baseline"])

    def test_baseline_only_does_not_run_other_stages(self):self.baseline()

    def test_stable_reuses_baseline(self):
        self.baseline()
        self.module.run_selected(self.job,self.image,self.meta,"unicount_v2")
        self.assertEqual(self.stages,["baseline","acquire","feedback","gate","thu","native"])
        self.assertEqual(self.native_runners,["ws165_runtime_fix.py"])
        r=self.load(self.job/"selected_response.json")
        self.assertTrue(r["shared_baseline"])
        self.assertEqual(r["native_profile_effective"],"stable")

    def test_gate_diff_preserves_original_early_exit(self):
        self.baseline()
        self.meta["native_profile"]="p23"
        self.gate_count=5
        self.module.run_selected(self.job,self.image,self.meta,"unicount_v2")
        self.assertEqual(self.stages,["baseline","acquire","feedback","gate"])
        self.assertEqual(self.load(self.job/"selected_response.json")["native_profile_effective"],"not_used")

    def test_p23_only_changes_native_runner(self):
        self.baseline()
        self.meta["native_profile"]="p23"
        self.module.run_selected(self.job,self.image,self.meta,"unicount_v2")
        self.assertEqual(self.stages,["baseline","acquire","feedback","gate","thu","native"])
        self.assertEqual(self.native_runners,["p23_web_native.py"])
        self.assertEqual(self.bridge.NATIVE_RUNNER,self.runner)
        self.assertEqual(self.load(self.job/"selected_response.json")["native_profile_effective"],"p23")

    def test_missing_p23_trace_fails_not_fallback(self):
        self.baseline()
        self.meta["native_profile"]="p23";self.skip_trace=True
        with self.assertRaises(RuntimeError):
            self.module.run_selected(self.job,self.image,self.meta,"unicount_v2")
        self.assertFalse((self.job/"selected_response.json").exists())
        self.assertEqual(self.bridge.NATIVE_RUNNER,self.runner)

    def test_thu_cpu_path_no_unicount_stages(self):
        self.baseline()
        self.meta["selected_method"]="thu"
        def c1(session,output):
            self.write(output,{"schema":"C1_STANDALONE_LIVE_DEMO_V1","gt_used":False,
                "image_sha256":self.meta["image_sha256"],"query":self.meta["query"],
                "query_id":self.request["query_id"],"baseline_count":3,"session":str(self.session),
                "baseline_seconds":1,"c1_seconds":2,"count":4})
        with patch.dict(sys.modules,{"c1_ws165_live":SimpleNamespace(compute_c1=c1)}), patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":""}):
            self.module.run_selected(self.job,self.image,self.meta,"thu")
        self.assertEqual(self.stages,["baseline"])
        self.assertEqual(self.load(self.job/"selected_response.json")["count"],4)

    def test_changed_receipt_rejected(self):
        self.baseline()
        p=self.job/"baseline_response.json";r=self.load(p);r["count"]=99;self.write(p,r)
        with self.assertRaises(AssertionError):self.module.run_selected(self.job,self.image,self.meta,"unicount_v2")
        self.assertEqual(self.stages,["baseline"])


if __name__=="__main__": unittest.main()
