"""Opt-in research API with a detector sidecar and the original RC1 workers."""
import subprocess
import time
from pathlib import Path
from common import HERE, load, require, by_id, digest
from c3_thuy_final.session import PersistentFQIE, _Worker, CORE
from support import reconcile

class CaptureWorker(_Worker):
    def __init__(self, exe, env):
        self.stage="detect"
        self.proc=subprocess.Popen([exe,"-B","-u",str(HERE/"capture.py"),"resident"],
                                   cwd=CORE,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                   stderr=None,text=True,encoding="utf-8",bufsize=1)

class TwoView(PersistentFQIE):
    def __init__(self,config,work_root,**kwargs):
        super().__init__(config,work_root,policy="global",**kwargs)

    def start(self,image,query):
        # Same warmup contract as RC1, with only detect worker substituted.
        with self._lock:
            require(self._state=="new","Already started")
            t=time.monotonic()
            try:
                self._workers["detect"]=CaptureWorker(self._local["detector_python"],self._denv)
                for stage in ("encode","verify"):
                    self._workers[stage]=_Worker(stage,self._local["verifier_python"],self._env)
                z=self._request(image,query,warmup=True)
                require(z["encode_profile"]["candidates"] and z["verify_profile"]["generation"]["calls"],"WARMUP_EMPTY")
                self._state="ready"
                z["startup_wall_seconds"]=time.monotonic()-t
                return z
            except BaseException:
                self.close()
                raise

    def _request(self,image,query,warmup=False):
        t=time.monotonic()
        z=super()._request(image,query,warmup)
        a=load(Path(z["work_dir"])/"views.json")
        require(digest(by_id(z["pool"]))==a["pool"],"View mismatch")
        start=time.monotonic()
        result=reconcile(z["instances"],z["groups"],a["full"],a["tiles"])
        tr=result["support"]
        return dict(**result,schema="fqie-two-view-v1",final_policy="two_view",origin=z["origin"],
                    retained_native=tr["keep"],global_before=z,views=a,
                    solve_seconds=time.monotonic()-start,request_wall_seconds=time.monotonic()-t,
                    work_dir=z["work_dir"],pool=z["pool"],generation=z["generation"],
                    encode_profile=z["encode_profile"],verify_profile=z["verify_profile"])
