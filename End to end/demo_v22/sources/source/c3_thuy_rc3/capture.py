"""One isolated CountGD++ process. Observe the original detect function at its
existing call sites via a private globals dict. No source or module is patched."""
import json
import sys
import time
from types import FunctionType
from pathlib import Path
from common import (DETECT, sha, by_id, require, digest, load, record,
                    read_record, sources, bindings, check_source, code_lock)
from views import make_views

def observed(fn, resident, image, query, local):
    ctx = fn.__globals__.copy()
    original = {k:ctx[k] for k in ("canonical_pool","unpack","tile_bounds")}
    complete, shapes, counter, handles, output = [], [], [], [], {}
    def unpack(obj,backend,q,w,h,t):
        shapes.append((w,h,t))
        return original["unpack"](obj,backend,q,w,h,t)
    def bounds(*args, **kwargs):
        for item in original["tile_bounds"](*args, **kwargs):
            yield item
            complete.append(item[0])
    def pool(first, second, tiles):
        require(len(shapes)==2 and shapes[0]==shapes[1] and not output, "Full passes invalid")
        w,h,t = shapes[0]
        a,b = make_views(first,tiles,complete,w,h,t)
        unowned = {"tile:"+c["candidate_id"]:c["box_xyxy"] for c in tiles
                   if c["text_pass"] and c["confidence"]>t and "tile:"+c["candidate_id"] not in b}
        output.update(full=a,tiles=b,outside=unowned,size=[w,h],completed=complete,threshold=t)
        return original["canonical_pool"](first,second,tiles)
    class Bound:
        def get_detector(self,local,loader):
            z = resident.get_detector(local,loader)
            handles.append(z[1].model.register_forward_hook(lambda *args:counter.append(1)))
            output_spec.append(z[1].spec["id"])
            return z
    output_spec = []
    ctx.update(canonical_pool=pool,unpack=unpack,tile_bounds=bounds)
    instrumented = FunctionType(fn.__code__,ctx,fn.__name__,fn.__defaults__,fn.__closure__)
    try:
        cs = instrumented(image,query,local,resident=Bound())
    finally:
        for handle in handles:
            handle.remove()
    require(len(counter)==6 and len(complete)==4 and len(output_spec)==1 and output, "Detector coverage")
    output.update(forwards=len(counter),spec=output_spec[0],pool=digest(by_id(cs)))
    return cs, output

def detect_job(image, query, cfg, resident):
    from fqie.detector import detect
    require(sha(detect.__code__.co_filename)==DETECT,"Wrong detector import")
    return observed(detect,resident,image,query,cfg)

def worker(root,out,protocol):
    from fqie.assets import local_config
    from fqie.residency import Resident
    import torch
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"One visible GPU required")
    rc = check_source(root)
    require(protocol["code"]==code_lock(), "Source changed")
    cfg = local_config(protocol["config_path"])
    require(sha(protocol["config_path"])==protocol["config"],"Config changed")
    jobs = sources(root,rc.SPECS)
    tags = bindings(digest(protocol),jobs)
    order = protocol["order"]
    require(set(order)==set(jobs) and len(order)==len(jobs),"Task schedule")
    res, total = Resident(), len(jobs)
    device = torch.cuda.get_device_name(0)
    print("CAPTURE_DEVICE",device,torch.__version__,flush=True)
    count, seconds = 0,0.
    for j,key in enumerate(order,1):
        path = out/"capture"/(key+".json")
        if path.exists():
            read_record(path,tags[key])
            continue
        row, by = jobs[key]
        ip = row["image_path"]
        require(sha(ip)==row["image_sha256"], "Image changed "+key)
        start=time.monotonic()
        cs, info = detect_job(ip,row["query"],cfg,res)
        dt=time.monotonic()-start
        require(sha(ip)==row["image_sha256"], "Image changed mid-run "+key)
        actual = by_id(cs)
        if actual!=by:
            record(out/"mismatch"/(key+".json"), tags[key],
                   dict(pool=cs,views=info,missing=sorted(set(by)-set(actual)),
                        extra=sorted(set(actual)-set(by)),
                        modified=sorted(i for i in set(by)&set(actual) if by[i]!=actual[i])))
            raise RuntimeError("POOL_PARITY_FAILED "+key+" | no mixed-pool evaluation. See mismatch/ or use fresh mode.")
        info.update(seconds=dt,device=device,torch=str(torch.__version__))
        record(path,tags[key],info)
        count+=1
        if count>1:
            seconds+=dt
        if count<5 or j%20==0 or j==total:
            eta=round((total-j)*seconds/(count-1)/60,1) if count>1 else None
            print("CAPTURE",j,"/",total,key,"A",len(info["full"]),"B",len(info["tiles"]),
                  "seconds",round(dt,3),"approx_min_left",eta,flush=True)
    print("NEW_DETECTOR_FORWARDS",count*6,"NEW_VERIFIER_CALLS",0,flush=True)

def resident_loop():
    from fqie.residency import Resident
    from fqie.policy import save
    import torch
    res=Resident()
    for line in sys.stdin:
        cmd=json.loads(line)
        if cmd.get("stop"):
            break
        t=time.monotonic()
        work=Path(cmd["work"])
        job=load(work/"job.json")
        require(sha(job["image"])==job["image_sha256"],"Snapshot mismatch")
        hit=res.model is not None
        cs,info=detect_job(job["image"],job["query"],job["local"],res)
        save(work/"pool.json",cs)
        save(work/"views.json",info)
        profile=dict(resident_hit=hit,stage_internal_wall=time.monotonic()-t,
                     allocated_gib=torch.cuda.memory_allocated()/2**30,reserved_gib=torch.cuda.memory_reserved()/2**30)
        save(work/"detect_profile.json",profile)
        print("RESIDENT_REPLY "+json.dumps(dict(stage="detect",work=str(work),wall_seconds=time.monotonic()-t)),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="resident":
        resident_loop()
    else:
        out=Path(sys.argv[2])
        worker(Path(sys.argv[1]),out,load(out/"protocol.json",sys.argv[3]))
