"""Small deterministic files shared by CPU orchestrator and detector-only worker."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PUBLIC = {"mucca": "650527607874415538c8b21d0d96ca2467093516199218c55d9fe142ff1f5420",
          "lvis": "08869eedb1bfc7685658557945b789c3ff2f8e4474dd4819ddc3840a52f7ce17"}
POOL = {"mucca": "63cd0cc170da6c03ab9d60132192a7d313273aa59bf4eb4a3dfd355ffcdc7023",
        "lvis": "12ab98a3e2e4182f1011430754234d8cb7be77d39c31186d410f0c989f27f849"}
PRED = {"mucca": "d262fa72e349f6e31cbddca3dc40ac570cffc263757b9f07d1ce6fd15aedb4ea",
        "lvis": "fe32d52a2c585897e1c27c0ae3c3e8b903875b7ba6a48f0ff96bfd5c2b373b5b"}
RELEASE = "5c3ba540bd3ca7bc98f75795b24ab60ac2360a084841b4eab39a4a6198610712"
DETECT = "8980b2cdfbc6815e5ceb99a607f526e253ed379089c225fcec40de034ae0d045"

def require(ok, message):
    if not ok:
        raise ValueError(message)

def raw(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")

def digest(obj):
    return hashlib.sha256(raw(obj)).hexdigest()

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()

def load(path, expected=None):
    buf = Path(path).read_bytes()
    if expected is not None:
        require(hashlib.sha256(buf).hexdigest() == expected, "SHA mismatch " + str(path))
    return json.loads(buf)

def publish(path, obj):
    return publish_bytes(path, raw(obj) + b"\n")

def publish_bytes(path, buf):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        require(path.read_bytes() == buf, "Locked output differs " + str(path))
    else:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(buf)
                f.flush()
                os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            os.unlink(tmp)
    return hashlib.sha256(buf).hexdigest()

def by_id(pool):
    by = {c["id"]: c for c in pool}
    require(len(by) == len(pool), "Duplicate ID")
    return by

def code_lock():
    return {p.name:sha(p) for p in sorted(HERE.glob("*.py"))}

def backup(root):
    return Path(root)/"UNICOUNT_V2_RUN/THUY_COUNTING_RESEARCH_BACKUPS"

def check_source(root):
    import sys
    require(sys.flags.optimize==0, "Run without -O to keep upstream validation active")
    src = (Path(root)/"FQIE_FINAL_RC1").resolve()
    pkg = src/"c3_thuy_final"
    mf = pkg/"RELEASE_SHA256SUMS"
    require(sha(mf) == RELEASE, "RC1 release mismatch")
    for row in mf.read_text().splitlines():
        expected, name = row.split(maxsplit=1)
        require(sha(pkg/name) == expected, "RC1 source changed " + name)
    sys.path.insert(0, str(src))
    from c3_thuy_final import replay, session
    require(Path(replay.__file__).resolve() == pkg/"replay.py", "Wrong RC1 import")
    session.verify_core()
    return replay

def sources(root, specs):
    out = {}
    for ds, (folder, n, _, _) in specs.items():
        d = backup(root)/"FQIEPP_NATIVE_V2/inputs"/folder
        rows = load(d/"public.json", PUBLIC[ds])
        pool = load(d/"pool.json", POOL[ds])
        index = {r["query_id"]:r for r in rows}
        require(len(rows)==len(index)==n and set(index)==set(pool), "Cohort mismatch")
        for q, r in sorted(index.items()):
            p = pool[q]
            require(r["image_sha256"] == p["image_sha256"] and r["query"] == p["query"]
                    and p["shortlist_budget"] == 2 and Path(q).name==q, "Input mismatch " + q)
            out[ds+"/"+q] = (r, by_id(p["candidates"]))
    return out

def record(path, tag, value):
    body = dict(tag=tag, data=value)
    return publish(path, dict(body=body, checksum=digest(body)))

def read_record(path, tag, expected=None):
    x = load(path, expected)
    require(x["checksum"] == digest(x["body"]) and x["body"]["tag"] == tag,
            "Bad checkpoint " + str(path))
    return x["body"]["data"]

def bindings(protocol_id, rows):
    return {key: dict(protocol=protocol_id, key=key, image=r["image_sha256"],
                      query=digest(r["query"]), pool=digest(by)) for key,(r,by) in rows.items()}

def seal(folder, tags):
    folder = Path(folder)
    actual = {x.relative_to(folder).with_suffix("").as_posix() for x in folder.rglob("*.json")}
    require(set(tags)==actual, "Missing or extra checkpoints in " + str(folder))
    receipts = {}
    for key, tag in tags.items():
        p = folder/(key+".json")
        h = sha(p)
        read_record(p,tag,h)
        receipts[key] = h
    return receipts
