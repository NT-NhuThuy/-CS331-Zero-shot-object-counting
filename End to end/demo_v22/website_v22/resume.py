import os
import sys
import json
import time
import fcntl
import re
import shutil
import hashlib
from pathlib import Path

web = Path(__file__).resolve().parent
new = web.parent

assert os.uname().nodename == "pc-152-Precision-T7610"
assert os.getuid() == 1011
assert os.environ.get("UNICOUNT_DIRECT_GPU152") == "1"

rid = sys.argv[1]
assert re.fullmatch(r"[a-f0-9]{32}", rid)

folder = web / "jobs" / rid

fds = []

for path in (
    new / "locks/website_comparison.lock",
    folder / "worker.lock"
):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("BLOCKED: another request is active")

    os.set_inheritable(fd, True)
    fds.append(fd)

p = folder / "job.json"
meta = json.loads(p.read_text())

assert meta["status"] == "PARTIAL"

for k in ("baseline", "unicount_v2", "thu"):
    assert meta["results"][k]["status"] == "COMPLETE"

assert meta["results"]["loc"]["status"] == "FAILED"
assert meta["results"]["thuy"]["status"] == "SKIPPED"

log = folder / "loc.log"

assert "BLOCKED_RESOURCE" in log.read_text().splitlines()
assert not (folder / "loc").exists()
assert not (folder / "thuy").exists()

with (folder / "input.png").open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()

assert digest == meta["image_sha256"]

stamp = str(time.time_ns())

shutil.copy2(
    p, folder / f"job.before_resume.{stamp}.json"
)

log.rename(folder / f"loc.blocked.{stamp}.log")

meta["status"] = "RUNNING"
meta["stage"] = "RESUMING"
meta["resumed_at"] = time.time()
meta.pop("error", None)
meta.pop("finished_at", None)

for k in ("loc", "thuy"):
    meta["results"][k]["status"] = "WAITING"

tmp = folder / "job.resume.tmp"
tmp.write_text(json.dumps(meta, indent=2))
os.replace(tmp, p)

env = dict(os.environ)
env["UNICOUNT_RESUME_RID"] = rid

print("RESUMING REQUEST:", rid, flush=True)
print("PRESERVING THREE COMPLETED RESULTS", flush=True)

os.execve(
    sys.executable,
    [
        sys.executable, "-B", "-u",
        str(web / "worker.py"),
        str(folder),
        *map(str, fds)
    ],
    env
)
PYcat > "$WEB/resume.py" <<'PY'
import os
import sys
import json
import time
import fcntl
import re
import shutil
import hashlib
from pathlib import Path

web = Path(__file__).resolve().parent
new = web.parent

assert os.uname().nodename == "pc-152-Precision-T7610"
assert os.getuid() == 1011
assert os.environ.get("UNICOUNT_DIRECT_GPU152") == "1"

rid = sys.argv[1]
assert re.fullmatch(r"[a-f0-9]{32}", rid)

folder = web / "jobs" / rid

fds = []

for path in (
    new / "locks/website_comparison.lock",
    folder / "worker.lock"
):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("BLOCKED: another request is active")

    os.set_inheritable(fd, True)
    fds.append(fd)

p = folder / "job.json"
meta = json.loads(p.read_text())

assert meta["status"] == "PARTIAL"

for k in ("baseline", "unicount_v2", "thu"):
    assert meta["results"][k]["status"] == "COMPLETE"

assert meta["results"]["loc"]["status"] == "FAILED"
assert meta["results"]["thuy"]["status"] == "SKIPPED"

log = folder / "loc.log"

assert "BLOCKED_RESOURCE" in log.read_text().splitlines()
assert not (folder / "loc").exists()
assert not (folder / "thuy").exists()

with (folder / "input.png").open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()

assert digest == meta["image_sha256"]

stamp = str(time.time_ns())

shutil.copy2(
    p, folder / f"job.before_resume.{stamp}.json"
)

log.rename(folder / f"loc.blocked.{stamp}.log")

meta["status"] = "RUNNING"
meta["stage"] = "RESUMING"
meta["resumed_at"] = time.time()
meta.pop("error", None)
meta.pop("finished_at", None)

for k in ("loc", "thuy"):
    meta["results"][k]["status"] = "WAITING"

tmp = folder / "job.resume.tmp"
tmp.write_text(json.dumps(meta, indent=2))
os.replace(tmp, p)

env = dict(os.environ)
env["UNICOUNT_RESUME_RID"] = rid

print("RESUMING REQUEST:", rid, flush=True)
print("PRESERVING THREE COMPLETED RESULTS", flush=True)

os.execve(
    sys.executable,
    [
        sys.executable, "-B", "-u",
        str(web / "worker.py"),
        str(folder),
        *map(str, fds)
    ],
    env
)
