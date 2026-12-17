import os
import re
import io
import sys
import json
import time
import fcntl
import hashlib
import threading
import subprocess

from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from PIL import Image, ImageOps
from demo_contract import KEYS, METHODS, PROFILES, validate_selection, selection, requested_keys

WEB = Path(__file__).resolve().parent
NEW = WEB.parent
JOBS = WEB / "jobs"
JOBS.mkdir(mode=0o700, exist_ok=True)

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000

LOCK = threading.Lock()


def load(p):
    return json.loads(Path(p).read_text())


def save(p, data):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, p)


def acquire(path):
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)

    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BlockingIOError:
        os.close(fd)
        return None


def empty():
    return {
        "status": "WAITING",
        "count": None,
        "runtime_seconds": None,
        "boxes_xyxy_original": None
    }


def normalize(raw):
    with Image.open(io.BytesIO(raw)) as im:
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("Image exceeds pixel limit")

        im = ImageOps.exif_transpose(im).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="PNG")

    data = buf.getvalue()

    if len(data) > MAX_BYTES:
        raise ValueError("Converted PNG too large")

    return data


class Handler(BaseHTTPRequestHandler):

    def reply(self, code, data, content_type):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def json(self, code, data):
        self.reply(
            code, json.dumps(data).encode(),
            "application/json; charset=utf-8"
        )

    def error(self, code, message):
        self.json(code, {"error": message})

    def do_GET(self):

        path = urlsplit(self.path).path

        if path == "/":
            return self.reply(
                200, (WEB / "index.html").read_bytes(),
                "text/html; charset=utf-8"
            )

        if path == "/health":
            return self.json(200, {
                "status": "OK",
                "version": "2.2",
                "revision": "selected-method-v1",
                "backend": "GPU152",
                "methods": list(KEYS),
                "comparison_methods": list(METHODS),
                "native_profiles": list(PROFILES)
            })

        m = re.fullmatch(
            r"/jobs/([a-f0-9]{32})(/image)?",
            path
        )

        if not m:
            return self.error(404, "Not found")

        folder = JOBS / m.group(1)

        if not (folder / "job.json").is_file():
            return self.error(404, "Request not found")

        if m.group(2):
            return self.reply(
                200, (folder / "input.png").read_bytes(),
                "image/png"
            )

        meta = load(folder / "job.json")

        if meta["status"] == "RUNNING":
            fd = acquire(folder / "worker.lock")

            if fd is not None:
                os.close(fd)
                meta["status"] = "INTERRUPTED"

                for r in meta["results"].values():
                    if r["status"] in ("RUNNING", "WAITING_GPU"):
                        r["status"] = "INTERRUPTED"

        method, profile = selection(meta)
        meta["selected_method"] = method
        meta["native_profile"] = profile
        results = meta.pop("results")

        meta["baseline"] = results["baseline"]
        meta["methods"] = {
            k: results[k] for k in KEYS
            if k != "baseline"
        }

        meta["elapsed_seconds"] = (
            meta.get("finished_at", time.time())
            - meta["started_at"]
        )

        return self.json(200, meta)

    def do_POST(self):

        parts = urlsplit(self.path)

        if parts.path != "/jobs":
            return self.error(404, "Not found")

        q = parse_qs(parts.query, keep_blank_values=True)

        try:
            if any(len(q.get(k, [])) > 1 for k in ("method", "native_profile")):
                raise ValueError("Duplicate selection parameters")
            method, profile = validate_selection(q.get("method", ["all"])[0],
                                                 q.get("native_profile", ["stable"])[0])
        except ValueError as exc:
            return self.error(400, str(exc))

        rid = q.get("request_id", [""])[0]
        query = q.get("query", [""])[0].strip()

        if not re.fullmatch(r"[a-f0-9]{32}", rid):
            return self.error(400, "Invalid request ID")

        if (
            not 1 <= len(query) <= 160
            or "\r" in query or "\n" in query
        ):
            return self.error(400, "Invalid query")

        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self.error(400, "Invalid Content-Length")

        if not 0 < size <= MAX_BYTES:
            return self.error(413, "Invalid image size")

        try:
            self.connection.settimeout(60)
            raw = self.rfile.read(size)

            if len(raw) != size:
                raise ValueError("Incomplete upload")

            png = normalize(raw)

        except Exception:
            return self.error(400, "Invalid or incomplete image")

        digest = hashlib.sha256(png).hexdigest()
        folder = JOBS / rid

        with LOCK:

            if (folder / "job.json").is_file():
                old = load(folder / "job.json")

                if (
                    old["query"] != query
                    or old["image_sha256"] != digest
                    or selection(old) != (method, profile)
                ):
                    return self.error(409, "Request conflict")

                return self.json(202, {
                    "request_id": rid,
                    "status": old["status"]
                })

            if folder.exists():
                return self.error(409, "Incomplete request")

            compare_fd = acquire(
                NEW / "locks/website_comparison.lock"
            )

            if compare_fd is None:
                return self.error(409, "GPU comparison busy")

            job_fd = None

            try:
                folder.mkdir(mode=0o700)
                (folder / "input.png").write_bytes(png)

                job_fd = acquire(folder / "worker.lock")
                assert job_fd is not None

                meta = {
                    "request_id": rid,
                    "query": query,
                    "image_sha256": digest,
                    "started_at": time.time(),
                    "status": "RUNNING",
                    "stage": "ACCEPTED",
                    "selected_method": method,
                    "native_profile": profile,
                    "results": {
                        k: {**empty(), "status": "WAITING" if k in requested_keys(method) else "SKIPPED"}
                        for k in KEYS
                    }
                }

                save(folder / "job.json", meta)

                with (folder / "worker.log").open("xb") as log:
                    proc = subprocess.Popen(
                        [
                            sys.executable, "-B", "-u",
                            str(WEB / "worker.py"),
                            str(folder),
                            str(compare_fd), str(job_fd)
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        pass_fds=(compare_fd, job_fd)
                    )

                threading.Thread(
                    target=proc.wait, daemon=True
                ).start()

            except Exception as exc:
                print("JOB START ERROR:", repr(exc), flush=True)
                return self.error(500, "Cannot start worker")

            finally:
                os.close(compare_fd)

                if job_fd is not None:
                    os.close(job_fd)

        return self.json(202, {
            "request_id": rid,
            "status": "RUNNING"
        })


if __name__ == "__main__":

    assert os.uname().nodename == "pc-152-Precision-T7610"
    assert os.getuid() == 1011
    assert os.environ.get("UNICOUNT_DIRECT_GPU152") == "1"

    os.umask(0o077)

    server = ThreadingHTTPServer(
        ("127.0.0.1", 17862), Handler
    )

    print(
        "UNICOUNT V2.2 READY | 127.0.0.1:17862",
        flush=True
    )

    server.serve_forever()
