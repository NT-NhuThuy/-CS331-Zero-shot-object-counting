import os
import re
import io
import json
import time
import hashlib
import threading
from pathlib import Path

import requests
import uvicorn

from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse

from backend import encode_image, validate_result
from progress_support import baseline_record

DEPLOY = Path(os.environ["DEMO_DEPLOY"])
WEB = Path(__file__).resolve().parent
JOBROOT = DEPLOY / "web_jobs"
JOBROOT.mkdir(exist_ok=True)

API = os.environ["UNICOUNT_API_URL"].rstrip("/")
TOKEN = os.environ["UNICOUNT_API_TOKEN"]
SLURM_JOB = os.environ["SLURM_JOB_ID"]

METHODS = ("unicount_v2", "thu", "loc", "thuy")

LOCK = threading.Lock()
ACTIVE = None

app = FastAPI()


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)


def job_path(rid):
    if not re.fullmatch(r"[a-f0-9]{32}", rid):
        raise HTTPException(400, "Invalid request ID")
    return JOBROOT / rid


def worker(folder, meta):
    global ACTIVE

    try:
        headers = {"Authorization": "Bearer " + TOKEN}

        # Verify that the backend accepts request IDs.
        spec = requests.get(
            API + "/openapi.json", timeout=10
        ).json()

        body = spec["paths"]["/inference"]["post"][
            "requestBody"
        ]["content"]["multipart/form-data"]["schema"]

        if "$ref" in body:
            name = body["$ref"].split("/")[-1]
            body = spec["components"]["schemas"][name]

        if "request_id" not in body["properties"]:
            raise RuntimeError("Backend request ID unsupported")

        with (folder / "input.png").open("rb") as f:
            r = requests.post(
                API + "/inference",
                headers=headers,
                files={"image": ("input.png", f, "image/png")},
                data={
                    "query": meta["query"],
                    "method": "compare",
                    "image_sha256": meta["image_sha256"],
                    "request_id": folder.name
                },
                timeout=(10, 6600)
            )

        r.raise_for_status()

        result = validate_result(
            r.json(),
            meta["image_sha256"],
            meta["query"]
        )

        if result["request_id"] != folder.name:
            raise RuntimeError("Request ID mismatch")

        save_json(folder / "result.json", result)

        meta["status"] = (
            "COMPLETE"
            if all(
                x["status"] == "COMPLETE"
                for x in result["methods"].values()
            )
            else "PARTIAL"
        )

    except Exception as exc:
        meta["status"] = "FAILED"
        meta["error"] = str(exc)
        print("WORKER ERROR:", folder.name, repr(exc), flush=True)

    finally:
        meta["finished_at"] = time.time()

        try:
            save_json(folder / "job.json", meta)
        finally:
            with LOCK:
                ACTIVE = None

        print(
            "WEB JOB END:", folder.name,
            meta["status"], flush=True
        )


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.post("/jobs", status_code=202)
def create_job(
    image: UploadFile = File(...),
    query: str = Form(...),
    request_id: str = Form(...)
):
    global ACTIVE

    folder = job_path(request_id)

    query = query.strip()

    if not 1 <= len(query) <= 160 or "\n" in query or "\r" in query:
        raise HTTPException(400, "Invalid query")

    raw = image.file.read(20 * 1024 * 1024 + 1)

    if len(raw) > 20 * 1024 * 1024:
        raise HTTPException(413, "Image too large")

    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width * im.height > 25_000_000:
                raise ValueError("Image exceeds pixel limit")

            png = encode_image(
                ImageOps.exif_transpose(im).convert("RGB")
            )

    except Exception:
        raise HTTPException(400, "Invalid image")

    if len(png) > 20 * 1024 * 1024:
        raise HTTPException(413, "Converted PNG too large")

    digest = hashlib.sha256(png).hexdigest()

    with LOCK:
        old = read_json(folder / "job.json")

        if old:
            if (
                old["query"] != query
                or old["image_sha256"] != digest
            ):
                raise HTTPException(409, "Request conflict")

            return old

        if ACTIVE is not None:
            raise HTTPException(409, "GPU worker busy")

        if folder.exists():
            raise HTTPException(409, "Incomplete existing request")

        folder.mkdir()
        (folder / "input.png").write_bytes(png)

        meta = {
            "request_id": request_id,
            "query": query,
            "image_sha256": digest,
            "slurm_job_id": SLURM_JOB,
            "status": "RUNNING",
            "started_at": time.time()
        }

        save_json(folder / "job.json", meta)

        ACTIVE = request_id

        threading.Thread(
            target=worker,
            args=(folder, meta.copy()),
            daemon=True
        ).start()

    print("WEB JOB ACCEPTED:", request_id, flush=True)

    return meta


@app.get("/jobs/{rid}/image")
def input_image(rid: str):
    path = job_path(rid) / "input.png"

    if not path.is_file():
        raise HTTPException(404, "Image not found")

    return FileResponse(path, media_type="image/png")


@app.get("/jobs/{rid}")
def status(rid: str):
    folder = job_path(rid)
    meta = read_json(folder / "job.json")

    if not meta:
        raise HTTPException(404, "Request not found")

    run = DEPLOY / "api_runs" / rid

    baseline = {"status": "WAITING", "count": None}

    methods = {
        m: {"status": "WAITING", "count": None}
        for m in METHODS
    }

    req = read_json(run / "request.json")

    if req and all(
        req.get(k) == meta[k]
        for k in ("query", "image_sha256", "slurm_job_id")
    ):
        _, baseline = baseline_record(run)

        for m in METHODS:
            record = read_json(run / m / "response.json")
            failure = read_json(run / m / "failure.json")

            if record:
                methods[m] = record

            elif failure:
                methods[m] = failure

            elif (run / m / "runtime.log").exists():
                methods[m]["status"] = "RUNNING"

        # Fallback: verified baseline in V2 final evidence.
        v2 = methods["unicount_v2"]
        evidence = v2.get("evidence") or {}

        if (
            baseline.get("status") != "COMPLETE"
            and v2.get("status") == "COMPLETE"
            and evidence.get("image_sha256") == meta["image_sha256"]
            and evidence.get("query_text") == meta["query"]
            and evidence.get("gt_used") is False
            and type(evidence.get("baseline")) is int
            and evidence["baseline"] >= 0
        ):
            baseline = {
                "status": "COMPLETE",
                "count": evidence["baseline"],
                "runtime_seconds": evidence.get(
                    "stage_wall_seconds", {}
                ).get("baseline")
            }

    final = read_json(folder / "result.json")

    if final:
        methods = final["methods"]

    elif meta["status"] == "RUNNING" and ACTIVE != rid:
        meta["status"] = "INTERRUPTED"

    elapsed = (
        meta.get("finished_at", time.time())
        - meta["started_at"]
    )

    return {
        **meta,
        "elapsed_seconds": elapsed,
        "baseline": baseline,
        "methods": methods
    }


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860)
