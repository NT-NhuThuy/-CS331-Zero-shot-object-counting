import hashlib
from concurrent.futures import ThreadPoolExecutor
from progress_support import baseline_record
import hmac
import io
import json
import os
import signal
import subprocess
import threading
import time
import traceback
import uuid

from pathlib import Path

from PIL import Image

from fastapi import (
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)

from standalone_adapters import final_boxes

app = FastAPI(title="UNICOUNT V2.1 WS165 API")

METHODS = ("unicount_v2", "thu", "loc", "thuy")

SCHEMA = "unicount.demo.compare.v1"

DEPLOY = Path(os.environ["DEMO_DEPLOY"]).resolve()
WEB = Path(__file__).resolve().parent

RUNS = DEPLOY / "api_runs"
RUNS.mkdir(mode=0o700, exist_ok=True)

LOCK = threading.Lock()

MAX_BYTES = 20 * 1024 * 1024
MAX_PIXELS = 25_000_000

METHOD_TIMEOUT = 1500


def save_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(
            obj, f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )


def load_json(path):
    return json.loads(Path(path).read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_artifact(method, result, digest, query):

    require(
        result.get("image_sha256") == digest,
        "RESULT_IMAGE_HASH_MISMATCH"
    )

    actual_query = result.get(
        "query", result.get("query_text")
    )

    require(actual_query == query, "RESULT_QUERY_MISMATCH")

    if method == "unicount_v2":

        require(
            result.get("status") == "E8_GENERALIZED_COMPLETE",
            "V2_INCOMPLETE"
        )

        require(
            result.get("full_pipeline_complete") is True,
            "V2_PIPELINE_INCOMPLETE"
        )

        require(result.get("gt_used") is False, "V2_GT_USED")

        count = result["final_unicount_count"]

    elif method == "thu":

        require(
            result.get("schema") == "C1_STANDALONE_LIVE_DEMO_V1",
            "C1_SCHEMA_MISMATCH"
        )

        require(result.get("gt_used") is False, "C1_GT_USED")

        count = result["count"]

    elif method == "loc":

        require(
            result.get("schema") ==
            "C2_LOC_V7_PLUS_V75_SINGLE_QUERY_V1",
            "C2_SCHEMA_MISMATCH"
        )

        require(result.get("mode") == "full-live", "C2_NOT_LIVE")

        require(
            result.get("gt_used_for_inference") is False,
            "C2_GT_USED"
        )

        count = result["count"]

    else:

        require(
            result.get("schema") == "c3-demo-evidence-v1",
            "C3_SCHEMA_MISMATCH"
        )

        require(
            result.get("origin") == "live-neural-candidate",
            "C3_NOT_LIVE"
        )

        require(
            result.get("method") == "FQIE_V1_RELEASE_CANDIDATE",
            "C3_METHOD_MISMATCH"
        )

        count = result["count"]

        require(
            len(result["instances"]) == count,
            "C3_INSTANCE_COUNT_MISMATCH"
        )

    require(type(count) is int and count >= 0, "INVALID_COUNT")

    return count


def execute_method(method, run, image, query, digest, shared_session=None):

    started = time.monotonic()

    work = run / method
    work.mkdir(mode=0o700)

    logfile = work / "runtime.log"

    try:

        cmd = [
            "bash",
            str(WEB / "launch_method.sh"),
            method,
            str(image),
            query,
            str(work),
            "demo_" + run.name
        ]

        if shared_session is not None:
            cmd.append(str(shared_session))

        env = os.environ.copy()
        env.pop("UNICOUNT_API_TOKEN", None)

        with logfile.open("x") as log:

            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True
            )

            try:

                rc = proc.wait(timeout=METHOD_TIMEOUT)

            except BaseException:

                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

                proc.wait()
                raise

        require(rc == 0, f"PROCESS_EXIT_{rc}")

        if method == "unicount_v2":

            sessions = [
                line.removeprefix("SESSION:").strip()
                for line in logfile.read_text().splitlines()
                if line.startswith("SESSION:")
            ]

            require(len(sessions) == 1, "INVALID_V2_SESSION")

            session = Path(sessions[0]).resolve()

            require(
                session.is_relative_to(
                    DEPLOY / "runtime_bridge/generalized_sessions"
                ),
                "INVALID_V2_SESSION_PATH"
            )

            artifact = session / "final_result.json"

        elif method == "loc":

            artifact = work / "prediction/prediction.json"

        else:

            artifact = work / "result.json"

        result = load_json(artifact)

        count = validate_artifact(
            method, result, digest, query
        )

        require(
            sha(image.read_bytes()) == digest,
            "INPUT_CHANGED"
        )

        if method == "loc":

            require(
                result["query_id"] == "demo_" + run.name,
                "C2_QUERY_ID_MISMATCH"
            )

        boxes = (
            final_boxes(result, image)
            if method == "thuy"
            else None
        )

        response = {
            "execution_mode": (
                "SHARED_FRESH_BASELINE_CPU"
                if shared_session is not None
                else "INDEPENDENT"
            ),
            "status": "COMPLETE",
            "count": count,
            "runtime_seconds": time.monotonic() - started,
            "boxes_xyxy_original": boxes,
            "parity_status": "NOT_VERIFIED",
            "artifact": str(artifact.relative_to(DEPLOY)),
            "runtime_log": str(logfile.relative_to(DEPLOY)),
            "evidence": result
        }

        save_json(work / "response.json", response)

        return response

    except Exception as exc:

        with logfile.open("a") as log:
            log.write("\n")
            log.write(traceback.format_exc())

        response = {
            "status": "RUNTIME_INCOMPLETE",
            "count": None,
            "runtime_seconds": time.monotonic() - started,
            "boxes_xyxy_original": None,
            "error_type": type(exc).__name__,
            "runtime_log": str(logfile.relative_to(DEPLOY))
        }

        save_json(work / "failure.json", response)

        return response



def dispatch(run, image, query, digest):

    def run_one(name, session=None):
        print("RUN:", run.name, "METHOD:", name, flush=True)

        result = execute_method(
            name, run, image, query, digest, session
        )

        print(
            "METHOD COMPLETE:", name,
            result["status"], result["count"],
            flush=True
        )

        return result

    if os.getenv("UNICOUNT_DEMO_SHARE_C1") != "1":
        return {name: run_one(name) for name in METHODS}

    methods = {}

    with ThreadPoolExecutor(max_workers=2) as pool:

        v2 = pool.submit(run_one, "unicount_v2")

        c1 = None

        while not v2.done():

            session, baseline = baseline_record(run)

            if session is not None:

                print(
                    "C1 CPU PARALLEL START",
                    session,
                    flush=True
                )

                c1 = pool.submit(
                    run_one, "thu", session
                )

                break

            time.sleep(2)

        methods["unicount_v2"] = v2.result()

        if c1 is not None:

            methods["thu"] = c1.result()

        else:

            session, baseline = baseline_record(run)

            methods["thu"] = run_one("thu", session)

    methods["loc"] = run_one("loc")
    methods["thuy"] = run_one("thuy")

    return methods


@app.get("/health")
def health():

    return {
        "service": "UNICOUNT_WS165",
        "schema_version": SCHEMA,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "busy": LOCK.locked(),
        "methods": list(METHODS)
    }


@app.post("/inference")
def inference(
    image: UploadFile = File(...),
    query: str = Form(...),
    method: str = Form(...),
    image_sha256: str = Form(...),
    request_id: str = Form(default=""),
    authorization: str = Header(default="")
):

    token = os.environ.get("UNICOUNT_API_TOKEN", "")

    if not token or not hmac.compare_digest(
        authorization, "Bearer " + token
    ):
        raise HTTPException(401, "Unauthorized")

    if not os.environ.get("SLURM_JOB_ID"):
        raise HTTPException(503, "Slurm allocation required")

    query = query.strip()

    if (
        not query
        or len(query) > 160
        or "\n" in query
        or "\r" in query
    ):
        raise HTTPException(400, "Invalid query")

    if method != "compare":
        raise HTTPException(400, "Invalid method")

    data = image.file.read(MAX_BYTES + 1)

    if not data or len(data) > MAX_BYTES:
        raise HTTPException(413, "Image too large or empty")

    digest = sha(data)

    if digest != image_sha256:
        raise HTTPException(400, "Image hash mismatch")

    try:

        with Image.open(io.BytesIO(data)) as im:

            if (
                im.format != "PNG"
                or im.width * im.height > MAX_PIXELS
            ):
                raise ValueError("Invalid image")

            im.verify()

    except Exception:

        raise HTTPException(400, "Invalid PNG image")

    if not LOCK.acquire(blocking=False):
        raise HTTPException(409, "GPU busy")

    try:

        if request_id:
            if len(request_id) != 32 or any(
                c not in "0123456789abcdef"
                for c in request_id
            ):
                raise HTTPException(400, "Invalid request ID")

        run = RUNS / (request_id or uuid.uuid4().hex)

        if run.exists():
            raise HTTPException(409, "Request already exists")

        run.mkdir(mode=0o700)

        input_path = run / "input.png"

        input_path.write_bytes(data)

        save_json(run / "request.json", {
            "query": query,
            "image_sha256": digest,
            "slurm_job_id": os.environ["SLURM_JOB_ID"]
        })

        methods = dispatch(
            run, input_path, query, digest
        )

        result = {
            "schema_version": SCHEMA,
            "request_id": run.name,
            "image_sha256": digest,
            "query": query,
            "baseline": baseline_record(run)[1],
            "methods": methods
        }

        save_json(run / "response.json", result)

        return result

    finally:

        LOCK.release()
