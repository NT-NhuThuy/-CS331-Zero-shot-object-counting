import os
import json
import runpy
import uuid
import hashlib
from pathlib import Path

new = Path(os.environ["NEW"])
src = new / "sources/source"
ref = new / "sources/reference"
out = Path(os.environ["RUN"])

runpy.run_path(str(src / "c2_bert_compat_cli.py"))

import c2_demo
from c2_demo.service import (
    C2InferenceService,
    ServiceConfig
)

assert (src / "c2_p0").resolve() in \
    Path(c2_demo.__file__).resolve().parents

image = ref / "input.png"

digest = hashlib.sha256(image.read_bytes()).hexdigest()

assert digest == (
    "504394f483ff7b1b210889a529b85209e"
    "b6141d8b38833f68bbd83ea0e86f2cf"
)

old = json.loads(
    (ref / "c2_old_response.json").read_text()
)

config = ServiceConfig(
    source_repo=new / "locked_notebooks",
    official_config=new / "configs/c2.gpu152.json",
    qwen_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17",
    runs_root=out / "evidence",
    input_root=ref,
    policy="resident",
    strict_gpu_only=True,
    profiling_mode="full",
    cache_dir=Path(os.environ["HF_HUB_CACHE"]),
    offline=True,
    idle_timeout=300,
    request_timeout=1800
)

def save(name, data):
    (out / name).write_text(json.dumps(data, indent=2))

service = C2InferenceService(config)

try:
    startup = service.start()
    save("startup.json", startup)

    print("START:", startup["status"], flush=True)

    assert startup["status"] == "READY", startup

    for i in range(2):
        result = service.predict({
            "run_id": uuid.uuid4().hex,
            "image_path": str(image),
            "query": "keyboard keys",
            "query_id": old["evidence"]["query_id"],
            "mode": "full-live"
        })

        save(f"result_{i+1}.json", result)

        print("RESULT:", json.dumps(result), flush=True)

        assert result["status"] == "COMPLETED_LIVE"
        assert result["gpu_only_verified"] is True
        assert result["effective_policy"] == "resident"

        print(
            "COUNT MATCH WITH OLD:",
            result["count"] == 177,
            flush=True
        )

finally:
    released = service.release()

    save("release.json", released)

    print("RELEASE:", released["status"], flush=True)

    assert released["status"] == "CLOSED"

print("C2 GPU152 ACCEPTANCE PASS", flush=True)
