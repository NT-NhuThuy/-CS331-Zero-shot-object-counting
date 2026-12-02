import os
import sys
import json
import time
import runpy
import hashlib
import tempfile
import subprocess

from pathlib import Path

import e7_integrated_executor as integration

e7 = Path(os.environ["E7"]).resolve()

original_runner = e7 / "run_e7_integrated_pilot.py"

variant_runner = e7 / "run_e7_integrated_pilot_v2.py"

result_dir = e7 / "integrated_pilot_resident_v2"

assert not result_dir.exists(), (
    "V2 output already exists. Preserve previous artifacts."
)

code = original_runner.read_text()

old = 'result_dir = out / "integrated_pilot_v1"'

new = 'result_dir = out / "integrated_pilot_resident_v2"'

assert code.count(old) == 1

code = code.replace(old, new, 1)

compile(code, str(variant_runner), "exec")

variant_runner.write_text(code)

runs = e7 / "native_resident_action_runs"

runs.mkdir(exist_ok=True)


class ResidentBackend:

    def __init__(self):

        started = time.monotonic()

        self.process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(e7 / "native_resident_worker.py")
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1
        )

        try:

            self.wait_marker("E7_RESIDENT_READY")

        except BaseException:

            self.close()
            raise

        self.startup_seconds = (
            time.monotonic() - started
        )

        print(
            "RESIDENT STARTUP SECONDS:",
            self.startup_seconds,
            flush=True
        )

    def wait_marker(self, marker):

        for line in self.process.stdout:

            print(line, end="", flush=True)

            if line.strip() == marker:
                return

        raise RuntimeError(
            f"Worker stopped before {marker}; "
            f"returncode={self.process.wait()}"
        )

    def __call__(self, request):

        started = time.monotonic()

        job = Path(tempfile.mkdtemp(
            prefix="action_",
            dir=runs
        ))

        rp = job / "request.json"

        rp.write_text(
            json.dumps(request, indent=2) + "\n"
        )

        assert self.process.poll() is None

        self.process.stdin.write(
            json.dumps({
                "request_path": str(rp)
            }) + "\n"
        )

        self.process.stdin.flush()

        self.wait_marker("E7_RESIDENT_DONE")

        result = json.loads(
            (job / "result.json").read_text()
        )

        assert result["request_sha256"] == (
            hashlib.sha256(
                rp.read_bytes()
            ).hexdigest()
        )

        assert result["status"] == (
            "NATIVE_ACTION_COMPLETE"
        )

        assert result["uses_gt"] is False

        result["total_backend_wall_seconds"] = (
            time.monotonic() - started
        )

        result["artifact_dir"] = str(job)

        return result

    def close(self):

        p = self.process

        if p.poll() is not None:
            return

        try:

            p.stdin.close()

            p.wait(timeout=20)

        except subprocess.TimeoutExpired:

            p.terminate()

            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()


backend = ResidentBackend()

original_execute = integration.execute_native

def execute_with_resident(executor, action, backend_unused):

    return original_execute(
        executor,
        action,
        backend,
        test_mode=False
    )


integration.execute_native = execute_with_resident

started = time.monotonic()

try:

    sys.argv = [
        str(variant_runner),
        "live"
    ]

    runpy.run_path(
        str(variant_runner),
        run_name="__main__"
    )

finally:

    integration.execute_native = original_execute

    backend.close()

warm_pipeline_seconds = time.monotonic() - started

report = {
    "status": "RESIDENT_INTEGRATED_RUN_COMPLETE",
    "resident_startup_seconds":
        backend.startup_seconds,
    "warm_pipeline_seconds":
        warm_pipeline_seconds,
    "startup_plus_pipeline_seconds":
        backend.startup_seconds + warm_pipeline_seconds,
    "original_v1_predictions_modified": False,
    "gt_used": False
}

(result_dir / "resident_session_report.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print(json.dumps(report, indent=2))

print("E7.3B.2 RESIDENT INTEGRATED PILOT COMPLETE")
