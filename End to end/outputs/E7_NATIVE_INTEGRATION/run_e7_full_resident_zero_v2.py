import os as _cohort_os
assert _cohort_os.environ.get("E7_COHORT") == "full"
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

original_runner = e7 / "run_e7_full_integration_zero_v2.py"

variant_runner = e7 / "run_e7_full_live_zero_v2.py"

result_dir = e7 / "integrated_full_e7_1301"

assert not result_dir.exists(), (
    "V2 output already exists. Preserve previous artifacts."
)

code = original_runner.read_text()

old = 'result_dir = out / "integrated_pilot_v1"'

new = 'result_dir = out / "integrated_full_e7_1301"'

assert code.count(old) == 1

code = code.replace(old, new, 1)

compile(code, str(variant_runner), "exec")

variant_runner.write_text(code)

runs = e7 / "native_full_action_runs_full1301"

runs.mkdir(exist_ok=True)


class ResidentBackend:

    def __init__(
        self,
        worker_name="native_resident_worker_v3.py",
        ready_marker="E7_RESIDENT_READY"
    ):

        started = time.monotonic()

        self.process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                str(e7 / worker_name)
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1
        )

        try:

            self.wait_marker(ready_marker)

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

try:

    recovery_backend = ResidentBackend(
        "recovery_resident_worker.py",
        "E7_RECOVERY_READY"
    )

except BaseException:

    backend.close()
    raise

from types import SimpleNamespace

original_subprocess = integration.subprocess

def dispatch_resident_recovery(args, *, check):

    assert check is True
    assert len(args) == 4

    assert Path(args[2]).name == (
        "live_recovery_worker.py"
    )

    request_path = Path(args[3]).resolve()

    assert recovery_backend.process.poll() is None

    recovery_backend.process.stdin.write(
        json.dumps({
            "request_path": str(request_path)
        }) + chr(10)
    )

    recovery_backend.process.stdin.flush()

    recovery_backend.wait_marker(
        "E7_RECOVERY_DONE"
    )

    result = json.loads(
        (request_path.parent / "result.json").read_text()
    )

    assert result["runtime"] == (
        "PERSISTENT_DETECTOR_V3"
    )

    assert result["request_sha256"] == (
        hashlib.sha256(
            request_path.read_bytes()
        ).hexdigest()
    )

    assert result["gt_used"] is False

    return subprocess.CompletedProcess(args, 0)

integration.subprocess = SimpleNamespace(
    run=dispatch_resident_recovery
)

print("RESIDENT DETECTOR DISPATCH INSTALLED")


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

    integration.subprocess = original_subprocess

    try:
        recovery_backend.close()
    finally:
        backend.close()

warm_pipeline_seconds = time.monotonic() - started

report = {
    "status": "RESIDENT_V3_INTEGRATED_RUN_COMPLETE",

    "detector_startup_seconds":
        recovery_backend.startup_seconds,

    "combined_startup_seconds":
        backend.startup_seconds
        + recovery_backend.startup_seconds,
    "resident_startup_seconds":
        backend.startup_seconds,
    "warm_pipeline_seconds":
        warm_pipeline_seconds,
    "startup_plus_pipeline_seconds":
        backend.startup_seconds
        + recovery_backend.startup_seconds
        + warm_pipeline_seconds,
    "original_v1_predictions_modified": False,
    "gt_used": False
}

(result_dir / "resident_session_report.json").write_text(
    json.dumps(report, indent=2) + "\n"
)

print(json.dumps(report, indent=2))

print("E7.3B.3 RESIDENT V3 INTEGRATED PILOT COMPLETE")
