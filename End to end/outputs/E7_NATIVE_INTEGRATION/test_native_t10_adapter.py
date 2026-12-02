import os
import json

from pathlib import Path
from types import SimpleNamespace

from native_t10_adapter import execute_native

e7 = Path(os.environ["E7"])

inputs = json.loads(
    (e7 / "native_t09_replay_inputs.json").read_text()
)

pool = inputs[0]["manifest"]

candidates = {
    c["candidate_id"]: c
    for c in pool["baseline"]
}

ids = sorted(candidates)[:2]

assert len(ids) == 2

def make_executor():

    return SimpleNamespace(
        manifest=pool,
        candidates=candidates,
        image_path="/test/injected.jpg",
        image_sha256=pool["metadata"]["image_sha256"],
        run_id="E7_CPU_CONTRACT_TEST",
        used_actions=set(),
        execution_log=[]
    )

actions = [
    {
        "type": "REGION_SEMANTIC",
        "candidate_id": ids[0]
    },
    {
        "type": "REGION_WHOLE",
        "candidate_id": ids[0]
    },
    {
        "type": "PAIR_IDENTITY",
        "a": ids[0],
        "b": ids[1]
    }
]

tests = 0

for action in actions:

    for verdict in ("YES", "NO", "UNKNOWN"):

        executor = make_executor()

        def fake_backend(request):

            assert request["uses_gt"] is False

            return {
                "origin": "INJECTED_TEST",
                "op": request["op"],
                "verdict": verdict,
                "generation_attempts": 0,
                "uses_gt": False
            }

        result = execute_native(
            executor,
            action,
            fake_backend,
            test_mode=True
        )

        assert result.event["op"] == action["type"]

        assert result.rescues == []

        assert len(executor.used_actions) == 1

        assert len(executor.execution_log) == 1

        if action["type"] == "PAIR_IDENTITY":

            assert result.event["relation"] == {
                "YES": "SAME",
                "NO": "DIFFERENT",
                "UNKNOWN": "UNKNOWN"
            }[verdict]

        else:

            assert result.event["verdict"] == verdict

        try:

            execute_native(
                executor,
                action,
                fake_backend,
                test_mode=True
            )

        except ValueError as exc:

            assert str(exc) == "Action already executed"

        else:

            raise AssertionError(
                "Duplicate action not blocked"
            )

        tests += 1

        print(
            action["type"],
            verdict,
            "PASS"
        )

assert tests == 9

print("NATIVE EVENT CONTRACT TESTS:", tests)
print("DUPLICATE ACTION GUARDS: PASS")
print("REAL GPU CALLS: 0")
print("E7.2B CPU ADAPTER PASS")
