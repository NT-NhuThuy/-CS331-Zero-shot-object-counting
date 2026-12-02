import os
import json
import copy
import zipfile

from pathlib import Path

from active_adapter import snapshot, original, policy

root = Path(os.environ["ROOT"])

archive = (
    root / "outputs/"
    "E1_DEV100_FINAL_20261124_215310_3244928.zip"
)

checked = 0

with zipfile.ZipFile(archive) as z:

    for name in sorted(z.namelist()):

        if (
            "/per_query/" not in name
            or not name.endswith(".json")
        ):
            continue

        run = json.loads(z.read(name))["t11_run"]

        pool = run["final_candidate_pool"]

        before = copy.deepcopy(pool)

        graph = snapshot(
            pool,
            run["observed_events"]
        )

        plan = original.plan_next_action(
            graph, policy
        )

        assert pool == before

        assert "selected_action" in plan

        checked += 1

assert checked == 100

print("R4A GRAPH SNAPSHOT PREFLIGHT PASS:", checked)
print("No counterfactual replay claimed.")
print("NEW MODEL CALLS: 0")
