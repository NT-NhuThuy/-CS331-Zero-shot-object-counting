import os
import json
import zipfile
from pathlib import Path

from c3_bridge import attach_c3

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])

archive = (
    root / "outputs/"
    "E1_DEV100_FINAL_20261124_215310_3244928.zip"
)

results = []

selected = {
    "E1_DEV100_000",
    "E1_DEV100_004",
    "E1_DEV100_079"
}

roster = []

with zipfile.ZipFile(archive) as z:

    for name in sorted(z.namelist()):

        if (
            "/per_query/" not in name
            or not name.endswith(".json")
        ):
            continue

        data = json.loads(z.read(name))

        run = data["t11_run"]

        result = attach_c3(run)

        results.append(result)

        if run["query_id"] in selected:

            roster.append(
                data["roster_row_without_labels"]
            )

            print(json.dumps({
                "query_id": run["query_id"],
                "baseline": result["baseline_count"],
                "fqie_count": result["fqie"]["count"],
                "pair_events": result["pair_events"],
                "safe_iic_eligible":
                    result["safe_iic"]["eligible"],
                "safe_iic_components":
                    len(result["safe_iic"]["components"])
            }, indent=2))

summary = {
    "queries": len(results),
    "changed_from_baseline": sum(
        r["fqie"]["count"] != r["baseline_count"]
        for r in results
    ),
    "pair_events": sum(
        r["pair_events"] for r in results
    ),
    "safe_iic_eligible": sum(
        r["safe_iic"]["eligible"] for r in results
    ),
    "safe_iic_merges": sum(
        len(c["members"]) - 1
        for r in results
        for c in r["safe_iic"]["components"]
    ),
    "gt_used": False,
    "new_model_calls": 0
}

assert summary["queries"] == 100
assert summary["changed_from_baseline"] == 11
assert summary["pair_events"] == 6
assert summary["safe_iic_eligible"] == 36
assert summary["safe_iic_merges"] == 0

assert len(roster) == 3

(work / "c3_replay_report.json").write_text(
    json.dumps(summary, indent=2)
)

with (work / "live_roster.jsonl").open("x") as f:
    for row in roster:
        f.write(json.dumps(row) + "\n")

print(json.dumps(summary, indent=2))

print("R36 C3 CPU REPLAY PASS")
