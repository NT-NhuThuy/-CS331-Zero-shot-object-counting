import os
import json
import zipfile

from pathlib import Path

from joint_reconciliation import audit

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])
r4e = Path(os.environ["R4E"])

dev = []

archive = (
    root / "outputs/"
    "E1_DEV100_FINAL_20261124_215310_3244928.zip"
)

with zipfile.ZipFile(archive) as z:

    for name in sorted(z.namelist()):

        if (
            "/per_query/" not in name
            or not name.endswith(".json")
        ):
            continue

        dev.append(
            audit(json.loads(z.read(name)))
        )

assert len(dev) == 100

assert sum(
    r["fqie_count"] != r["baseline_count"]
    for r in dev
) == 11

live = []

for p in sorted(
    (r4e / "live/per_query").glob("*.json")
):

    data = json.loads(p.read_text())

    result = audit(data)

    previous = data["t11_run"][
        "c3_original_diagnostic"
    ]

    assert result["fqie_count"] == (
        previous["fqie"]["count"]
    )

    assert result[
        "evaluation_fallback_count"
    ] == previous["fallback_count"]

    live.append(result)

    print(json.dumps(result, indent=2))

assert len(live) == 3

summary = {
    "status": "PASS_ENGINEERING_RECONCILIATION",
    "dev_replay_queries": len(dev),
    "live_trace_queries": len(live),
    "dev_verified_duplicate_removals": sum(
        len(r["verified_duplicate_removals"])
        for r in dev
    ),
    "live_verified_duplicate_removals": sum(
        len(r["verified_duplicate_removals"])
        for r in live
    ),
    "strict_contract_preserved": True,
    "new_model_calls": 0,
    "gt_used": False,
    "calibration_used": False,
    "g0": "HOLD",
    "operational_count_correction_authorized": False,
    "live_results": live
}

(work / "r4f_report.json").write_text(
    json.dumps(summary, indent=2)
)

print(json.dumps(summary, indent=2))

print("R4F JOINT RECONCILIATION PASS")
