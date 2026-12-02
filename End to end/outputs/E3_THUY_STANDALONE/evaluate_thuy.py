import os
import sys
import csv
import json
import math
import hashlib

from pathlib import Path
from collections import Counter

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])

sys.path.insert(0, str(work / "original"))

from bidirectional_evidence_controller import reconcile
from freeze_bidirectional_decisions import decision, iou
from safe_iic import safe_cluster

r6 = root / "outputs/R6_ENGINEERING_V1_FSC1301"
loc = root / "outputs/E2B_LOC_V75_FSC1301"

raw = (r6 / "predictions_1301.jsonl").read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    "cf89caccfa37cc15da7fe48c47f58743"
    "d20712b7b7eda4a236588873389ab948"
)

rows = [
    json.loads(s)
    for s in raw.splitlines()
    if s.strip()
]

assert len(rows) == 1301
assert len({r["query_id"] for r in rows}) == 1301

stats = Counter()
predictions = []

print("=== 1. ORIGINAL FQIE + SAFE IIC REPLAY ===")

for number, row in enumerate(rows, 1):

    data = json.loads(
        Path(row["trace_file"]).read_text()
    )

    run = data["t11_run"]
    pool = run["final_candidate_pool"]

    assert run["gt_used"] is False
    assert run["query_id"] == row["query_id"]
    assert len(pool["baseline"]) == row["baseline"]

    states = {}
    pairs = []

    for event in run["observed_events"]:

        op = event["op"]
        stats["event:" + op] += 1

        if op in ("REGION_SEMANTIC", "REGION_WHOLE"):

            cid = event["candidate_id"]

            field = (
                "semantic"
                if op == "REGION_SEMANTIC"
                else "whole"
            )

            verdict = event["verdict"]

            assert verdict in ("YES", "NO", "UNKNOWN")

            d = states.setdefault(cid, {
                "semantic": "UNKNOWN",
                "whole": "UNKNOWN"
            })

            d[field] = verdict

        elif op == "PAIR_IDENTITY":

            relation = event["relation"]

            assert relation in (
                "SAME", "DIFFERENT", "UNKNOWN"
            )

            pairs.append({
                "a": event["a"],
                "b": event["b"],
                "decision": {
                    "SAME": "YES",
                    "DIFFERENT": "NO",
                    "UNKNOWN": "UNKNOWN"
                }[relation]
            })

        else:
            raise ValueError(
                f"Unexpected evidence event: {op}"
            )

    def convert(c, role):

        cid = c["candidate_id"]

        d = states.get(cid, {
            "semantic": "UNKNOWN",
            "whole": "UNKNOWN"
        })

        stats[role + "_candidates"] += 1

        if "UNKNOWN" not in d.values():
            stats[role + "_both_evidence"] += 1

        return {
            "instance_id": cid,
            "candidate_id": cid,
            "query_id": number,
            "role": role,
            "box_xyxy": c["box_xyxy"],
            "view_id": c["view_id"],
            "semantic": d["semantic"],
            "whole_instance": d["whole"],
            "decision": decision(d)
        }

    baseline = [
        convert(c, "baseline")
        for c in pool["baseline"]
    ]

    rescue = [
        convert(c, "rescue")
        for c in pool["rescue"]
    ]

    all_ids = {
        c["candidate_id"] for c in baseline + rescue
    }

    assert len(all_ids) == len(baseline) + len(rescue)
    assert set(states) <= all_ids

    # Original FQIE baseline-matching rule.
    for r in rescue:

        best = max(
            [
                (
                    iou(r["box_xyxy"], b["box_xyxy"]),
                    b["instance_id"]
                )
                for b in baseline
            ],
            default=(0.0, None)
        )

        if best[0] >= 0.5:
            r["matched_baseline_id"] = best[1]

    result = reconcile(number, baseline, rescue)

    fqie = int(result["count"])

    rejected_ids = {
        x["instance_id"]
        for x in result["rejected_regions"]
    }

    retained = [
        c for c in baseline
        if c["instance_id"] not in rejected_ids
    ]

    additions = [
        c for c in result["accepted_instances"]
        if c["role"] == "rescue"
        and not c.get("matched_baseline_id")
    ]

    counted = retained + additions

    assert len(counted) == fqie

    # Original Safe IIC on counted instances only:
    # matched rescues are already excluded.
    identity = safe_cluster(counted, pairs)

    removed = sum(
        len(c["members"]) - 1
        for c in identity["components"]
    )

    final = fqie - removed

    assert final >= 0

    stats["identity_merges"] += removed
    stats["rejected_baseline"] += len(rejected_ids)
    stats["accepted_rescue"] += len(additions)

    stats["r6_fqie_mismatch"] += (
        fqie != row["fqie"]
    )

    predictions.append({
        "query_id": row["query_id"],
        "baseline": row["baseline"],
        "fqie": fqie,
        "thuy_count": final,
        "rejected_baseline_ids": sorted(rejected_ids),
        "accepted_rescue_ids": sorted(
            c["candidate_id"] for c in additions
        ),
        "identity_removed": removed,
        "gt_used": False
    })

    if number % 200 == 0:
        print("REPLAY:", number, "/1301", flush=True)

print(json.dumps(dict(stats), indent=2))

assert len(predictions) == 1301

out = work / "predictions_1301.jsonl"

content = "".join(
    json.dumps(r) + "\n"
    for r in predictions
)

out.write_text(content)

digest = hashlib.sha256(
    content.encode()
).hexdigest()

print("PREDICTIONS SHA256:", digest)
print("FROZEN BEFORE EVALUATION")

print("\n=== 2. SHARED FSC1301 EVALUATION ===")

with (loc / "paired_results_1301.csv").open() as f:
    labels = {
        r["query_id"]: r
        for r in csv.DictReader(f)
    }

assert len(labels) == 1301
assert set(labels) == {
    r["query_id"] for r in predictions
}

results = []

for p in predictions:

    y = labels[p["query_id"]]

    assert p["baseline"] == int(y["baseline"])

    results.append({
        "query_id": p["query_id"],
        "gt": int(y["gt"]),
        "baseline": p["baseline"],
        "thu": float(y["thu"]),
        "loc": int(y["loc_combined"]),
        "thuy_fqie": p["fqie"],
        "thuy": p["thuy_count"]
    })

pos = [r for r in results if r["gt"] > 0]
neg = [r for r in results if r["gt"] == 0]

assert len(pos) == 1190
assert len(neg) == 111

def mae(data, key):
    return sum(
        abs(r[key] - r["gt"])
        for r in data
    ) / len(data)

metrics = {}

print(
    f"{'METHOD':<24}"
    f"{'MAE':>10}"
    f"{'RMSE':>10}"
    f"{'P-MAE':>10}"
    f"{'A-MAE':>10}"
    f"{'AZA%':>10}"
    f"{'FZR+%':>10}"
)

for name, key in [
    ("CountGD++", "baseline"),
    ("Thu Joint + CLIP", "thu"),
    ("Loc V7 + V7.5", "loc"),
    ("Thuy FQIE replay", "thuy_fqie"),
    ("Thuy FQIE + Safe IIC", "thuy")
]:

    m = {
        "MAE": mae(results, key),
        "RMSE": math.sqrt(
            sum(
                (r[key] - r["gt"])**2
                for r in results
            ) / len(results)
        ),
        "P_MAE": mae(pos, key),
        "A_MAE": mae(neg, key),
        "AZA": sum(
            r[key] == 0 for r in neg
        ) / len(neg),
        "FZR_positive": sum(
            r[key] == 0 for r in pos
        ) / len(pos)
    }

    metrics[name] = m

    print(
        f"{name:<24}"
        f"{m['MAE']:>10.4f}"
        f"{m['RMSE']:>10.4f}"
        f"{m['P_MAE']:>10.4f}"
        f"{m['A_MAE']:>10.4f}"
        f"{100*m['AZA']:>10.2f}"
        f"{100*m['FZR_positive']:>10.2f}"
    )

summary = {
    "status": "E3_THUY_FIXED_EVIDENCE_REPLAY_COMPLETE",
    "queries": 1301,
    "metrics": metrics,
    "evidence_stats": dict(stats),
    "predictions_sha256": digest,
    "dataset_status": "EXPOSED_REFERENCE",
    "evidence_origin": "R6_ENGINEERING_V1",
    "historical_verifier_parity": False,
    "independent_routing": False,
    "new_gpu_calls": 0
}

(work / "final_metrics.json").write_text(
    json.dumps(summary, indent=2)
)

with (work / "paired_results_1301.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

print("\nNEW GPU CALLS: 0")
print("E3 THUY EVALUATION COMPLETE")
