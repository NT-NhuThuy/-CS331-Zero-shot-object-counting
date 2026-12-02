import os
import sys
import json
import hashlib

from pathlib import Path
from collections import Counter

root = Path(os.environ["ROOT"])
work = Path(os.environ["WORK"])

original = root / "outputs/E3_THUY_STANDALONE/original"

source = original / "route_bidirectional_tasks.py"

assert hashlib.sha256(source.read_bytes()).hexdigest() == (
    "0675fa4398a624dd2aafe3848694e7330"
    "ef1bd010d091038dc83f13f2cd6073c"
)

sys.path.insert(0, str(original))

from route_bidirectional_tasks import route

r6 = root / "outputs/R6_ENGINEERING_V1_FSC1301"

raw = (r6 / "predictions_1301.jsonl").read_bytes()

assert hashlib.sha256(raw).hexdigest() == (
    "cf89caccfa37cc15da7fe48c47f58743"
    "d20712b7b7eda4a236588873389ab948"
)

rows = sorted(
    [json.loads(s) for s in raw.splitlines() if s.strip()],
    key=lambda r: r["query_id"]
)

assert len(rows) == 1301

stats = Counter()
selected = []

print("=== ORIGINAL SER-8 BASELINE ROUTING ===")

for i, row in enumerate(rows, 1):

    data = json.loads(
        Path(row["trace_file"]).read_text()
    )

    run = data["t11_run"]

    assert run["gt_used"] is False
    assert run["query_id"] == row["query_id"]

    roster = data["roster_row_without_labels"]

    baseline = run["final_candidate_pool"]["baseline"]

    assert len(baseline) == row["baseline"]

    tasks = []

    for c in baseline:

        tasks.append({
            "task_id": c["candidate_id"],
            "query_id": i,
            "neutral_query_id": row["query_id"],
            "role": "baseline",
            "instance_id": c["candidate_id"],
            "box_xyxy": c["box_xyxy"],
            "proposal_score": c["confidence"],
            "query_text": roster["query_text"],
            "image_path": roster["image_path"]
        })

    routed = route(tasks, budget=8)

    chosen = [
        r for r in routed
        if r["route_selected"]
    ]

    assert len(chosen) == min(8, len(baseline))

    selected.extend(chosen)

    stats["queries"] += 1
    stats["baseline_candidates"] += len(baseline)
    stats["selected"] += len(chosen)
    stats["deferred"] += len(baseline) - len(chosen)

    if i % 200 == 0:
        print("ROUTED:", i, "/1301", flush=True)

assert stats["baseline_candidates"] == 81359

assert len({
    (r["neutral_query_id"], r["task_id"])
    for r in selected
}) == len(selected)

out = work / "ser8_baseline_tasks.jsonl"

content = "".join(
    json.dumps(r) + "\n"
    for r in selected
)

if out.exists():
    assert out.read_text() == content
else:
    out.write_text(content)

report = {
    **dict(stats),
    "budget": 8,
    "baseline_coverage": (
        stats["selected"] / stats["baseline_candidates"]
    ),
    "planned_unary_calls": 2 * stats["selected"],
    "tasks_sha256": hashlib.sha256(content.encode()).hexdigest(),
    "gt_used": False,
    "new_gpu_calls": 0,
    "rescue_included": False,
    "status": "SER8_BASELINE_ROUTING_READY"
}

(work / "ser8_preflight.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("SER8 ROUTING COMPLETE")
