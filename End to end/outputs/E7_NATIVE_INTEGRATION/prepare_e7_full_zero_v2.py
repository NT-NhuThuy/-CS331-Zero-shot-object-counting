import os
import json
import hashlib

from pathlib import Path
from collections import Counter, defaultdict

root = Path(os.environ["ROOT"])
out = Path(os.environ["E7"])

paths = {
    "inputs": root / "outputs/E2A_LOC_V7_FSC1301/pilot_inputs.jsonl",
    "v7": root / "outputs/E2A_LOC_V7_FSC1301/predictions.jsonl",
    "v75": root / "outputs/E2B_LOC_V75_FSC1301/predictions_1301.jsonl",
    "r6": root / "outputs/R6_ENGINEERING_V1_FSC1301/predictions_1301.jsonl"
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_index(p):

    result = {}

    with p.open() as f:

        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)
            qid = row["query_id"]

            assert qid not in result

            result[qid] = row

    return result


def freeze(path, obj):

    if path.exists():

        assert json.loads(path.read_text()) == obj, (
            "Existing frozen manifest differs: " + str(path)
        )

    else:

        with path.open("x") as f:
            json.dump(obj, f, indent=2, allow_nan=False)


print("=== 1. LOAD FULL EVIDENCE ===")

sources = {}

for name, path in paths.items():

    assert path.is_file(), path

    sources[name] = {
        "path": str(path),
        "sha256": sha(path)
    }

    print(name, sources[name]["sha256"])

assert sources["inputs"]["sha256"] == (
    "b40e4c15d669bb9395b70225fb9862a3f8"
    "afff2f4874a7db265e19e2aecca7f3"
)

assert sources["v75"]["sha256"] == (
    "25b99bb64d76694b73342d6ef1f81f8c8"
    "cdb9d4eeff23df51c0982cf97bc2844"
)

inputs, v7, v75, r6 = (
    read_index(paths[k])
    for k in ("inputs", "v7", "v75", "r6")
)

assert len(inputs) == 1301

assert set(inputs) == set(v7) == set(v75) == set(r6)

print("EXACT QUERY JOIN PASS: 1301/1301")


print("\n=== 2. VERIFY C1 AND BASELINE COVERAGE ===")

ready = []
blocked = []

for qid, row in sorted(inputs.items()):

    a = v7[qid]
    b = v75[qid]

    n = row["baseline_count"]

    assert a["gt_used"] is False
    assert b["gt_used"] is False

    assert a["baseline_count"] == n
    assert b["baseline"] == n
    assert b["loc_v7"] == a["v7_count"]

    trace_path = Path(r6[qid]["trace_file"])

    try:

        trace = json.loads(trace_path.read_text())

        run = trace["t11_run"]
        pool = run["final_candidate_pool"]

        assert run["gt_used"] is False
        assert run["query_id"] == qid

        assert pool["baseline_count"] == n
        assert pool["query_text"] == row["query_text"]

        assert pool["metadata"]["image_sha256"] == (
            row["image_sha256"]
        )

        original = {
            c["candidate_id"]: c
            for c in row["candidates"]
        }

        baseline = {
            c["candidate_id"]: c
            for c in pool["baseline"]
        }

        assert len(original) == len(baseline) == n
        assert set(original) == set(baseline)

        for cid, c in baseline.items():

            ref = original[cid]

            assert c["box_xyxy"] == ref["box_xyxy"]

            assert c["view_id"] == "full"

            assert c["evidence"]["semantic"] == "UNKNOWN"

            assert c["evidence"]["whole_instance"] == "UNKNOWN"

            assert (
                c["provenance"]["detector_extra"]["native_query_index"]
                ==
                ref["provenance"]["detector_extra"]["native_query_index"]
            )

        f = pool["metadata"]["r4b_live_c1"]

        assert f["same_filter"] is True
        assert (
            f["v4_status"] == "PASS"
            or (
                n == 0
                and not baseline
                and not f["per_candidate"]
                and f["v4_status"]
                    == "EMPTY_GRAPH_NOT_APPLICABLE"
            )
        ), "Invalid V4 status"

        assert f["image_sha256"] == row["image_sha256"]
        assert f["query_text"] == row["query_text"]

        assert set(f["per_candidate"]) == set(baseline)

        baseline_runs = [
            d for d in trace["model_detector_runs"]
            if d["view_id"] == "full"
        ]

        assert len(baseline_runs) == 1

        assert f["second_stage_raw_sha256"] == (
            baseline_runs[0]["second_stage_raw_sha256"]
        )

    except (
        AssertionError,
        KeyError,
        TypeError,
        OSError,
        ValueError
    ) as exc:

        blocked.append({
            "query_id": qid,
            "reason": type(exc).__name__ + ": " + str(exc)
        })

        continue

    if b["recovery_accepted"]:

        group = "V75_ACCEPTED"

    elif b["recovery_eligible"]:

        group = "V75_NOT_ACCEPTED"

    elif a["v7_count"] < n:

        group = "V7_LOWER"

    elif a["v7_count"] > n:

        group = "V7_HIGHER"

    else:

        group = "UNCHANGED"

    ready.append({
        "query_id": qid,
        "image_sha256": row["image_sha256"],
        "query_text": row["query_text"],
        "baseline": n,
        "group": group,
        "trace_sha256": sha(trace_path)
    })

print("C1 READY:", len(ready), "/ 1301")
print("C1 BLOCKED:", len(blocked))

for item in blocked[:10]:
    print("BLOCKED:", item)


print("\n=== 3. PREPARE DIAGNOSTIC PILOT 32 ===")

exclude = {
    "FSCQ_10ea39751622dac764cf78f2f724a422",
    "FSCQ_9c91a11ba4acbec1f091a2d8b28cb150",
    "FSCQ_006e3c6dc96f346d3d24d916c96dee8b",
    "FSCQ_715425efaca6a7a1fd8ac942a948dea2",
    "FSCQ_803f5c4bb96013c3339e08a885030be1"
}

excluded_hashes = {
    inputs[qid]["image_sha256"]
    for qid in exclude
    if qid in inputs
}

ordered = sorted(
    ready,
    key=lambda x: hashlib.sha256(
        ("E7_PILOT_SEED_42:" + x["query_id"]).encode()
    ).hexdigest()
)

groups = defaultdict(list)

for item in ordered:
    groups[item["group"]].append(item)

quotas = {
    "V75_ACCEPTED": 4,
    "V75_NOT_ACCEPTED": 4,
    "V7_LOWER": 8,
    "V7_HIGHER": 4,
    "UNCHANGED": 12
}

pilot = []
seen_images = set(excluded_hashes)


def add(item):

    digest = item["image_sha256"]

    if digest in seen_images:
        return False

    pilot.append(item)
    seen_images.add(digest)

    return True


for group, quota in quotas.items():

    added = 0

    for item in groups[group]:

        if add(item):
            added += 1

        if added >= quota:
            break


for item in ordered:

    if len(pilot) >= 32:
        break

    add(item)


assert len(pilot) == 32

assert len({
    x["image_sha256"] for x in pilot
}) == 32

old_manifest = json.loads(
    (out / "e7_full_input_manifest.json").read_text()
)

ready_index = {
    item["query_id"]: item
    for item in ready
}

for item in old_manifest["pilot"]:
    assert ready_index[item["query_id"]] == item

pilot = old_manifest["pilot"]

report = {
    "sources": sources,
    "total_queries": 1301,
    "c1_ready": len(ready),
    "c1_blocked": blocked,
    "full_ready": len(ready) == 1301,
    "pilot": pilot,
    "full": ready,
    "pilot_selection": "PROPOSAL_STRATIFIED_HASH_SEED_42",
    "source_disjoint_verified": False,
    "gt_used": False
}

freeze(
    out / "e7_full_input_manifest_zero_v2.json",
    report
)

print("PILOT:", len(pilot))

print(
    "PILOT GROUPS:",
    dict(Counter(x["group"] for x in pilot))
)

print("FULL DATA READY:", report["full_ready"])

print("GT USED: FALSE")
print("E7.4.1 INPUT PREPARATION COMPLETE")
