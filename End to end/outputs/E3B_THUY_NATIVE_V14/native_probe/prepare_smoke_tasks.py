#!/usr/bin/env python3
"""Lock a bounded two-case task list without reading posthoc labels."""
import json

from prepare_manifest import HERE, jsonl, rows, write_once


def task(case, family, regions, cap):
    return {"task_id": f"{case}_{family}_{'_'.join(map(str, regions))}", "case_id": case,
            "family": family, "region_indices": regions, "max_new_tokens": cap,
            "max_input_tokens": 8192}


def main():
    pickup = next(x for x in rows(HERE / "cases_input.jsonl") if x["case_id"] == "case_04")
    ownership = rows(HERE / "ownership_case_input.jsonl")[0]
    assert len(pickup["regions"]) == len(ownership["regions"]) == 3
    out = []
    for case in ("case_04", "ownership_01"):
        out.extend(task(case, "native_region_caption", [i], 256) for i in range(3))
        if case == "case_04":
            out.extend(task(case, "unary_query_yesno", [i], 64) for i in range(3))
            pairs = [(0, 1), (0, 2)]
        else:
            out.extend(task(case, "pairwise_owner_yesno", [2, i], 64) for i in (0, 1))
            pairs = [(2, 0), (2, 1)]
        out.extend(task(case, "native_pairwise_relation", list(pair), 384) for pair in pairs)
        grounding_regions = (0, 2) if case == "case_04" else (0, 1)
        out.extend(task(case, "native_grounding_from_caption", [i], 256) for i in grounding_regions)
        out.append(task(case, "experimental_joint_assignment", [0, 1, 2], 512))
    assert len(out) == 21 and len({t["task_id"] for t in out}) == 21
    assert sum(t["max_new_tokens"] for t in out) == 5440
    budget = {"state": "locked_before_model_output", "cases": ["case_04", "ownership_01"],
              "caption_only_duplicate_branch_calls": 0,
              "generation_calls_max": 21, "generation_calls_pickup": 11,
              "generation_calls_ownership": 10,
              "output_tokens_max": 5440, "input_tokens_max_per_call": 8192,
              "input_tokens_aggregate_cap": 21 * 8192,
              "vq_region_encodes_max": 6, "vq_region_roundtrip_decodes_max": 6,
              "vq_grounding_decodes_max": 4,
              "joint_assignment_calls_included": 2,
              "labels_read_by_task_generator": False}
    write_once(HERE / "smoke_tasks.jsonl", jsonl(out))
    write_once(HERE / "smoke_budget.json", json.dumps(budget, indent=2) + "\n")
    print(json.dumps(budget, indent=2))


if __name__ == "__main__":
    main()
