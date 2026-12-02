#!/usr/bin/env python3
"""Freeze four existing development review cases without GT in model inputs."""
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEV = ROOT / "target_aware_counting/output/new_semantic_failure_cohort_dev_20261025_v1"
FROZEN = DEV / "frozen_feature_triplet_review_v3"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_once(path, payload):
    if path.exists():
        if path.read_text() != payload:
            raise FileExistsError(f"locked artifact differs: {path}")
    else:
        path.write_text(payload)


def jsonl(records):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)


def main():
    queries = {int(x["query_id"]): x for x in rows(DEV / "input/inference_queries.jsonl")}
    semantic = {int(x["query_id"]): x for x in rows(DEV / "semantic_score_audit/scorer_input.jsonl")}
    semantic_labels = {int(x["query_id"]): x for x in rows(DEV / "semantic_score_audit/labels_posthoc.jsonl")}
    triplets = {x["triplet_id"]: x for x in rows(FROZEN / "triplet_queue.jsonl")}
    with (FROZEN / "assistant_review.tsv").open() as stream:
        triplet_labels = {x["triplet_id"]: x for x in csv.DictReader(stream, delimiter="\t")}
    selected = [("case_01", "semantic", 12), ("case_02", "semantic", 208),
                ("case_03", "identity", "triplet_003"), ("case_04", "identity", "triplet_010")]
    inputs, labels, projection = [], [], []
    for case_id, kind, key in selected:
        source = semantic[key] if kind == "semantic" else triplets[key]
        qid = int(source["query_id"])
        query = queries[qid]
        image = Path(query["image_path"])
        assert image.is_file() and sha(image) == query["image_sha256"]
        if kind == "semantic":
            candidates = source["candidates"]
            regions = [{"proposal_id": c["candidate_id"], "bbox_xyxy": c["bbox_xyxy"],
                        "native_score": c["native_score"], "forward": "F2_M0",
                        "view": "full"} for c in candidates]
            lab = semantic_labels[qid]
            label = {"case_id": case_id, "review_source": str(DEV / "semantic_score_audit/labels_posthoc.jsonl"),
                     "review_image_file": lab["review_image_file"], "review_status": lab["status"],
                     "candidate_labels": lab["candidate_labels"], "review_scope": "single_assistant_posthoc"}
        else:
            candidates = [source["a"], source["b_same"], source["c_different"]]
            regions = [{"proposal_id": c["candidate_id"], "bbox_xyxy": c["bbox_xyxy"],
                        "native_score": c["native_score"], "forward": "F1_raw",
                        "view": c["candidate_id"].split(":")[1]} for c in candidates]
            lab = triplet_labels[key]
            assert lab["label"] == "matched_identity" and lab["confidence"] == "high"
            label = {"case_id": case_id, "review_source": str(FROZEN / "assistant_review.tsv"),
                     "review_image_file": source["review_image"], "review_label": lab["label"],
                     "review_confidence": lab["confidence"], "review_note": lab["note"],
                     "same_instance": [source["a"]["candidate_id"], source["b_same"]["candidate_id"]],
                     "different_instance": [source["a"]["candidate_id"], source["c_different"]["candidate_id"]],
                     "part_owner_label": "unverified", "review_scope": "single_assistant_posthoc"}
        input_row = {"case_id": case_id, "source_image_id": query["source_image_id"],
                     "image_path": str(image), "image_sha256": query["image_sha256"],
                     "image_width": query["width"], "image_height": query["height"],
                     "region_source": "locked_CountGD_proposals", "regions": regions,
                     "stage1_query_hidden": True, "native_region_encoding": "pending_VQ_SAM2"}
        assert all(0 <= c["bbox_xyxy"][0] < c["bbox_xyxy"][2] <= query["width"] and
                   0 <= c["bbox_xyxy"][1] < c["bbox_xyxy"][3] <= query["height"] for c in regions)
        assert not ({"caption", "target_text", "status", "gt_box_xyxy", "labels"} & input_row.keys())
        inputs.append(input_row)
        labels.append(label)
        projection.append({"case_id": case_id, "query_id": qid, "query_text": query["caption"],
                           "stage": "query_projection_only_after_region_observation"})
    write_once(HERE / "cases_input.jsonl", jsonl(inputs))
    write_once(HERE / "projection_queries.jsonl", jsonl(projection))
    write_once(HERE / "labels_posthoc.jsonl", jsonl(labels))
    print(json.dumps({"cases": len(inputs), "regions": sum(len(c["regions"]) for c in inputs),
                      "unique_sources": len({c["source_image_id"] for c in inputs}),
                      "stage1_query_or_labels_in_input": False}))


if __name__ == "__main__":
    main()
