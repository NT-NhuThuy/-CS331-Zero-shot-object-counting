#!/usr/bin/env python3
"""Bounded, opt-in native CycleGRPO smoke; NEVER runs by default.

Stages are separate processes so Qwen3VL and VQ-SAM2 need not coexist on GPU.
No labels, GT, CountGD inference, training, or model downloads are used.
Runtime paths remain unverified until separately supplied and inspected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from capability_parser import (
    clean_jpeg_data_url, experimental_joint_message, native_caption_message,
    native_grounding_message, native_relation_message, pairwise_owner_yesno_message,
    parse_joint_assignment, parse_native_mask_tokens, unary_query_yesno_message,
)
from native_bridge import (decode_grounding_tokens_native,
                           encode_rectangle_region_native, generate_native_message)
from prepare_manifest import HERE, rows
from runtime_gate import SOURCE, inspect_lock


def write_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def locked_case(case_id: str) -> dict:
    cases = rows(HERE / "cases_input.jsonl") + rows(HERE / "ownership_case_input.jsonl")
    case = next((c for c in cases if c["case_id"] == case_id), None)
    if case is None or len(case["regions"]) != 3:
        raise ValueError("smoke case must be one of the two locked three-region cases")
    path = Path(case["image_path"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != case["image_sha256"]:
        raise ValueError("source image hash mismatch")
    return case


def gpu_gate(min_free_gib: float):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no CPU fallback for model run")
    if min_free_gib < 18:
        raise ValueError("minimum free VRAM gate cannot be lowered below 18 GiB")
    free, total = torch.cuda.mem_get_info()
    if free < min_free_gib * 1024**3:
        raise RuntimeError(f"free VRAM {free / 1024**3:.2f} GiB below gate {min_free_gib:.2f} GiB")
    return torch, {"gpu": torch.cuda.get_device_name(), "free_gib": free / 1024**3,
                   "total_gib": total / 1024**3, "required_free_gib": min_free_gib}


def load_vq(lock):
    import hydra
    import torch
    sys.path.insert(0, str(SOURCE))
    from projects.transformers.vq_sam2 import VQ_SAM2, VQ_SAM2Config, SAM2Config

    config_dir = SOURCE / "projects/transformers/vq_sam2/sam2/sam2_configs"
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        sam_cfg = SAM2Config(cfg_path="sam2.1_hiera_l.yaml", ckpt_path=lock["sam2_path"])
        cfg = VQ_SAM2Config(sam2_config=sam_cfg, codebook_size=256, codebook_depth=2,
                            shared_codebook=False, latent_dim=256)
    model = VQ_SAM2(cfg).cuda().eval()
    # Refuse any pickle fallback; checkpoint must load as a plain state dict.
    state = torch.load(lock["vq_sam2_path"], map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    return model


def load_qwen(lock):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model_dir = lock["model_dir"]
    processor = AutoProcessor.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False)
    required = {"<|mt_start|>", "<|mt_end|>", "<|mt_0000|>", "<|mt_0255|>",
                "<|mt_0256|>", "<|mt_0511|>"}
    missing = sorted(required - set(processor.tokenizer.get_vocab()))
    if missing:
        raise RuntimeError(f"native mask tokens absent from local tokenizer: {missing}")
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype="auto", local_files_only=True, trust_remote_code=False).cuda().eval()
    return model, processor


def encode(case, lock, case_dir):
    started = time.monotonic()
    if case_dir.exists():
        raise FileExistsError(f"refusing restart/overwrite: {case_dir}")
    case_dir.mkdir(parents=True)
    torch, gate = gpu_gate(18)
    vq = load_vq(lock)
    decoded_dir = case_dir / "roundtrip_decoded"
    decoded_dir.mkdir()
    encoded = []
    for region in case["regions"]:
        tag = f"{case['case_id']}__{region['proposal_id'].replace(':', '_')}"
        item = encode_rectangle_region_native(
            case["image_path"], region["bbox_xyxy"], vq,
            save_input_mask_path=str(case_dir / "input_masks" / f"{tag}__input_mask.png"))
        parsed = decode_grounding_tokens_native(
            case["image_path"], item["mask_tokens"], vq,
            save_mask_dir=str(case_dir / "roundtrip_tmp" / tag))
        if parsed["status"] != "decoded" or len(parsed["localizations"]) != 1:
            raise RuntimeError("native region token roundtrip failed")
        source = Path(parsed["localizations"][0]["mask_path"])
        destination = decoded_dir / f"{tag}__decoded_mask.png"
        shutil.copyfile(source, destination)
        encoded.append({"proposal_id": region["proposal_id"], "mask_tokens": item["mask_tokens"],
                        "mask_origin": item["mask_origin"], "input_mask_path": item["input_mask_path"],
                        "roundtrip_mask_path": str(destination),
                        "roundtrip_localization": parsed["localizations"][0]})
    write_new(case_dir / "encodings.json", {"case_id": case["case_id"], "regions": encoded,
                                            "resource_gate": gate,
                                            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
                                            "wall_seconds": time.monotonic() - started,
                                            "semantic_correctness": "unverified"})
    print(json.dumps({"stage": "encode", "case_id": case["case_id"], "regions": len(encoded),
                      "roundtrip_visual_review_required_before_generate": True}))


def task_message(task, case, tokens, completed):
    ids = task["region_indices"]
    image_ref = clean_jpeg_data_url(case["image_path"])
    family = task["family"]
    if family == "native_region_caption":
        return native_caption_message(tokens[ids[0]], image_ref)
    if family == "unary_query_yesno":
        q = next(x["query_text"] for x in rows(HERE / "projection_queries.jsonl")
                 if x["case_id"] == case["case_id"])
        return unary_query_yesno_message(tokens[ids[0]], q, image_ref)
    if family == "pairwise_owner_yesno":
        return pairwise_owner_yesno_message(tokens[ids[0]], tokens[ids[1]], image_ref)
    if family == "native_pairwise_relation":
        return native_relation_message(tokens[ids[0]], tokens[ids[1]], image_ref)
    if family == "native_grounding_from_caption":
        dependency = f"{case['case_id']}_native_region_caption_{ids[0]}"
        raw = completed[dependency]["raw_response"]
        if not raw.strip() or len(raw) > 512 or parse_native_mask_tokens(raw)["status"] == "mask_tokens_valid":
            raise ValueError("generated caption unsuitable for unedited grounding control")
        return native_grounding_message(raw, image_ref)
    if family == "experimental_joint_assignment":
        return experimental_joint_message([(f"r{i}", tokens[i]) for i in range(3)], image_ref)
    raise ValueError(f"unknown locked task family: {family}")


def generate(case, lock, case_dir):
    started = time.monotonic()
    encoded = json.loads((case_dir / "encodings.json").read_text())
    if [r["proposal_id"] for r in encoded["regions"]] != [r["proposal_id"] for r in case["regions"]]:
        raise ValueError("region/order mismatch with locked input")
    output = case_dir / "generations"
    if output.exists():
        raise FileExistsError(f"refusing restart/overwrite: {output}")
    output.mkdir()
    torch, gate = gpu_gate(18)
    model, processor = load_qwen(lock)
    tokens = [r["mask_tokens"] for r in encoded["regions"]]
    tasks = [t for t in rows(HERE / "smoke_tasks.jsonl") if t["case_id"] == case["case_id"]]
    expected = 11 if case["case_id"] == "case_04" else 10
    if len(tasks) != expected:
        raise ValueError("locked per-case call count mismatch")
    completed = {}
    for task in tasks:
        messages = task_message(task, case, tokens, completed)
        result = generate_native_message(model, processor, messages,
                                         task["max_new_tokens"], task["max_input_tokens"])
        result.update({"task_id": task["task_id"], "case_id": case["case_id"],
                       "family": task["family"], "region_indices": task["region_indices"],
                       "max_new_tokens": task["max_new_tokens"],
                       "prompt_text": messages[0]["content"][1]["text"],
                       "image_sha256": case["image_sha256"]})
        if task["family"] == "experimental_joint_assignment":
            result["joint_parse"] = parse_joint_assignment(
                result["raw_response"], {"r0", "r1", "r2"},
                (case["image_width"], case["image_height"]))
        write_new(output / f"{task['task_id']}.json", result)
        completed[task["task_id"]] = result
    write_new(case_dir / "generation_summary.json", {
        "case_id": case["case_id"], "calls": len(completed),
        "input_tokens": sum(x["input_tokens"] for x in completed.values()),
        "output_tokens": sum(x["output_tokens"] for x in completed.values()),
        "generation_seconds": sum(x["generation_seconds"] for x in completed.values()),
        "wall_seconds": time.monotonic() - started,
        "resource_gate": gate, "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "semantic_correctness": "unverified"})
    print(json.dumps({"stage": "generate", "case_id": case["case_id"], "calls": len(completed),
                      "labels_read": False, "count_selector": False}))


def decode(case, lock, case_dir):
    started = time.monotonic()
    if not (case_dir / "generation_summary.json").is_file():
        raise RuntimeError("generation stage incomplete")
    report_path = case_dir / "grounding_decode_summary.json"
    if report_path.exists():
        raise FileExistsError(f"refusing overwrite: {report_path}")
    tasks = [t for t in rows(HERE / "smoke_tasks.jsonl")
             if t["case_id"] == case["case_id"] and t["family"] == "native_grounding_from_caption"]
    generated = [json.loads((case_dir / "generations" / f"{t['task_id']}.json").read_text()) for t in tasks]
    valid = [g for g in generated if parse_native_mask_tokens(g["raw_response"])["status"] == "mask_tokens_valid"]
    if valid:
        torch, gate = gpu_gate(18)
        vq = load_vq(lock)
    else:
        torch, gate, vq = None, None, None
    results = []
    for g in generated:
        if g in valid:
            parsed = decode_grounding_tokens_native(
                case["image_path"], g["raw_response"], vq,
                save_mask_dir=str(case_dir / "grounding_masks" / g["task_id"]))
        else:
            parsed = parse_native_mask_tokens(g["raw_response"])
        results.append({"task_id": g["task_id"], "decode": parsed,
                        "semantic_correctness": "unverified"})
    write_new(report_path, {"case_id": case["case_id"], "grounding_calls": len(generated),
                            "native_decode_calls": len(valid), "results": results,
                            "resource_gate": gate,
                            "peak_vram_gib": torch.cuda.max_memory_allocated() / 1024**3 if torch else 0,
                            "wall_seconds": time.monotonic() - started,
                            "labels_read": False})
    print(json.dumps({"stage": "decode", "case_id": case["case_id"],
                      "native_decode_calls": len(valid), "semantic_correctness": "unverified"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["preflight", "encode", "generate", "decode"], required=True)
    ap.add_argument("--lock", type=Path, required=True)
    ap.add_argument("--case-id", choices=["case_04", "ownership_01"])
    ap.add_argument("--run-dir", type=Path)
    ap.add_argument("--min-free-vram-gib", type=float, default=18)
    ap.add_argument("--execute", action="store_true",
                    help="Explicit flag required for every GPU stage after user approval")
    args = ap.parse_args()
    gate = inspect_lock(args.lock)
    if args.stage == "preflight":
        print(json.dumps(gate, indent=2))
        return
    if gate["blockers"]:
        raise RuntimeError("CPU lock gate failed: " + "; ".join(gate["blockers"]))
    if not args.execute or not args.case_id or not args.run_dir:
        raise ValueError("GPU stages require --execute, --case-id and --run-dir")
    if args.min_free_vram_gib < 18:
        raise ValueError("free VRAM gate cannot be lowered below 18 GiB")
    case = locked_case(args.case_id)
    case_dir = args.run_dir.resolve() / args.case_id
    if args.stage == "encode":
        # Check free memory before importing model; no new run directory if busy.
        gpu_gate(args.min_free_vram_gib)
        encode(case, json.loads(args.lock.read_text()), case_dir)
    elif args.stage == "generate":
        gpu_gate(args.min_free_vram_gib)
        generate(case, json.loads(args.lock.read_text()), case_dir)
    else:
        gpu_gate(args.min_free_vram_gib)
        decode(case, json.loads(args.lock.read_text()), case_dir)


if __name__ == "__main__":
    main()
