#!/usr/bin/env python3
"""Baseline CountGD++ app-style evaluation on the 154-sample PECV set.

This intentionally reuses CountGD++'s app.py inference path:
  sigmoid -> positive/negative split -> Stage 1 CONF_THRESH -> Stage 2 pos>neg -> len(boxes)

No model code or thresholds are changed.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
COUNTGD_DIR = ROOT / "third_party" / "CountGDPlusPlus"
DEFAULT_META = ROOT / "generated" / "presence" / "pecv_count_ground_truth.csv"
DEFAULT_IMAGE_ROOT = ROOT / "data" / "fscd147" / "FSC147_384_V2" / "images_384_VarV2"
DEFAULT_OUT = ROOT / "outputs" / "pecv_countgd_baseline"


def load_countgd():
    # app.py's build_model_and_transforms() expects cfg_app.py and the BERT
    # checkpoint relative to the CountGD++ working directory.
    os.chdir(COUNTGD_DIR)
    sys.path.insert(0, str(COUNTGD_DIR))

    from app import build_model_and_transforms, get_args_parser, get_device, predict

    parser = argparse.ArgumentParser(
        "CountGD++ PECV evaluator",
        parents=[get_args_parser()],
    )
    args = parser.parse_args([])
    args.pretrain_model_path = str(COUNTGD_DIR / "checkpoints" / "countgd_plusplus.pth")
    args.device = "cuda" if get_device().type == "cuda" else "cpu"

    device = get_device()
    model, transform = build_model_and_transforms(args)
    model = model.to(device)
    model.eval()
    return model, transform, device, predict


def metrics(df):
    err = df["pred_count"] - df["gt_count"]
    abs_err = err.abs()

    def mean_bool(s):
        return float(s.mean()) if len(s) else float("nan")

    df["abs_error"] = abs_err
    df["exact"] = df["pred_count"] == df["gt_count"]
    df["within_1"] = abs_err <= 1
    df["direction"] = np.where(err > 0, "over", np.where(err < 0, "under", "exact"))

    pos = df[df["gt_count"] > 0]
    neg = df[df["gt_count"] == 0]

    summary = {
        "num_samples": int(len(df)),
        "positive_samples": int(len(pos)),
        "negative_samples": int(len(neg)),
        "exact_count_accuracy": mean_bool(df["exact"]),
        "within_1_accuracy": mean_bool(df["within_1"]),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(err)))),
        "over_count_rate": mean_bool(df["direction"] == "over"),
        "under_count_rate": mean_bool(df["direction"] == "under"),
        "zero_count_accuracy": mean_bool(df["pred_count"] == 0),
        "positive_mae": float(pos["abs_error"].mean()) if len(pos) else float("nan"),
        "positive_exact_count_accuracy": mean_bool(pos["exact"]),
        "negative_zero_accuracy": mean_bool(neg["pred_count"] == 0),
    }
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, default=DEFAULT_META)
    ap.add_argument("--image-root", type=Path, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--limit", type=int, default=0, help="0 = all samples")
    args = ap.parse_args()

    meta = args.meta.resolve()
    image_root = args.image_root.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta)
    required = {"file_name", "query", "pair_type", "gt_presence", "gt_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {meta}: {sorted(missing)}")

    if args.limit > 0:
        df = df.head(args.limit).copy()

    print("=" * 70)
    print("CountGD++ PECV BASELINE")
    print("=" * 70)
    print(f"Metadata : {meta}")
    print(f"Images   : {image_root}")
    print(f"Samples  : {len(df)}")
    print("Loading CountGD++...")

    model, transform, device, predict = load_countgd()
    print(f"Device   : {device}")
    print("Model loaded.")

    rows = []
    for i, row in df.iterrows():
        image_name = str(row["file_name"])
        query = str(row["query"])
        image_path = image_root / image_name

        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = Image.open(image_path).convert("RGB")
        positive_prompts = {"image": image, "points": []}

        print(f"[{len(rows)+1:03d}/{len(df):03d}] {image_name:>10s} | {query}", flush=True)

        boxes, scores = predict(
            model,
            transform,
            image,
            query,
            positive_prompts,
            [],
            [],
            device,
        )

        pred_count = int(len(boxes))
        gt_count = int(row["gt_count"])

        rows.append({
            "sample_id": int(row["sample_id"]),
            "file_name": image_name,
            "scene_class": str(row["scene_class"]),
            "query": query,
            "pair_type": str(row["pair_type"]),
            "gt_presence": int(row["gt_presence"]),
            "gt_count": gt_count,
            "pred_count": pred_count,
            "mean_score": float(np.mean(scores)) if len(scores) else 0.0,
            "max_score": float(np.max(scores)) if len(scores) else 0.0,
        })

    result = pd.DataFrame(rows)
    summary = metrics(result)

    result_path = out / "countgd_pecv_predictions.csv"
    summary_path = out / "countgd_pecv_summary.json"
    result.to_csv(result_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k:35s}: {v:.6f}")
        else:
            print(f"{k:35s}: {v}")
    print(f"\nPredictions: {result_path}")
    print(f"Summary    : {summary_path}")


if __name__ == "__main__":
    main()
