from pathlib import Path
import argparse, contextlib, hashlib, io, json, os, sys
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score

R = Path(__file__).resolve().parents[1]
B = R / "outputs/joint_semantic_counting_v1"

P = R / "generated/fsc147_presence_v4/test_pairs_1301.csv"
PRES = R / "outputs/fsc147_presence_v4/official_test_v2/official_test_predictions.csv"
CLIP = R / "outputs/fsc147_presence_v4/official_test_v2/test_clip_scores.csv"
U = B / "p14_06_unified_matched_v1/unified_predictions.csv"
A3 = B / "p14_07b_a3_fullraw_fsc_unified_v1/a3_unified_1301_predictions.csv"
CK = B / "s1_verifier_a3_clip_v1/s1_a3_seed42/best.pt"
OUT = B / "p14_11_a3_textonly_unified_v1"

THR = 0.9910586476325989
CKHASH = "683e6009a0dad1f1f5bf9d1d1bb1b61365d82b1e0d844bf47de2e9ca17b62dc5"

def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def atomic_csv(p, df):
    t = p.with_name(p.name + ".tmp")
    df.to_csv(t, index=False)
    os.replace(t, p)

def atomic_json(p, obj):
    t = p.with_name(p.name + ".tmp")
    t.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(t, p)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--end", type=int, default=1190)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    assert 1 <= args.end <= 1190
    assert args.end % 25 == 0 or args.end == 1190

    pairs = pd.read_csv(P)
    unified = pd.read_csv(U)
    presence = pd.read_csv(PRES)
    prior = pd.read_csv(A3)
    clip = pd.read_csv(CLIP)

    assert len(pairs) == len(unified) == len(presence) == len(prior) == len(clip) == 1301
    assert all(d.pair_id.is_unique for d in (pairs, unified, presence, prior, clip))
    assert pairs.pair_id.tolist() == unified.pair_id.tolist() == prior.pair_id.tolist()

    label = pairs.presence_label.to_numpy(int)
    assert np.array_equal(label, np.r_[np.ones(1190, int), np.zeros(111, int)])
    assert np.array_equal(label, prior.presence_label.to_numpy(int))
    assert (pairs.num_exemplars.iloc[1190:].to_numpy(int) == 0).all()

    presence = pairs[["pair_id", "file_name", "query"]].merge(
        presence[[
            "pair_id", "file_name", "query",
            "native_count", "presence_prediction_clip"
        ]],
        on=["pair_id", "file_name", "query"],
        validate="one_to_one",
        sort=False
    )

    clip = pairs[["pair_id", "file_name", "query"]].merge(
        clip[["pair_id", "file_name", "query", "clip_cosine"]],
        on=["pair_id", "file_name", "query"],
        validate="one_to_one",
        sort=False
    )

    assert np.isfinite(presence.native_count).all()
    assert np.isfinite(clip.clip_cosine).all()
    assert sha(CK) == CKHASH, "Frozen A3 checkpoint mismatch"

    assert np.array_equal(
        presence.native_count.iloc[1190:].to_numpy(int),
        prior.native_count.iloc[1190:].to_numpy(int)
    ), "Absent CountGD protocol mismatch"

    for path in pairs.image_path.iloc[:1190]:
        assert (R / str(path)).is_file(), path

    contract = {
        "inputs": {str(p.relative_to(R)): sha(p) for p in (P, U, PRES, CLIP, A3, CK)},
        "checkpoint": CKHASH,
        "threshold": THR,
        "positive": "0 visual exemplars",
        "absent": "reuse P14-07B with 0 visual exemplars",
        "no_training": True,
        "test_tuning": False,
    }

    print("=" * 72)
    print("P14-11 — FROZEN A3 TEXT-ONLY, FSC147 1301")
    print("Positive: 1190 | Absent: 111 | Frozen threshold:", THR)
    print("PREFLIGHT PASS", flush=True)

    if args.preflight:
        return

    if OUT.exists():
        assert args.resume, "Use --resume for an existing output"
        assert json.loads((OUT / "contract.json").read_text()) == contract, \
            "Resume contract mismatch"
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        (OUT / "parts").mkdir()
        atomic_json(OUT / "contract.json", contract)

    partdir = OUT / "parts"
    ranges = [(s, min(s + 25, args.end)) for s in range(0, args.end, 25)]

    missing = []

    for s, e in ranges:
        f = partdir / f"positive_{s:04d}_{e-1:04d}.csv"

        if f.exists():
            d = pd.read_csv(f)
            assert d.pair_id.tolist() == pairs.pair_id.iloc[s:e].tolist()
            assert np.array_equal(
                d.native_count.to_numpy(int),
                presence.native_count.iloc[s:e].to_numpy(int)
            )
            assert np.isfinite(d.a3_score).all()
            print("[RESUME VERIFIED]", f.name, flush=True)
        else:
            missing.append((s, e, f))

    if (OUT / "audit.json").exists():
        assert args.resume
        audit = json.loads((OUT / "audit.json").read_text())
        assert audit["status"] == "PASS"
        saved = pd.read_csv(OUT / "predictions.csv")
        assert len(saved) == 1301
        assert saved.pair_id.tolist() == pairs.pair_id.tolist()
        print("P14-11 ALREADY COMPLETE", flush=True)
        print(json.dumps(audit["metrics"], indent=2), flush=True)
        return

    if missing:
        sys.path.insert(0, str(R / "scripts"))

        import audit_decoder_query_embeddings as audit
        from train_s1_semantic_verifier_a3_clip_v1 import A3SemanticVerifier

        app = audit.countgd_app

        ck = torch.load(CK, map_location="cpu", weights_only=True)
        assert ck["mode"] == "A3"
        assert float(ck["clip_train_std"]) > 0

        classifier = A3SemanticVerifier().cpu().eval()
        classifier.load_state_dict(ck["model_state"], strict=True)

        clip_z = (
            (
                clip.clip_cosine.to_numpy(np.float32)
                - float(ck["clip_train_mean"])
            )
            / float(ck["clip_train_std"])
        ).astype(np.float32)

        torch.set_num_threads(min(4, torch.get_num_threads()))

        model_args = app.get_args_parser().parse_args([])
        device = app.get_device()
        old_cwd = os.getcwd()

        try:
            os.chdir(R / "third_party/CountGDPlusPlus")
            model_args.pretrain_model_path = "checkpoints/countgd_plusplus.pth"
            model, transform = app.build_model_and_transforms(model_args)
        finally:
            os.chdir(old_cwd)

        model = model.to(device).eval()
        model.requires_grad_(False)

        hook = model.class_embed[-1].register_forward_pre_hook(
            audit.decoder_hook
        )

        original = app.get_boxes_from_prediction
        app.get_boxes_from_prediction = audit.capture_raw_prediction

        try:
            for s, e, f in missing:
                rows = []

                for i in range(s, e):
                    row = pairs.iloc[i]

                    with Image.open(R / str(row.image_path)) as im:
                        image = im.convert("RGB")

                    audit.RAW_CAPTURE.clear()
                    audit.HS_CAPTURE.clear()

                    # TEXT ONLY: explicitly zero visual exemplars.
                    with torch.inference_mode(), contextlib.redirect_stdout(io.StringIO()):
                        app.predict(
                            model, transform, image,
                            str(row["query"]),
                            {"image": image, "points": []},
                            [], [], device
                        )

                    assert audit.RAW_CAPTURE and audit.HS_CAPTURE, row.pair_id

                    ids = audit.RAW_CAPTURE["input_ids"].numpy()
                    logits = audit.RAW_CAPTURE["logits"].numpy()
                    hs = audit.HS_CAPTURE["hs"].numpy()

                    if hs.ndim == 3:
                        hs = hs[0]

                    assert hs.shape == (900, 256)
                    assert logits.shape[0] == 900

                    period = np.flatnonzero(ids == 1012)
                    assert len(period), row.pair_id

                    cut = int(period[0])

                    positive_scores = logits[:, :cut + 1].max(axis=1)
                    remainder = logits[:, cut + 1:]

                    rest = (
                        remainder.max(axis=1)
                        if remainder.shape[1]
                        else np.zeros_like(positive_scores)
                    )

                    native = int(
                        ((positive_scores > 0.23) & (positive_scores > rest)).sum()
                    )

                    expected = int(presence.native_count.iloc[i])

                    delta = native - expected

                    if delta != 0:
                        conf_distance = float(
                            np.min(np.abs(positive_scores - 0.23))
                        )
                        stage_distance = float(
                            np.min(np.abs(positive_scores - rest))
                        )

                        print(
                            f"[NATIVE PARITY AUDIT] {row.pair_id} "
                            f"actual={native} reference={expected} "
                            f"delta={delta:+d} "
                            f"min_conf_distance={conf_distance:.8g} "
                            f"min_stage_distance={stage_distance:.8g}",
                            flush=True,
                        )

                    # Native-count parity is diagnostic for WHAT.
                    # A3 uses all 900 raw proposals, not retained count.
                    # Preserve reference and actual counts separately.
                    assert 0 <= native <= 900

                    if abs(delta) > 1:
                        near_conf = int(np.count_nonzero(
                            np.abs(positive_scores - 0.23) < 1e-3
                        ))
                        near_stage = int(np.count_nonzero(
                            np.abs(positive_scores - rest) < 1e-6
                        ))

                        print(
                            f"[PARITY WARNING] {row.pair_id} "
                            f"reference={expected} actual={native} "
                            f"delta={delta:+d} "
                            f"near_conf_1e-3={near_conf} "
                            f"near_stage_1e-6={near_stage} "
                            f"(NOT exact count parity)",
                            flush=True,
                        )

                    # Preserve frozen LVIS A3 float16-HS protocol.
                    h = torch.from_numpy(
                        hs.astype(np.float16).astype(np.float32)
                    )

                    c = torch.full(
                        (900,), float(clip_z[i]), dtype=torch.float32
                    )

                    with torch.inference_mode():
                        scores = torch.sigmoid(
                            classifier(h, c)
                        ).reshape(-1).numpy()

                    assert len(scores) == 900
                    assert np.isfinite(scores).all()

                    score = float(scores.max())

                    rows.append({
                        "pair_id": row.pair_id,
                        "native_count": expected,
                        "actual_native_count": native,
                        "a3_score": score,
                        "a3_present": int(score >= THR),
                    })

                    print(
                        f"[{i + 1}/1190] {row.pair_id} "
                        f"native={native} "
                        f"A3={score:.6f} "
                        f"present={int(score >= THR)}",
                        flush=True,
                    )

                atomic_csv(f, pd.DataFrame(rows))
                print("[SAVED]", f.name, flush=True)

        finally:
            hook.remove()
            app.get_boxes_from_prediction = original

    if args.end < 1190:
        print(
            f"P14-11 SMOKE PASS ({args.end}/1190). "
            "Continue with --resume",
            flush=True
        )
        return

    positive_parts = [
        pd.read_csv(
            partdir / f"positive_{s:04d}_{e-1:04d}.csv"
        )
        for s, e in ranges
    ]

    pos = pd.concat(positive_parts, ignore_index=True)

    assert len(pos) == 1190
    assert pos.pair_id.tolist() == pairs.pair_id.iloc[:1190].tolist()

    if "actual_native_count" not in pos.columns:
        pos["actual_native_count"] = pos["native_count"]
    else:
        pos["actual_native_count"] = (
            pos["actual_native_count"]
            .fillna(pos["native_count"])
            .astype(int)
        )

    # Audit native-count discrepancies without hiding them.
    # A3 WHAT is computed from all 900 raw proposals.
    # Native CountGD parity is reported separately.

    parity_delta = (
        pos["actual_native_count"].to_numpy(int)
        - pos["native_count"].to_numpy(int)
    )

    assert pos["actual_native_count"].between(0, 900).all()
    assert pos["native_count"].between(0, 900).all()

    print("\n[POSITIVE NATIVE PARITY SUMMARY]", flush=True)
    print(
        "Exact:", int((parity_delta == 0).sum()),
        "Off by 1:", int((abs(parity_delta) == 1).sum()),
        "Off by >1:", int((abs(parity_delta) > 1).sum()),
        "Max abs delta:", int(abs(parity_delta).max()),
        flush=True,
    )

    print("Largest native-count discrepancies:", flush=True)

    for k in np.argsort(-np.abs(parity_delta))[:10]:
        if parity_delta[k] == 0:
            continue
        print(
            f"  {pos.iloc[k]['pair_id']} "
            f"reference={int(pos.iloc[k]['native_count'])} "
            f"actual={int(pos.iloc[k]['actual_native_count'])} "
            f"delta={int(parity_delta[k]):+d}",
            flush=True,
        )

    print(
        "NOTE: Nonexact CountGD parity is a protocol "
        "reproducibility limitation, not an A3 failure.",
        flush=True,
    )

    # Absent: exact zero-exemplar inference already completed in P14-07B.
    neg = pd.DataFrame({
        "pair_id": prior.pair_id.iloc[1190:].to_numpy(),
        "native_count": prior.native_count.iloc[1190:].to_numpy(int),
        "a3_score": prior.a3_pair_score.iloc[1190:].to_numpy(float),
    })

    neg["a3_present"] = (neg.a3_score >= THR).astype(int)
    neg["actual_native_count"] = neg["native_count"].astype(int)

    result = pd.concat([pos, neg], ignore_index=True)

    assert result.pair_id.tolist() == pairs.pair_id.tolist()
    assert np.array_equal(
        result.native_count.to_numpy(int),
        presence.native_count.to_numpy(int)
    )

    pred = result.a3_present.to_numpy(int)
    clip_keep = presence.presence_prediction_clip.to_numpy(int)
    assert np.isin(clip_keep, [0, 1]).all()

    gt = unified.gt_count.to_numpy(float)
    native = presence.native_count.to_numpy(float)

    result.insert(1, "file_name", pairs.file_name)
    result.insert(2, "query", pairs["query"])
    result["presence_label"] = label
    result["gt_count"] = gt
    result["clip_present"] = clip_keep
    result["mixed_exemplar_a3_score"] = prior.a3_pair_score.to_numpy(float)

    result["textonly_countgd_plus_a3"] = np.where(pred == 1, native, 0.0)
    result["textonly_countgd_plus_clip"] = np.where(clip_keep == 1, native, 0.0)

    metrics = {}

    native_delta = (
        result["actual_native_count"].to_numpy(int)
        - result["native_count"].to_numpy(int)
    )

    metrics["native_parity_audit"] = {
        "exact_pairs": int((native_delta == 0).sum()),
        "off_by_one_pairs": int((np.abs(native_delta) == 1).sum()),
        "off_by_more_than_one_pairs": int((np.abs(native_delta) > 1).sum()),
        "nonexact_pairs": int((native_delta != 0).sum()),
        "max_abs_delta": int(np.abs(native_delta).max()),
        "delta_distribution": {
            str(int(k)): int(v)
            for k, v in zip(
                *np.unique(native_delta, return_counts=True)
            )
        },
        "count_reference": "Frozen Presence text-only CSV",
        "count_inference": "P14-11 CountGD current rerun",
    }

    for name, gate in [("A3", pred), ("CLIP", clip_keep)]:
        tp = int(((gate == 1) & (label == 1)).sum())
        tn = int(((gate == 0) & (label == 0)).sum())

        metrics[name] = {
            "tp": tp,
            "fn": 1190 - tp,
            "tn": tn,
            "fp": 111 - tn,
            "present_recall": tp / 1190,
            "absent_rejection": tn / 111,
            "balanced_accuracy": (tp / 1190 + tn / 111) / 2,
        }

    metrics["A3"]["auroc"] = float(
        roc_auc_score(label, result.a3_score)
    )

    metrics["A3"]["ap"] = float(
        average_precision_score(label, result.a3_score)
    )

    mixed = (prior.a3_pair_score.to_numpy(float) >= THR)
    textonly = (result.a3_score.to_numpy(float) >= THR)

    metrics["positive_exemplar_effect"] = {
        "mixed_present": int(mixed[:1190].sum()),
        "textonly_present": int(textonly[:1190].sum()),
        "mixed_only_present": int((mixed[:1190] & ~textonly[:1190]).sum()),
        "textonly_only_present": int((~mixed[:1190] & textonly[:1190]).sum()),
    }

    for name, counts in [
        ("text_only_CountGD", native),
        ("text_only_CountGD_A3", result.textonly_countgd_plus_a3.to_numpy(float)),
        ("text_only_CountGD_CLIP", result.textonly_countgd_plus_clip.to_numpy(float)),
    ]:
        metrics[name] = {}

        for group, mask in [
            ("positive", label == 1),
            ("absent", label == 0),
            ("unified", np.ones(1301, dtype=bool)),
        ]:
            err = counts[mask] - gt[mask]

            metrics[name][group] = {
                "mae": float(np.abs(err).mean()),
                "rmse": float(np.sqrt(np.mean(err * err))),
            }

    atomic_csv(OUT / "predictions.csv", result)

    atomic_json(
        OUT / "audit.json",
        {
            "status": "PASS",
            "pairs": 1301,
            "protocol": "zero visual exemplars for both classes",
            "absent_reused_from_p14_07b": True,
            "frozen_threshold": THR,
            "no_training": True,
            "no_test_tuning": True,
            "posthoc_hard_negatives": True,
            "metrics": metrics,
        }
    )

    print("\n" + "=" * 72)
    print("P14-11 TEXT-ONLY COMPLETE")
    print(json.dumps(metrics, indent=2), flush=True)
    print("Results:", OUT)
    print("=" * 72)


if __name__ == "__main__":
    main()
