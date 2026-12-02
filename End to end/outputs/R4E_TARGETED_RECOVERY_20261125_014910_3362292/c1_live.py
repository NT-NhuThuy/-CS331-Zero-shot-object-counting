import os
import sys
import ast
import json
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip

from PIL import Image

from countlab.integrations.countgd_official import (
    OfficialCountGD
)

from countlab.method.t03_contract_v1 import (
    validate_candidate_pool
)

import countlab.integrations.thu_t11_live_loop as t11

root = Path(os.environ["XAMXI"])
work = Path(os.environ["WORK"])

sys.path.insert(0, str(root / "scripts"))

from train_s1_semantic_verifier_a3_clip_v1 import (
    A3SemanticVerifier
)

from train_instance_relation_encoder_v4 import (
    InstanceRelationEncoderV4
)

from build_instance_relation_graph import (
    build_geometry,
    EDGE_FEATURE_NAMES
)

torch.set_num_threads(4)


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)

    return h.hexdigest()


class C1Features:

    def __init__(self):

        a3_path = (
            root / "outputs/joint_semantic_counting_v1/"
            "s1_verifier_a3_clip_v1/s1_a3_seed42/best.pt"
        )

        v4_path = (
            root /
            "outputs/instance_relation_encoder_v4/best_count.pt"
        )

        assert sha(a3_path) == (
            "683e6009a0dad1f1f5bf9d1d1bb1b61365"
            "d82b1e0d844bf47de2e9ca17b62dc5"
        )

        assert sha(v4_path) == (
            "310343ac678e6cc421749b4165c4a3253"
            "f047dd109795605dbd27b8212d98507"
        )

        self.a3_ck = torch.load(
            a3_path,
            map_location="cpu",
            weights_only=True
        )

        self.a3 = A3SemanticVerifier().cpu().eval()

        self.a3.load_state_dict(
            self.a3_ck["model_state"],
            strict=True
        )

        ck = torch.load(
            v4_path,
            map_location="cpu",
            weights_only=True
        )

        opts = ck.get("args", {})

        self.v4 = InstanceRelationEncoderV4(
            hidden_dim=int(opts.get("hidden_dim", 128)),
            num_layers=int(opts.get("num_layers", 2)),
            edge_input_dim=7
        ).cpu().eval()

        self.v4.load_state_dict(
            ck["model_state_dict"],
            strict=True
        )

        graph = (
            root /
            "generated/fsc147_instance_set_supervision/"
            "train/relation_graph_iou_gt0.npz"
        )

        with np.load(graph, allow_pickle=False) as z:
            edges = z["edge_features"].astype(np.float32)

        assert edges.shape == (273113, 7)

        self.mean = edges.mean(axis=0)
        self.std = np.maximum(edges.std(axis=0), 1e-6)

        # Reuse original coordinate conversion.
        path = root / "scripts/audit_decoder_query_embeddings.py"

        tree = ast.parse(path.read_text())

        nodes = [
            n for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and n.name == "cxcywh_to_xyxy"
        ]

        assert len(nodes) == 1

        namespace = {"np": np}

        exec(
            compile(
                ast.Module(body=nodes, type_ignores=[]),
                str(path),
                "exec"
            ),
            namespace
        )

        self.convert = namespace["cxcywh_to_xyxy"]

        cache = Path(os.environ["CLIP_CACHE"])

        weight = (
            cache /
            "models--timm--vit_base_patch32_clip_224.openai/"
            "snapshots/a6f597a30f7b82c51704746581f9a4e41421e878/"
            "open_clip_model.safetensors"
        )

        assert sha(weight) == (
            "e6d1bd7789aa45192b3bf90570a789b478"
            "bae1b74ebcce7eddd908e83a2b7c31"
        )

        # CPU CLIP avoids additional GPU memory pressure.
        self.clip, _, self.preprocess = (
            open_clip.create_model_and_transforms(
                "ViT-B-32-quickgelu",
                pretrained="openai",
                cache_dir=str(cache),
                device="cpu"
            )
        )

        self.clip.eval()

        self.tokenizer = open_clip.get_tokenizer(
            "ViT-B-32-quickgelu"
        )

        self.provenance = {
            "a3_checkpoint_sha256": sha(a3_path),
            "v4_checkpoint_sha256": sha(v4_path),
            "clip_weight_sha256": sha(weight),
            "normalization_sha256": sha(graph)
        }

        print("C1 ORIGINAL MODELS LOADED", flush=True)

    @torch.inference_mode()
    def compute(self, image_path, query, candidates, hs, raw):

        hs = np.asarray(hs, dtype=np.float32)

        boxes = np.asarray(
            raw["boxes_cxcywh_normalized"],
            dtype=np.float32
        )

        probs = np.asarray(
            raw["token_probabilities"],
            dtype=np.float32
        )

        ids = np.asarray(raw["input_ids"])

        assert hs.shape == (900, 256)
        assert boxes.shape == (900, 4)

        assert np.isfinite(hs).all()
        assert np.isfinite(boxes).all()

        with Image.open(image_path) as im:

            width, height = im.size

            image = self.preprocess(
                im.convert("RGB")
            ).unsqueeze(0)

        q = " ".join(query.strip().lower().split())

        text = self.tokenizer([f"a photo of {q}"])

        zi = self.clip.encode_image(image)
        zt = self.clip.encode_text(text)

        zi = zi / zi.norm(dim=-1, keepdim=True)
        zt = zt / zt.norm(dim=-1, keepdim=True)

        cosine = float(np.dot(
            zi.cpu().numpy()[0],
            zt.cpu().numpy()[0]
        ))

        cz = (
            cosine - float(self.a3_ck["clip_train_mean"])
        ) / float(self.a3_ck["clip_train_std"])

        a3_scores = torch.sigmoid(
            self.a3(
                torch.from_numpy(
                    hs.astype(np.float16).astype(np.float32)
                ),
                torch.full((900,), cz, dtype=torch.float32)
            )
        ).reshape(-1).numpy()

        assert a3_scores.shape == (900,)
        assert np.isfinite(a3_scores).all()

        # Original native filter, not a new detector filter.
        period = np.flatnonzero(ids == 1012)

        assert len(period) > 0

        cut = int(period[0])

        positive = probs[:, :cut + 1].max(axis=1)
        rest = probs[:, cut + 1:]

        negative = (
            rest.max(axis=1)
            if rest.shape[1]
            else np.zeros_like(positive)
        )

        native = np.flatnonzero(
            (positive > 0.23) & (positive > negative)
        )

        by_index = {
            int(c["native_query_index"]): c
            for c in candidates
        }

        assert len(by_index) == len(candidates)

        indices = np.asarray(
            sorted(by_index),
            dtype=np.int64
        )

        assert ((indices >= 0) & (indices < 900)).all()

        same_filter = np.array_equal(indices, native)

        features = {}

        for i in indices:

            c = by_index[int(i)]

            np.testing.assert_allclose(
                c["view_provenance"][
                    "raw_box_cxcywh_normalized"
                ],
                boxes[i],
                atol=1e-7,
                rtol=1e-6
            )

            features[c["candidate_id"]] = {
                "native_query_index": int(i),
                "a3_score": float(a3_scores[i]),
                "v4_contribution": None
            }

        edge_count = 0
        v4_status = "BLOCKED_FILTER_MISMATCH"

        # Do not silently run V4 on a different graph.
        if same_filter and len(indices):

            xyxy = self.convert(
                boxes[indices], width, height
            )

            geo = build_geometry(
                pd.DataFrame(
                    xyxy,
                    columns=["x0", "y0", "x1", "y1"]
                )
            )

            src, dst = np.where(
                np.triu(geo["iou"] > 0, k=1)
            )

            edge_index = np.stack(
                [src, dst], axis=0
            ).astype(np.int64)

            edge_raw = np.column_stack([
                geo[name][src, dst]
                for name in EDGE_FEATURE_NAMES
            ]).astype(np.float32)

            edge_features = (
                (edge_raw - self.mean) / self.std
            ).astype(np.float32)

            pred = self.v4(
                torch.from_numpy(hs[indices]),
                torch.from_numpy(edge_features),
                torch.from_numpy(edge_index)
            )

            contribution = (
                pred["contribution"].reshape(-1).numpy()
            )

            assert contribution.shape == (len(indices),)
            assert np.isfinite(contribution).all()

            for i, value in zip(indices, contribution):

                cid = by_index[int(i)]["candidate_id"]

                features[cid]["v4_contribution"] = float(value)

            edge_count = len(src)
            v4_status = "PASS"

        elif same_filter:

            v4_status = "EMPTY_GRAPH_NOT_APPLICABLE"

        from recovery_policy import build_prior
        recovery_prior = build_prior(
            width, height, boxes,
            positive, a3_scores, indices
        )

        return {
            "r4e_recovery_prior": recovery_prior,
            "status": "LIVE_DIAGNOSTIC_ONLY",
            "image_sha256": sha(image_path),
            "query_text": query,
            "clip_cosine": cosine,
            "a3_query_score": float(a3_scores.max()),
            "a3_raw_proposals": 900,
            "official_count": len(indices),
            "native_count": len(native),
            "same_filter": bool(same_filter),
            "v4_status": v4_status,
            "graph_edges": edge_count,
            "per_candidate": features,
            "scope": "BASELINE_FULL_VIEW_ONLY",
            "calibration_used": False,
            "routing_changed": False,
            "provenance": self.provenance
        }


producer = None
pending = {}

original_infer = OfficialCountGD.infer
original_t11 = t11.run_t11_live


def infer_with_features(
    self, image_path, query, *, role="baseline",
    view_id="full", offset=(0., 0.), image_id=""
):

    global producer

    kwargs = dict(
        role=role,
        view_id=view_id,
        offset=offset,
        image_id=image_id
    )

    # Recovery views remain unchanged in R4B.
    if role != "baseline" or view_id != "full":

        return original_infer(
            self, image_path, query, **kwargs
        )

    if producer is None:
        producer = C1Features()

    capture = {}
    records = []

    engine = self.engine
    original_forward = engine.forward

    def hook_fn(module, inputs):

        capture["hs"] = inputs[0].detach().cpu()

    hook = (
        engine.backend.model.class_embed[-1]
        .register_forward_pre_hook(hook_fn)
    )

    def capture_forward(caption, exemplars):

        capture.clear()

        raw = original_forward(caption, exemplars)

        hs = capture["hs"].numpy()

        if hs.ndim == 3:
            assert hs.shape[0] == 1
            hs = hs[0]

        records.append((hs.copy(), raw))

        return raw

    engine.forward = capture_forward

    try:

        candidates = original_infer(
            self, image_path, query, **kwargs
        )

    finally:

        hook.remove()
        engine.forward = original_forward

    assert len(records) == 2

    hs, raw = records[1]

    features = producer.compute(
        image_path, query, candidates, hs, raw
    )

    features["detector_protocol_sha256"] = (
        self.config["protocol_sha256"]
    )

    features["second_stage_raw_sha256"] = (
        self.runs[-1]["second_stage_raw_sha256"]
    )

    key = (sha(image_path), query)

    assert key not in pending

    pending[key] = features

    print("LIVE C1:", json.dumps({
        "image_id": image_id,
        "query": query,
        "baseline": features["official_count"],
        "a3_query_score": features["a3_query_score"],
        "v4_status": features["v4_status"],
        "bindings": len(features["per_candidate"])
    }), flush=True)

    return candidates


def run_t11_with_features(executor, *args, **kwargs):

    pool = executor.manifest

    key = (
        pool["metadata"]["image_sha256"],
        pool["query_text"]
    )

    features = pending.pop(key)

    assert set(features["per_candidate"]) == {
        c["candidate_id"] for c in pool["baseline"]
    }

    # The pool IDs, confidence, evidence and counts stay unchanged.
    pool["metadata"]["r4b_live_c1"] = features

    validate_candidate_pool(pool)

    result = original_t11(executor, *args, **kwargs)

    assert (
        result["final_candidate_pool"]["metadata"]["r4b_live_c1"]
        == features
    )

    return result


def install():

    OfficialCountGD.infer = infer_with_features
    t11.run_t11_live = run_t11_with_features


def restore():

    OfficialCountGD.infer = original_infer
    t11.run_t11_live = original_t11

    assert not pending, "Unconsumed live feature payload"
