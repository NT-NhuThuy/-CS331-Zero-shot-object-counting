"""T10 live Qwen unary action executor.

Reuses the existing C2/Qwen preprocessing and prompts.
Supports injected generators for CPU tests.
No model loading is performed by this module.

PAIR_IDENTITY and RECOVER_VIEW are not enabled in this stage.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
from typing import Any

from countlab.method.schema import Proposal
from countlab.method.t03_contract_v1 import validate_candidate_pool
from countlab.integrations.t10_replay_executor import action_key
from countlab.integrations.qwen_unary import (
    parse_verdict,
    region_views,
    verification_prompts,
)


@dataclass(frozen=True)
class LiveActionResult:
    status: str
    event: dict | None
    rescues: list[dict]
    provenance: str


class LiveQwenUnaryExecutor:
    """Execute one semantic/whole action per Qwen generation call."""

    def __init__(
        self,
        *,
        image_path: Path,
        manifest: dict[str, Any],
        verifier: Any,
        run_id: str,
        origin: str = "TEST_DOUBLE",
    ):
        validate_candidate_pool(manifest)

        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("Nonempty run_id required")

        if origin not in ("TEST_DOUBLE", "REAL_QWEN"):
            raise ValueError("Invalid execution origin")

        self.image_path = Path(image_path)

        if not self.image_path.is_file():
            raise FileNotFoundError(self.image_path)

        self.image_sha256 = hashlib.sha256(
            self.image_path.read_bytes()
        ).hexdigest()

        expected_sha = manifest.get(
            "metadata", {}
        ).get("image_sha256")

        if expected_sha != self.image_sha256:
            raise ValueError("Image SHA256 mismatch")

        if not callable(getattr(verifier, "generator", None)):
            raise ValueError("Verifier generator unavailable")

        revision = getattr(verifier, "revision", None)

        if not isinstance(revision, str) or revision in (
            "", "main", "latest"
        ):
            raise ValueError("Pinned verifier revision required")

        if origin == "REAL_QWEN" and getattr(
            verifier, "model", None
        ) is None:
            raise ValueError(
                "REAL_QWEN requires a loaded Qwen model"
            )

        self.verifier = verifier
        self.manifest = deepcopy(manifest)
        self.run_id = run_id
        self.origin = origin

        self.candidates = {}

        for role in ("baseline", "rescue"):
            for raw in manifest[role]:
                proposal = Proposal.parse(raw, role)
                self.candidates[proposal.candidate_id] = proposal

        self.used_actions = set()
        self.execution_log = []

    def execute(self, action: dict) -> LiveActionResult:

        key = action_key(action)
        op = action["type"]

        if op not in ("REGION_SEMANTIC", "REGION_WHOLE"):
            raise NotImplementedError(
                "PAIR_IDENTITY and RECOVER_VIEW require "
                "separate live adapters"
            )

        cid = action["candidate_id"]

        if cid not in self.candidates:
            raise ValueError("Unknown candidate ID")

        if key in self.used_actions:
            raise ValueError("Action already executed")

        proposal = self.candidates[cid]

        # C2 original-image + padded-crop preprocessing.
        full, crop = region_views(
            self.image_path,
            proposal.box,
        )

        semantic_prompt, whole_prompt = verification_prompts(
            self.manifest["query_text"]
        )

        prompt = (
            semantic_prompt
            if op == "REGION_SEMANTIC"
            else whole_prompt
        )

        self.used_actions.add(key)

        started = time.perf_counter()
        failure_type = None

        if hasattr(self.verifier, "calls"):
            self.verifier.calls += 1

        try:
            response = self.verifier.generator(
                full, crop, prompt
            )
            verdict = parse_verdict(response)

        except Exception as exc:
            # Model failure is UNKNOWN, never NO.
            verdict = "UNKNOWN"
            failure_type = type(exc).__name__

        elapsed = time.perf_counter() - started

        if verdict == "UNKNOWN" and hasattr(
            self.verifier, "fallbacks"
        ):
            self.verifier.fallbacks += 1

        evidence_seed = "|".join([
            self.run_id,
            self.image_sha256,
            self.manifest["query_id"],
            getattr(self.verifier, "revision"),
            op,
            cid,
        ])

        evidence_ref = "qwen_t10:" + hashlib.sha256(
            evidence_seed.encode("utf-8")
        ).hexdigest()[:24]

        event = {
            "op": op,
            "candidate_id": cid,
            "verdict": verdict,
            "evidence_ref": evidence_ref,
        }

        self.execution_log.append({
            "action": deepcopy(action),
            "evidence_ref": evidence_ref,
            "verdict": verdict,
            "origin": self.origin,
            "model_id": getattr(
                self.verifier, "model_id", "unknown"
            ),
            "model_revision": getattr(
                self.verifier, "revision"
            ),
            "prompt_sha256": hashlib.sha256(
                prompt.encode("utf-8")
            ).hexdigest(),
            "generation_attempts": 1,
            "elapsed_seconds": elapsed,
            "error_type": failure_type,
            "tokens_measured": False,
            "gpu_cost_measured": False,
        })

        return LiveActionResult(
            status=(
                "LIVE_QWEN_OBSERVATION"
                if self.origin == "REAL_QWEN"
                else "INJECTED_TEST_OBSERVATION"
            ),
            event=event,
            rescues=[],
            provenance=self.origin,
        )
