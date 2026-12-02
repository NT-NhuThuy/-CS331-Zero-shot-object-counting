"""T10 live Qwen action executor: unary and pair identity.

Reuses C2's region/pair image preparation and Qwen generator.
Supports test-double execution without GPU.

RECOVER_VIEW remains a separate integration step.
This is an experimental integration policy, not V14 parity.
"""

from __future__ import annotations

from copy import deepcopy
import hashlib
import time

from countlab.integrations.t10_live_qwen import (
    LiveQwenUnaryExecutor,
    LiveActionResult,
)
from countlab.integrations.t10_replay_executor import action_key
from countlab.integrations.qwen_unary import (
    identity_pair_views,
    parse_verdict,
)


PAIR_PROMPT = (
    "The RED and BLUE rectangles mark two object proposals "
    "in the same ORIGINAL image. "
    "The second image displays their local crops, "
    "left=RED, right=BLUE. "
    "Do both proposals refer to the SAME single physical "
    "object, not two neighboring objects? "
    "Reply EXACTLY YES, NO, or UNKNOWN when ambiguous."
)


class LiveQwenActionExecutor(LiveQwenUnaryExecutor):
    """Execute C1 unary and pair actions using C2 Qwen."""

    def execute(self, action: dict) -> LiveActionResult:
        if not isinstance(action, dict):
            raise ValueError("Action must be a dictionary")

        op = action.get("type")

        if op != "PAIR_IDENTITY":
            return super().execute(action)

        key = action_key(action)

        if key in self.used_actions:
            raise ValueError("Action already executed")

        a_id = action["a"]
        b_id = action["b"]

        if a_id not in self.candidates:
            raise ValueError("Unknown candidate A")

        if b_id not in self.candidates:
            raise ValueError("Unknown candidate B")

        a = self.candidates[a_id]
        b = self.candidates[b_id]

        # Use C2's original-image and paired-crop preparation.
        full, panel = identity_pair_views(
            self.image_path, a, b
        )

        self.used_actions.add(key)

        started = time.perf_counter()
        failure_type = None

        if hasattr(self.verifier, "calls"):
            self.verifier.calls += 1

        try:
            response = self.verifier.generator(
                full, panel, PAIR_PROMPT
            )
            verdict = parse_verdict(response)
        except Exception as exc:
            verdict = "UNKNOWN"
            failure_type = type(exc).__name__

        elapsed = time.perf_counter() - started

        if verdict == "UNKNOWN" and hasattr(
            self.verifier, "fallbacks"
        ):
            self.verifier.fallbacks += 1

        relation = {
            "YES": "SAME",
            "NO": "DIFFERENT",
            "UNKNOWN": "UNKNOWN",
        }[verdict]

        seed = "|".join([
            self.run_id,
            self.image_sha256,
            self.manifest["query_id"],
            self.verifier.revision,
            op,
            a_id,
            b_id,
        ])

        evidence_ref = "qwen_t10:" + hashlib.sha256(
            seed.encode("utf-8")
        ).hexdigest()[:24]

        event = {
            "op": "PAIR_IDENTITY",
            "a": a_id,
            "b": b_id,
            "relation": relation,
            "evidence_ref": evidence_ref,
        }

        self.execution_log.append({
            "action": deepcopy(action),
            "evidence_ref": evidence_ref,
            "relation": relation,
            "origin": self.origin,
            "model_id": getattr(
                self.verifier, "model_id", "unknown"
            ),
            "model_revision": self.verifier.revision,
            "prompt_sha256": hashlib.sha256(
                PAIR_PROMPT.encode("utf-8")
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
