"""Same full-image long-context exception policy used in completed MUCCA run."""
import hashlib, json, os
from .runtime import LM
ORIGINAL_RUNTIME_SHA="7bd135ada802571aaf0f4a931f55879e38a42c6df1a86e64ea16ebad4d757f90"
def compatible_inputs(self, ref, prompt):
    try:
        return LM.inputs(self, ref, prompt)

    except ValueError as e:
        if str(e) != "INPUT_BUDGET_EXCEEDED":
            raise

    msg = [{
        "role": "user",
        "content": [
            {"type": "image", "image": ref},
            {"type": "text", "text": prompt}
        ]
    }]

    x = self.proc.apply_chat_template(
        msg,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt"
    )

    n = int(x.input_ids.shape[-1])

    cfg = self.model.config

    text_cfg = getattr(cfg, "text_config", cfg)

    limit = getattr(
        text_cfg,
        "max_position_embeddings",
        None
    )

    if not isinstance(limit, int) or limit <= 0:
        raise RuntimeError(
            "MODEL_CONTEXT_LIMIT_UNAVAILABLE"
        )

    event = {
        "event": "LONG_CONTEXT_EXCEPTION",
        "original_input_budget": 8192,
        "actual_input_tokens": n,
        "model_config_context_limit": limit,
        "generation_token_reserve": 24,
        "prompt_sha256": hashlib.sha256(
            prompt.encode()
        ).hexdigest(),
        "image_reference_sha256": hashlib.sha256(
            ref.encode()
        ).hexdigest(),
        "runtime_sha256": ORIGINAL_RUNTIME_SHA,
        "image_resized": False,
        "input_truncated": False
    }

    with self.audit_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")
        f.flush()
        os.fsync(f.fileno())

    print(
        "LONG_CONTEXT_INPUT",
        n,
        "MODEL_CONTEXT_LIMIT",
        limit,
        flush=True
    )

    if n + 24 > limit:
        raise RuntimeError(
            f"MODEL_CONTEXT_EXCEEDED: {n} + 24 > {limit}"
        )

    return x.to(self.model.device)

class LongContextLM(LM):
    inputs = compatible_inputs
    def __init__(self, assets, audit_path):
        self.audit_path = audit_path
        super().__init__(assets, 0)
