import inspect
import runpy
from pathlib import Path

import torch
import transformers
from transformers import BertModel

print("=== TRANSFORMERS 5 COMPATIBILITY ===", flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("Transformers:", transformers.__version__, flush=True)

if not hasattr(BertModel, "get_head_mask"):
    def get_head_mask_compat(
        self, head_mask, num_hidden_layers,
        is_attention_chunked=False
    ):
        if head_mask is not None:
            raise RuntimeError(
                "Non-None head_mask unsupported in this pilot"
            )
        return [None] * num_hidden_layers

    BertModel.get_head_mask = get_head_mask_compat

original = BertModel.get_extended_attention_mask
params = list(inspect.signature(original).parameters)

if len(params) >= 4 and params[3] == "dtype":
    def extended_mask_compat(
        self, attention_mask, input_shape, device=None
    ):
        if device is not None and not isinstance(
            device, torch.device
        ):
            raise TypeError("Unexpected legacy mask argument")

        return original(self, attention_mask, input_shape)

    BertModel.get_extended_attention_mask = (
        extended_mask_compat
    )

print("TRANSFORMERS COMPATIBILITY PASS", flush=True)

root = Path(__file__).resolve().parents[2]
runner = root / "deploy/run_batch.py"

runpy.run_path(str(runner), run_name="__main__")
