import inspect
from transformers import BertModel

print("===== C2 BERT COMPATIBILITY =====", flush=True)

# Preserve original E2A compatibility bridge.

if not hasattr(BertModel, "get_head_mask"):

    def get_head_mask_compat(
        self, head_mask, num_hidden_layers,
        is_attention_chunked=False
    ):
        assert head_mask is None
        return [None] * num_hidden_layers

    BertModel.get_head_mask = get_head_mask_compat

    print("BERT GET_HEAD_MASK COMPAT INSTALLED", flush=True)

original_mask = BertModel.get_extended_attention_mask

parameters = list(
    inspect.signature(original_mask).parameters
)

if len(parameters) >= 4 and parameters[3] == "dtype":

    def extended_mask_compat(
        self, attention_mask, input_shape, device=None
    ):
        return original_mask(
            self, attention_mask, input_shape
        )

    BertModel.get_extended_attention_mask = (
        extended_mask_compat
    )

    print("BERT EXTENDED_MASK COMPAT INSTALLED", flush=True)

assert hasattr(BertModel, "get_head_mask")

print("BERT COMPATIBILITY PASS", flush=True)

# Execute the original C2 CLI unchanged.
from c2_demo.live_cli import main

if __name__ == "__main__":
    raise SystemExit(main())
