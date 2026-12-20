"""Optional standalone process. Use the checkpoint's installed Transformers class."""

import argparse
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM


@torch.inference_mode()
def export(source, ids, output):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = AutoModelForCausalLM.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        **(
            {"dtype": torch.float32}
            if int(transformers.__version__.split(".")[0]) >= 5
            else {"torch_dtype": torch.float32}
        ),
        attn_implementation="eager",
    ).eval()
    if model.dtype != torch.float32:
        raise ValueError("expected FP32 reference weights")
    values = {}

    def save(name, x):
        if isinstance(x, tuple):
            x = x[0]
        values[name] = x.detach().reshape(len(ids), -1).float().numpy().copy()

    def hook(module, name, before=False):
        if before:
            module.register_forward_pre_hook(lambda _, args: save(name, args[0]))
        else:
            module.register_forward_hook(lambda _, args, out: save(name, out))

    base = model.model
    hook(base.embed_tokens, "embedding")
    hook(base.norm, "final_norm")
    for i, block in enumerate(base.layers):
        prefix = f"layers.{i}."
        attn = block.self_attn
        hook(block.input_layernorm, prefix + "input_norm")
        for key in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"):
            if hasattr(attn, key):
                hook(getattr(attn, key), prefix + key)
        hook(attn.o_proj, prefix + "context", True)
        hook(block.post_attention_layernorm, prefix + "attention_residual", True)
        hook(block.post_attention_layernorm, prefix + "post_norm")
        for key in ("gate_proj", "up_proj", "down_proj"):
            hook(getattr(block.mlp, key), prefix + key)
        hook(block.mlp.down_proj, prefix + "gated", True)
        hook(block, prefix + "output")
    logits = (
        model(input_ids=torch.tensor([ids]), use_cache=False).logits[0].float().numpy()
    )
    with output.open("xb") as f:
        np.savez(
            f,
            version=1,
            input_ids=ids,
            logits=logits[-1],
            all_logits=logits,
            framework=f"{type(model).__name__} · torch {torch.__version__} · Transformers {transformers.__version__} · FP32",
            **values,
        )
    print(
        type(model).__name__,
        len(values),
        logits.shape,
        logits.argmax(-1).tolist(),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("ids", type=json.loads)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    export(args.source, args.ids, args.output)
