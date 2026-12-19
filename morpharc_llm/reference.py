"""Dense, non-cached float32 oracle, independent of the rank compiler and MLX."""

import json
from pathlib import Path
import numpy as np
from .checkpoint import Checkpoint
from .ir import Model


class Reference:
    def __init__(self, root):
        self.m = Model.parse(json.loads((Path(root) / "config.json").read_text()))
        source = Checkpoint(root)
        # Stream large checkpoints layer by layer to bound peak validation memory.
        self.source = source
        self.weights = (
            {} if self.m.hidden >= 1536 else {k: source.read(k) for k in source.entries}
        )

    def forward(self, ids):
        m = self.m

        def weight(key):
            return self.weights[key] if key in self.weights else self.source.read(key)

        embed = "model.embed_tokens.weight"
        x = (
            self.weights[embed][ids]
            if self.weights
            else self.source.read(embed, rows=ids)
        )
        n = len(ids)
        phase = np.outer(
            np.arange(n), m.theta ** (-np.arange(0, m.dim, 2) / m.dim)
        ).astype("f")

        def rotary(a):
            first, last = np.split(a, 2, axis=-1)
            return np.concatenate(
                [
                    first * np.cos(phase) - last * np.sin(phase),
                    last * np.cos(phase) + first * np.sin(phase),
                ],
                axis=-1,
            )

        def norm(a, key):
            return (
                a
                / np.sqrt(np.mean(a * a, axis=-1, keepdims=True) + m.eps)
                * weight(key + ".weight")
            )

        for i in range(m.layers):
            p = f"model.layers.{i}."
            z = norm(x, p + "input_layernorm")

            def proj(letter):
                prefix = p + "self_attn." + letter
                a = z @ weight(prefix + "_proj.weight").T
                if m.family == "qwen2":
                    a += weight(prefix + "_proj.bias")
                a = a.reshape(n, -1, m.dim)
                if m.family == "qwen3" and letter != "v":
                    a = norm(a, prefix + "_norm")
                return a.transpose(1, 0, 2)

            q, k, v = rotary(proj("q")), rotary(proj("k")), proj("v")
            k, v = (np.repeat(a, m.heads // m.kv, axis=0) for a in (k, v))
            scores = q @ k.transpose(0, 2, 1) / m.dim**0.5
            scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            out = (probs / probs.sum(axis=-1, keepdims=True)) @ v
            x = (
                x
                + out.transpose(1, 0, 2).reshape(n, m.q_width)
                @ weight(p + "self_attn.o_proj.weight").T
            )
            z = norm(x, p + "post_attention_layernorm")
            gate = z @ weight(p + "mlp.gate_proj.weight").T
            up = z @ weight(p + "mlp.up_proj.weight").T
            x = (
                x
                + ((gate / (1 + np.exp(-gate))) * up)
                @ weight(p + "mlp.down_proj.weight").T
            )
        key = embed if m.tied else "lm_head.weight"
        last = norm(x[-1], "model.norm")
        if self.weights:
            return last @ weight(key).T
        # Bound FP32 conversion of large BF16 vocabulary matrices.
        logits = np.empty(m.vocab, dtype=np.float32)
        for start in range(0, m.vocab, 4096):
            rows = slice(start, start + 4096)
            logits[rows] = last @ self.source.read(key, rows=rows).T
        return logits
