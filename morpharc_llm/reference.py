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
        self.weights = {k: source.read(k) for k in source.entries}

    def forward(self, ids):
        m = self.m
        w = self.weights
        x = w["model.embed_tokens.weight"][ids]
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
                * w[key + ".weight"]
            )

        for i in range(m.layers):
            p = f"model.layers.{i}."
            z = norm(x, p + "input_layernorm")

            def proj(letter):
                return (
                    (z @ w[p + "self_attn." + letter + "_proj.weight"].T)
                    .reshape(n, -1, m.dim)
                    .transpose(1, 0, 2)
                )

            q, k, v = rotary(proj("q")), rotary(proj("k")), proj("v")
            k, v = (np.repeat(a, m.heads // m.kv, axis=0) for a in (k, v))
            scores = q @ k.transpose(0, 2, 1) / m.dim**0.5
            scores[:, np.triu_indices(n, 1)[0], np.triu_indices(n, 1)[1]] = -np.inf
            probs = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            out = (probs / probs.sum(axis=-1, keepdims=True)) @ v
            x = (
                x
                + out.transpose(1, 0, 2).reshape(n, m.hidden)
                @ w[p + "self_attn.o_proj.weight"].T
            )
            z = norm(x, p + "post_attention_layernorm")
            gate = z @ w[p + "mlp.gate_proj.weight"].T
            up = z @ w[p + "mlp.up_proj.weight"].T
            x = (
                x
                + ((gate / (1 + np.exp(-gate))) * up) @ w[p + "mlp.down_proj.weight"].T
            )
        weight = w["model.embed_tokens.weight" if m.tied else "lm_head.weight"]
        return norm(x[-1], "model.norm") @ weight.T
