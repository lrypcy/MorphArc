"""Run one named operation at a time with observable intermediate values."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter_ns
import numpy as np
from morpharc_compiler.vm import execute, validate_inputs
from .graph import Node


def evaluate(model, node, args):
    m = model.m
    op = node.op
    a = args[0]
    name = node.name.split(".")[-1]
    p = f"model.layers.{node.layer}."

    def weight(key):
        return model.weight(key + ".weight")

    def heads(t):
        return t.reshape(len(t), -1, m.dim).transpose(1, 0, 2)

    def expand(t):
        return np.repeat(heads(t), m.heads // m.kv, axis=0)

    def norm(t, key):
        return (
            t
            / np.sqrt((t * t).mean(axis=-1, keepdims=True) + node.attrs["eps"])
            * weight(key)
        )

    if op == "embedding":
        return weight("model.embed_tokens")[a]
    if op == "rms_norm":
        key = {
            "input_norm": p + "input_layernorm",
            "post_norm": p + "post_attention_layernorm",
            "final_norm": "model.norm",
        }[name]
        return norm(a, key)
    if op == "linear":
        key = (
            p
            + (
                "self_attn."
                if name in ("q_proj", "k_proj", "v_proj", "o_proj")
                else "mlp."
            )
            + name
        )
        x = a @ weight(key).T
        if node.attrs.get("bias"):
            x += model.weight(key + ".bias")
        return x
    if op == "head_norm":
        return (
            norm(heads(a), p + "self_attn." + name).transpose(1, 0, 2).reshape(a.shape)
        )
    if op == "rope":
        phase = np.outer(
            np.arange(len(a)), node.attrs["theta"] ** (-np.arange(0, m.dim, 2) / m.dim)
        ).astype("f")
        x, y = np.split(heads(a), 2, axis=-1)
        c, s = np.cos(phase), np.sin(phase)
        return (
            np.concatenate((x * c - y * s, y * c + x * s), axis=-1)
            .transpose(1, 0, 2)
            .reshape(a.shape)
        )
    if op == "scaled_qk":
        return (heads(a) @ expand(args[1]).swapaxes(1, 2)) / np.float32(m.dim**0.5)
    if op == "causal_softmax":
        mask = np.triu(np.ones(a.shape[-2:], bool), 1)
        scores = np.where(mask, -np.inf, a)
        z = np.exp(scores - scores.max(-1, keepdims=True))
        return z / z.sum(-1, keepdims=True)
    if op == "attention_value":
        return (a @ expand(args[1])).transpose(1, 0, 2).reshape(node.shape)
    if op == "last_linear":
        return a[-1] @ weight("model.embed_tokens" if m.tied else "lm_head").T
    return execute(op, args)


def stats(value):
    finite = np.isfinite(value)
    vals = value if finite.all() else value[finite]
    return dict(
        min=float(vals.min()) if vals.size else None,
        max=float(vals.max()) if vals.size else None,
        mean=float(vals.mean(dtype=np.float64)) if vals.size else None,
        nan=int(np.isnan(value).sum()),
        inf=int(np.isinf(value).sum()),
    )


@dataclass
class Step:
    node: Node
    value: np.ndarray
    us: float | None

    def trace(self):
        return dict(
            name=self.node.name,
            op=self.node.op,
            shape=list(self.value.shape),
            dtype=str(self.value.dtype),
            us=self.us,
            **stats(self.value),
        )


@dataclass
class Result:
    output: np.ndarray
    tensors: dict
    trace: list
    elapsed_ms: float

    def tensor(self, name):
        return self.tensors[name]

    def print_trace(self, pattern="*"):
        from fnmatch import fnmatchcase

        print(
            "Node                               Shape             Min        Max       Mean  NaN  Inf      us"
        )
        for t in self.trace:
            if not fnmatchcase(t["name"], pattern):
                continue
            values = " ".join(
                f"{t[k]:10.4g}" if t[k] is not None else "       n/a"
                for k in ("min", "max", "mean")
            )
            timing = "   n/a" if t["us"] is None else f"{t['us']:7.1f}"
            print(
                f"{t['name']:<34} {'x'.join(map(str,t['shape'])):<14} {values} {t['nan']:4} {t['inf']:4} {timing}"
            )


def tokens(model, ids):
    if (
        not isinstance(ids, (list, tuple))
        or not 1 <= len(ids) <= model.layout.capacity
        or any(type(i) != int or not 0 <= i < model.m.vocab for i in ids)
    ):
        raise ValueError("invalid input IDs or capacity")
    return np.asarray(ids, np.int32)


class Interpreter:
    def __init__(self, model):
        if model.metal:
            raise ValueError("use trace_metal for a sharded Metal deployment")
        self.model = model

    def steps(self, inputs):
        model = self.model
        if model.decoder:
            data = dict(input_ids=tokens(model, inputs))
            nodes = model.nodes(len(inputs))
        else:
            validate_inputs(model.graph, inputs)
            nodes = model.nodes()
            data = inputs
        remaining = Counter(k for node in nodes for k in node.inputs)
        env = {}
        for node in nodes:
            args = [env[k] for k in node.inputs]
            start = perf_counter_ns()
            if node.op == "input":
                value = data[node.name]
            elif model.decoder:
                value = evaluate(model, node, args)
            else:
                value = execute(node.op, args)
            elapsed = (perf_counter_ns() - start) / 1000
            if value.shape != node.shape or value.dtype != np.dtype(node.dtype):
                raise ValueError(
                    f"{node.name}: unexpected tensor type {value.shape} {value.dtype}"
                )
            env[node.name] = value
            for key in node.inputs:
                remaining[key] -= 1
                if not remaining[key]:
                    del env[key]
            yield Step(node, value, elapsed)

    def run(self, inputs, capture_intermediates=False, trace=True):
        if capture_intermediates:
            size = sum(np.prod(n.shape) * 4 for n in self.model.nodes(len(inputs)))
            if size > 512 * 2**20:
                raise MemoryError(
                    "capture exceeds 512 MiB, use a shorter prefix or steps()"
                )
        start = perf_counter_ns()
        tensors, rows = {}, []
        for step in self.steps(inputs):
            if trace:
                rows.append(step.trace())
            if capture_intermediates:
                tensors[step.node.name] = step.value
        return Result(step.value, tensors, rows, (perf_counter_ns() - start) / 1e6)
