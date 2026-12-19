"""Synchronous observations of a single real Metal forward on each MLX rank."""

from time import perf_counter_ns
import numpy as np

COMM = {"reduce", "gather", "gather_tail", "send", "recv"}
SHARDED = {
    "q_proj",
    "k_proj",
    "v_proj",
    "q_norm",
    "k_norm",
    "q_rope",
    "k_rope",
    "context",
    "gate_proj",
    "up_proj",
    "gated",
}


class Recorder:
    def __init__(self, session, ids):
        self.session = session
        self.rows = []
        self.tensors = {}
        self.last = None
        self.prefix = ""
        self.branch = "embedding"
        self.start = self.tick = perf_counter_ns()
        if not session.stage:
            self.put("input_ids", "input", np.asarray(ids, np.int32), [])

    def put(self, name, code, value, inputs, **attrs):
        if name in self.tensors or any(k not in self.tensors for k in inputs):
            raise ValueError(f"invalid rank dependency at {name} {inputs}")
        # np.array synchronizes the MLX value before its scratch storage can be reused.
        a = np.array(value, copy=True)
        end = perf_counter_ns()
        self.tensors[name] = a
        self.rows.append(
            dict(
                name=name,
                op=code,
                inputs=inputs,
                shape=list(a.shape),
                dtype=str(a.dtype),
                layer=self.op["layer"] if hasattr(self, "op") else None,
                attrs=attrs,
                us=(end - self.tick) / 1e3,
                start_us=(self.tick - self.start) / 1e3,
            )
        )
        self.last = name
        self.tick = perf_counter_ns()

    def begin(self, op):
        self.op = op
        i = op["layer"]
        self.prefix = "" if i is None else f"layers.{i}."
        code = op["code"]
        if code in ("attention", "swiglu", "zero_partial"):
            self.skip = self.last
            self.branch = (
                "o_proj"
                if code == "attention"
                or (
                    code == "zero_partial"
                    and self.prefix + "attention_residual" not in self.tensors
                )
                else "down_proj"
            )
        self.tick = perf_counter_ns()

    def value(self, label, x):
        p = self.prefix
        sources = {
            "q_proj": ["input_norm"],
            "k_proj": ["input_norm"],
            "v_proj": ["input_norm"],
            "q_norm": ["q_proj"],
            "k_norm": ["k_proj"],
            "q_rope": ["q_norm" if p + "q_norm" in self.tensors else "q_proj"],
            "k_rope": ["k_norm" if p + "k_norm" in self.tensors else "k_proj"],
            "context": ["q_rope", "k_rope", "v_proj"],
            "gate_proj": ["post_norm"],
            "up_proj": ["post_norm"],
            "gated": ["gate_proj", "up_proj"],
        }
        inputs = [p + k for k in sources[label]] if label in sources else [self.last]
        kind = (
            "rms_norm"
            if label.endswith("_norm")
            else (
                "linear"
                if label.endswith("_proj")
                else (
                    "rope"
                    if label.endswith("_rope")
                    else "sdpa" if label == "context" else "swiglu"
                )
            )
        )
        self.put(p + label, kind, x, inputs)

    def end(self, x):
        code = self.op["code"]
        p = self.prefix
        attrs = {}
        inputs = [self.last] if self.last else []
        if code in ("attention", "swiglu", "zero_partial", "embed", "zero_embed"):
            name = p + self.branch
            if self.session.layout.tp > 1:
                name += ".partial"
            if code in ("attention", "swiglu"):
                code = "linear"
        elif code == "reduce":
            name = p + self.branch
        elif code == "residual":
            name = p + ("attention_residual" if self.branch == "o_proj" else "output")
            inputs.append(self.skip)
        elif code in ("send", "recv"):
            name = code
        else:
            name = (
                "logits.shard"
                if code in ("logits", "zero_logits") and self.session.layout.tp > 1
                else "logits"
            )
        if code in COMM:
            # Logical payload per contributing rank, excluding transport overhead.
            size = (
                self.tensors[self.last].nbytes
                if code.startswith("gather")
                else x.nbytes
            )
            attrs = dict(bytes=int(size), peer=self.op.get("peer", "all"))
        self.put(name, code, x, inputs, **attrs)
