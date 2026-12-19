"""Static placement, weight slicing, fusion and communication lowering."""

from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class Model:
    hidden: int
    ffn: int
    layers: int
    heads: int
    kv: int
    vocab: int
    context: int
    theta: float
    eps: float
    tied: bool
    eos: int | None

    @property
    def dim(self):
        return self.hidden // self.heads

    @classmethod
    def parse(cls, d):
        if (
            d["model_type"] != "llama"
            or d.get("hidden_act", "silu") != "silu"
            or any(
                d.get(k)
                for k in (
                    "rope_scaling",
                    "rope_interleaved",
                    "attention_bias",
                    "mlp_bias",
                    "sliding_window",
                    "quantization_config",
                    "rope_parameters",
                )
            )
            or d.get("partial_rotary_factor", 1) != 1
        ):
            raise ValueError(
                "requires dense Llama with unscaled, split-half RoPE, SiLU and no bias"
            )
        m = cls(
            d["hidden_size"],
            d["intermediate_size"],
            d["num_hidden_layers"],
            d["num_attention_heads"],
            d.get("num_key_value_heads", d["num_attention_heads"]),
            d["vocab_size"],
            d["max_position_embeddings"],
            d.get("rope_theta", 10000.0),
            d["rms_norm_eps"],
            d.get("tie_word_embeddings", False),
            d.get("eos_token_id"),
        )
        if any(
            type(v) != int or v < 1
            for v in (m.hidden, m.ffn, m.layers, m.heads, m.kv, m.vocab, m.context)
        ):
            raise ValueError("non-positive or non-integral dimension")
        if (
            m.hidden % m.heads
            or m.heads % m.kv
            or m.dim % 2
            or d.get("head_dim", m.dim) != m.dim
        ):
            raise ValueError("invalid GQA or RoPE geometry")
        if not all(math.isfinite(v) and v > 0 for v in (m.theta, m.eps)) or (
            m.eos is not None and (type(m.eos) != int or not 0 <= m.eos < m.vocab)
        ):
            raise ValueError("invalid RoPE, normalization or EOS")
        return m


@dataclass(frozen=True)
class Layout:
    tp: int = 1
    pp: int = 1
    capacity: int = 1024
    precision: str = "fp16"

    quant_start: int = 0
    quant_end: int | None = None

    cuts: tuple[int, ...] = ()

    def bounds(self, m):
        if self.cuts:
            return (0, *self.cuts, m.layers)
        return tuple(m.layers * s // self.pp for s in range(self.pp + 1))

    def quantized(self, key):
        if self.precision != "int4" or not key.endswith(
            (".qkv", ".out", ".gate_up", ".down")
        ):
            return False
        index = int(key.partition(".")[0])
        return index >= self.quant_start and (
            self.quant_end is None or index < self.quant_end
        )

    def verify(self, m):
        if self.quant_start or self.quant_end is not None:
            if (
                self.precision != "int4"
                or self.quant_end is None
                or not 0 <= self.quant_start < self.quant_end <= m.layers
            ):
                raise ValueError("invalid INT4 layer range")
        if (
            any(type(x) != int or x < 1 for x in (self.tp, self.pp, self.capacity))
            or self.pp > m.layers
            or self.capacity > m.context
        ):
            raise ValueError("invalid parallel degree or context capacity")
        bounds = self.bounds(m)
        if len(bounds) != self.pp + 1 or any(
            type(x) != int or x >= y for x, y in zip(bounds, bounds[1:])
        ):
            raise ValueError(
                "stage boundaries must be strictly increasing, with one or more layers per stage"
            )
        if m.kv % self.tp or m.ffn % self.tp or m.vocab % self.tp:
            raise ValueError(
                "TP must divide KV heads, intermediate size and vocabulary"
            )
        if self.precision not in ("fp32", "fp16", "int4"):
            raise ValueError("unsupported precision")
        if self.precision == "int4" and any(
            x % 64 for x in (m.hidden, m.hidden // self.tp, m.ffn // self.tp)
        ):
            raise ValueError("INT4 projection input shards must align to groups of 64")

    @property
    def world(self):
        return self.tp * self.pp


@dataclass(frozen=True)
class Slice:
    source: str
    shape: tuple
    axis: int | None
    start: int
    end: int

    def select(self, w):
        if tuple(w.shape) != self.shape:
            raise ValueError(f"{self.source}: expected {self.shape}, got {w.shape}")
        if self.axis is None:
            return w
        return (
            w[self.start : self.end] if self.axis == 0 else w[:, self.start : self.end]
        )


@dataclass
class Program:
    rank: int
    stage: int
    lane: int
    layers: list
    weights: dict
    ops: list
    kv_bytes: int
    weight_bytes: int

    def export(self):
        return asdict(self)


def lower(m, l, rank):
    l.verify(m)
    if not 0 <= rank < l.world:
        raise ValueError("rank out of range")
    s, t = divmod(rank, l.tp)
    bounds = l.bounds(m)
    layers = list(range(bounds[s], bounds[s + 1]))
    h, f, k = m.hidden, m.ffn, m.kv * m.dim
    weights = {}
    ops = []
    width = 4 if l.precision == "fp32" else 2
    size = 0

    def bind(dest, *parts):
        nonlocal size
        weights[dest] = []
        for name, shape, axis in parts:
            step = 0 if axis is None else shape[axis] // l.tp
            weights[dest].append(
                Slice(name + ".weight", shape, axis, t * step, (t + 1) * step)
            )
            elems = math.prod(shape) // (1 if axis is None else l.tp)
            if l.quantized(dest):
                size += elems // 2 + elems // 64 * 4
            else:
                size += elems * width

    def op(code, i=None, **kw):
        ops.append(dict(code=code, layer=i, **kw))

    embed = ("model.embed_tokens", (m.vocab, h), 0)
    if s == 0:
        bind("embed", embed)
        op("embed", start=t * (m.vocab // l.tp))
        if l.tp > 1:
            op("reduce")
    else:
        op("recv", peer=rank - l.tp)
    for i in layers:
        src = f"model.layers.{i}."
        a = src + "self_attn."
        b = src + "mlp."
        bind(f"{i}.norm1", (src + "input_layernorm", (h,), None))
        bind(f"{i}.norm2", (src + "post_attention_layernorm", (h,), None))
        bind(
            f"{i}.qkv",
            *((a + c + "_proj", (n, h), 0) for c, n in zip("qkv", (h, k, k))),
        )
        bind(f"{i}.out", (a + "o_proj", (h, h), 1))
        bind(f"{i}.gate_up", (b + "gate_proj", (f, h), 0), (b + "up_proj", (f, h), 0))
        bind(f"{i}.down", (b + "down_proj", (h, f), 1))
        for code in ("attention", "swiglu"):
            op(code, i)
            if l.tp > 1:
                op("reduce", i)
            op("residual", i)
    if s + 1 < l.pp:
        op("send", peer=rank + l.tp)
    else:
        bind("norm", ("model.norm", (h,), None))
        if not (m.tied and s == 0):
            bind("head", embed if m.tied else ("lm_head", (m.vocab, h), 0))
        op("logits", weight="head" if "head" in weights else "embed")
        if l.tp > 1:
            op("gather")
    if l.tp > 1 and l.pp > 1:
        ops = lower_ring_stages(ops, layers, m.layers, l.pp, s)
    return Program(
        rank,
        s,
        t,
        layers,
        weights,
        ops,
        2 * len(layers) * l.capacity * (k // l.tp) * width,
        size,
    )


def lower_ring_stages(ops, layers, depth, stages, stage):
    """Ring has no subgroups. All lanes execute identical collective order.
    Inactive stages contribute zeros and keep the replicated residual.
    """
    sequence = []

    def emit(code, i=None):
        sequence.append(dict(code=code, layer=i))

    def idle(start, end):
        for i in range(start, end):
            for _ in range(2):
                emit("zero_partial", i)
                emit("reduce", i)
                emit("residual", i)

    if stage:
        emit("zero_embed")
        emit("reduce")
        idle(0, layers[0])
    sequence.extend(o for o in ops if o["code"] not in ("recv", "send", "gather"))
    if stage < stages - 1:
        idle(layers[-1] + 1, depth)
        emit("zero_logits")
    emit("gather_tail")
    return sequence
