"""Static placement, weight slicing, fusion and communication lowering."""

from dataclasses import dataclass, asdict
import math
from morpharc import native_core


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
    family: str = "llama"
    head_dim: int | None = None
    extra_eos: tuple[int, ...] = ()

    @property
    def dim(self):
        return self.head_dim or self.hidden // self.heads

    @property
    def q_width(self):
        return self.heads * self.dim

    @classmethod
    def parse(cls, d):
        family = d["model_type"]
        if (
            family not in ("llama", "qwen2", "qwen3")
            or d.get("use_sliding_window")
            or (
                d.get("sliding_window")
                and (family == "llama" or d.get("use_sliding_window") is not False)
            )
            or d.get("use_mrope")
            or any(t != "full_attention" for t in d.get("layer_types") or [])
            or (family != "qwen2" and d.get("attention_bias"))
            or d.get("hidden_act", "silu") != "silu"
            or any(
                d.get(k)
                for k in (
                    "rope_scaling",
                    "rope_interleaved",
                    "mlp_bias",
                    "quantization_config",
                    "rope_parameters",
                )
            )
            or d.get("partial_rotary_factor", 1) != 1
        ):
            raise ValueError(
                "requires dense Llama, Qwen2 or Qwen3 with full attention, split-half RoPE and SiLU"
            )
        eos = d.get("eos_token_id")
        stops = d.get("generation_eos", [])
        if not isinstance(stops, list) or any(
            type(x) != int or not 0 <= x < d["vocab_size"] for x in stops
        ):
            raise ValueError("invalid generation EOS")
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
            eos,
            family,
            d.get("head_dim") if family == "qwen3" else None,
            tuple(x for x in stops if x != eos),
        )
        if any(
            type(v) != int or v < 1
            for v in (m.hidden, m.ffn, m.layers, m.heads, m.kv, m.vocab, m.context)
        ):
            raise ValueError("non-positive or non-integral dimension")
        if (
            (m.head_dim is not None and (type(m.head_dim) != int or m.head_dim <= 0))
            or (m.head_dim is None and m.hidden % m.heads)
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
            x % 64 for x in (m.hidden, m.q_width // self.tp, m.ffn // self.tp)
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


def decoder_config(m, l):
    l.verify(m)
    quant_end = (
        (l.quant_end if l.quant_end is not None else m.layers)
        if l.precision == "int4"
        else 0
    )
    dimensions = (
        m.hidden,
        m.ffn,
        m.layers,
        m.q_width,
        m.kv * m.dim,
        m.dim,
        m.vocab,
        l.tp,
        l.pp,
        l.capacity,
        4 if l.precision == "fp32" else 2,
        l.quant_start,
        quant_end,
    )
    return dimensions, m.family, m.tied, l.bounds(m)


def lower(m, l, rank):
    stage, lane, first, end, parts, ops, kv_bytes, weight_bytes = native_core().lower(
        decoder_config(m, l), rank
    )
    weights = {}
    for key, src, shape, axis, start, stop in parts:
        weights.setdefault(key, []).append(Slice(src, shape, axis, start, stop))
    return Program(
        rank, stage, lane, list(range(first, end)), weights, ops, kv_bytes, weight_bytes
    )
