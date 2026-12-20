"""MLX Metal runtime. A Session owns one sequence and one KV cache per local layer."""

from pathlib import Path
import hashlib, json
from morpharc import native_core
from .ir import decoder_config
import mlx.core as mx
import numpy as np
from .compiler import digest, read_plan


def dtype(layout):
    return mx.float32 if layout.precision == "fp32" else mx.float16


def pack_rank(prog, layout, ckpt, path):
    tensors = {}
    for key, slices in prog.weights.items():
        a = mx.array(
            np.concatenate([ckpt.read(p.source, p) for p in slices], axis=0),
            dtype=dtype(layout),
        )
        if layout.quantized(key):
            tensors[key], tensors[key + ".scales"], tensors[key + ".biases"] = (
                mx.quantize(a, group_size=64, bits=4)
            )
        else:
            tensors[key] = a
        mx.eval(tensors)
    if sum(t.nbytes for t in tensors.values()) != prog.weight_bytes:
        raise ValueError("packed bytes differ from IR")
    mx.save_safetensors(str(path), tensors)


@mx.compile
def swiglu(x):
    gate, up = mx.split(x, 2, axis=-1)
    return gate * mx.sigmoid(gate) * up


class Session:
    def __init__(self, directory, distributed=False, request=None):
        if not mx.metal.is_available():
            raise RuntimeError("Metal is required")
        mx.set_default_device(mx.gpu)
        folder = Path(directory)
        self.world = (
            mx.distributed.init(strict=True, backend="ring") if distributed else None
        )
        self.rank = self.world.rank() if distributed else 0
        path = folder / f"rank-{self.rank}.safetensors"
        problem = None
        marker = bytes(32)
        try:
            spec, self.m, self.layout = read_plan(folder)
            l = self.layout
            if (l.world > 1) != distributed or (
                distributed and self.world.size() != l.world
            ):
                raise ValueError(
                    "rank count does not match manifest; launch via mlx.launch with --distributed"
                )
            if digest(path) != spec["files"][path.name]:
                raise ValueError("weight integrity failure")
            marker = hashlib.sha256(
                json.dumps([spec, request], sort_keys=True).encode()
            ).digest()
        except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
            problem = error
        if distributed:
            # Exchange a fixed-size status before executing shape-dependent collectives.
            packet = mx.array([int(problem is not None), *marker], dtype=mx.int32)
            try:
                native_core().startup(mx, self.world, packet)
            except ValueError as exc:
                raise exc from problem
        if problem is not None:
            raise problem
        self._bind(spec["config"], spec["programs"][self.rank], path)

    @classmethod
    def isolated(cls, root):
        from .partition import _load_part

        record, model, layout = _load_part(root)
        if layout.tp != 1:
            raise ValueError("isolated execution requires a single TP lane")
        if not mx.metal.is_available():
            raise RuntimeError("Metal is required")
        mx.set_default_device(mx.gpu)
        self = cls.__new__(cls)
        self.m, self.layout, self.world = model, layout, None
        self.rank = record["port"][0]
        self._bind(
            record["contract"]["config"],
            record["program"],
            root / f"rank-{self.rank}.safetensors",
        )
        return self

    def run_stage(self, inputs):
        a = np.asarray(inputs)
        if self.stage == 0:
            if (
                a.ndim != 1
                or a.dtype.kind not in "iu"
                or np.any((a < 0) | (a >= self.m.vocab))
            ):
                raise ValueError("expected valid token IDs")
            data = a.tolist()
        else:
            if (
                a.ndim != 2
                or a.shape[1] != self.m.hidden
                or a.dtype != np.dtype(self.layout.precision.replace("fp", "float"))
                or not np.isfinite(a).all()
            ):
                raise ValueError("invalid stage boundary tensor")
            data = mx.array(a)
        if not 0 < len(a) <= self.layout.capacity:
            raise ValueError("invalid prefix length")
        self.reset()
        y = native_core().forward(self._controller, self, data, False, True)
        mx.eval(y, self.cache)
        return np.array(y)

    def _bind(self, config, program, path):
        l = self.layout
        self.activation = config.get("morpharc_swiglu", "compiled")
        if self.activation not in ("compiled", "explicit"):
            raise ValueError("unsupported SwiGLU implementation")
        self.plan = program
        self.stage = self.plan["stage"]
        self._mx = mx
        self._ops = self.plan["ops"]
        self._controller, self.output_rank, self._compact = native_core().rank_plan(
            decoder_config(self.m, l), self.rank
        )
        self.w = mx.load(str(path))
        mx.eval(self.w)
        self.dt = dtype(l)
        self.position = 0
        self.cache = {}
        self.events = []
        self.profile = False
        self.observer = None

    def reset(self):
        self.position = 0
        self.events.clear()

    def linear(self, x, key):
        w = self.w[key]
        if key + ".scales" in self.w:
            return mx.quantized_matmul(
                x,
                w,
                self.w[key + ".scales"],
                self.w[key + ".biases"],
                bits=4,
                group_size=64,
            )
        return x @ w.T

    def attention(self, x, i):
        m, l = self.m, self.layout
        qh, kh = m.heads // l.tp, m.kv // l.tp
        d, n = m.dim, x.shape[0]
        qkv = self.linear(x, f"{i}.qkv")
        if m.family == "qwen2":
            qkv = qkv + self.w[f"{i}.bias"]
        q, k, v = mx.split(qkv, [qh * d, (qh + kh) * d], axis=-1)

        if self.observer:
            for letter, value in zip("qkv", (q, k, v)):
                self.observer.value(letter + "_proj", value)

        def heads(t):
            return t.reshape(1, n, -1, d).transpose(0, 2, 1, 3)

        def rotate(t, letter):
            t = heads(t)
            if m.family == "qwen3":
                t = mx.fast.rms_norm(t, self.w[f"{i}.{letter}_norm"], m.eps)
                if self.observer:
                    self.observer.value(
                        letter + "_norm", t.transpose(0, 2, 1, 3).reshape(n, -1)
                    )
            return mx.fast.rope(
                t,
                d,
                traditional=False,
                base=m.theta,
                scale=1.0,
                offset=self.position,
            )

        q, k, v = rotate(q, "q"), rotate(k, "k"), heads(v)
        if self.observer:
            for letter, value in zip("qk", (q, k)):
                self.observer.value(
                    letter + "_rope", value.transpose(0, 2, 1, 3).reshape(n, -1)
                )
        end = self.position + n
        if i not in self.cache:
            self.cache[i] = tuple(
                mx.zeros((1, kh, l.capacity, d), dtype=self.dt) for _ in range(2)
            )
        keys, values = self.cache[i]
        keys[:, :, self.position : end, :] = k
        values[:, :, self.position : end, :] = v
        y = mx.fast.scaled_dot_product_attention(
            q,
            keys[:, :, :end, :],
            values[:, :, :end, :],
            scale=d**-0.5,
            mask="causal" if n > 1 else None,
        )
        context = y.transpose(0, 2, 1, 3).reshape(n, qh * d)
        if self.observer:
            self.observer.value("context", context)
        return self.linear(context, f"{i}.out")

    def greedy_step(self, tokens):
        if not self._compact:
            return self.choose(self.forward(tokens))
        return int(self.forward(tokens, greedy=True).item())

    def forward(self, tokens, *, greedy=False):
        m, l = self.m, self.layout
        n = len(tokens)
        if not n or self.position + n > l.capacity:
            raise ValueError("empty input or KV capacity exceeded")
        if any(type(t) != int or not 0 <= t < m.vocab for t in tokens):
            raise ValueError("invalid token ID")
        if self.observer and (greedy or self.position):
            raise ValueError("debug capture requires a fresh full-prefix forward")
        x = native_core().forward(self._controller, self, tokens, greedy)
        mx.eval(x, self.cache)
        self.position += n
        return x if self.stage == l.pp - 1 else None

    def _record(self, op, start, duration, n):
        self.events.append(
            dict(
                name=op["code"],
                ph="X",
                pid=self.rank,
                tid=0,
                ts=start / 1000,
                dur=duration / 1000,
                args=dict(layer=op["layer"], position=self.position, tokens=n),
            )
        )

    def _embed(self, tokens, start):
        ids = mx.array(tokens, dtype=mx.int32) - start
        w = self.w["embed"]
        return mx.where(
            ((ids >= 0) & (ids < w.shape[0]))[:, None],
            w[mx.clip(ids, 0, w.shape[0] - 1)],
            0,
        )

    def _zero_embed(self, n):
        return mx.zeros((n, self.m.hidden), dtype=self.dt)

    def _zero_logits(self):
        return mx.zeros((self.m.vocab // self.layout.tp,), dtype=self.dt)

    def _tail(self, gathered):
        return gathered[-self.m.vocab :]

    def _pack_candidate(self, x):
        return mx.stack(
            [mx.max(x).astype(mx.float32).view(mx.int32), mx.argmax(x).astype(mx.int32)]
        )

    def _unpack_candidate(self, packet):
        candidates = packet.reshape(-1, 2)
        lane = mx.argmax(candidates[:, 0].view(mx.float32)).astype(mx.int32)
        return lane * (self.m.vocab // self.layout.tp) + candidates[lane, 1]

    def _block(self, x, code, i):
        observer = self.observer
        norm = "norm1" if code == "attention" else "norm2"
        x = mx.fast.rms_norm(x, self.w[f"{i}.{norm}"], self.m.eps)
        if observer:
            observer.value("input_norm" if code == "attention" else "post_norm", x)
        if code == "attention":
            return self.attention(x, i)
        pair = self.linear(x, f"{i}.gate_up")
        if observer:
            for label, part in zip(
                ("gate_proj", "up_proj"), mx.split(pair, 2, axis=-1)
            ):
                observer.value(label, part)
        if self.activation == "explicit":
            gate, up = mx.split(pair, 2, axis=-1)
            x = gate * mx.sigmoid(gate) * up
        else:
            x = swiglu(pair)
        if observer:
            observer.value("gated", x)
        return self.linear(x, f"{i}.down")

    def _logits(self, x, weight):
        last = mx.fast.rms_norm(x[-1:], self.w["norm"], self.m.eps)
        if self.observer:
            self.observer.value("final_norm", last)
        return self.linear(last, weight).reshape(-1)

    def _proposal(self, logits):
        if logits is None:
            return mx.array([0], mx.int32)
        return mx.argmax(logits).astype(mx.int32).reshape(1)

    def choose(self, logits):
        return int(native_core().choose(self._controller, self, logits))
