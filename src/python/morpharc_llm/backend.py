"""MLX Metal runtime. A Session owns one sequence and one KV cache per local layer."""

from pathlib import Path
import time, hashlib, json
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
            packets = np.asarray(
                mx.distributed.all_gather(packet, group=self.world, stream=mx.cpu)
            ).reshape(-1, 33)
            failures = np.flatnonzero(packets[:, 0])
            if failures.size:
                raise ValueError(
                    f"artifact validation failed on ranks {failures.tolist()}"
                ) from problem
            if not (packets == packets[0]).all():
                raise ValueError("different manifests or requests across ranks")
        if problem is not None:
            raise problem
        self.activation = spec["config"].get("morpharc_swiglu", "compiled")
        if self.activation not in ("compiled", "explicit"):
            raise ValueError("unsupported SwiGLU implementation")
        self.plan = spec["programs"][self.rank]
        self.stage = self.plan["stage"]
        self.group = self.world
        self.w = mx.load(str(path))
        mx.eval(self.w)
        self.dt = dtype(l)
        self.position = 0
        self.cache = {}
        self.events = []
        self.profile = False
        self.observer = None
        self.output_rank = (l.pp - 1) * l.tp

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
        if self.layout.tp == 1 or self.layout.pp > 1:
            return self.choose(self.forward(tokens))
        return int(self.forward(tokens, greedy=True).item())

    def forward(self, tokens, *, greedy=False):
        m, l = self.m, self.layout
        n = len(tokens)
        if not n or self.position + n > l.capacity:
            raise ValueError("empty input or KV capacity exceeded")
        if any(type(t) != int or not 0 <= t < m.vocab for t in tokens):
            raise ValueError("invalid token ID")
        x = None
        observer = self.observer
        if observer and (greedy or self.position):
            raise ValueError("debug capture requires a fresh full-prefix forward")
        for op in self.plan["ops"]:
            if observer:
                observer.begin(op)
            code, i = op["code"], op["layer"]
            if self.profile:
                start = time.perf_counter_ns()
            if code == "embed":
                ids = mx.array(tokens, dtype=mx.int32) - op["start"]
                w = self.w["embed"]
                x = mx.where(
                    ((ids >= 0) & (ids < w.shape[0]))[:, None],
                    w[mx.clip(ids, 0, w.shape[0] - 1)],
                    0,
                )
            elif code == "zero_embed":
                x = mx.zeros((n, m.hidden), dtype=self.dt)
            elif code == "zero_partial":
                residual = x
                x = mx.zeros_like(x)
            elif code == "zero_logits":
                # Evaluate the last reduction even when the local head is absent.
                mx.eval(x)
                x = mx.zeros((m.vocab // l.tp,), dtype=self.dt)
            elif greedy and code == "gather":
                # Retain the exact score bits and integer index in an 8-byte packet.
                packet = mx.stack(
                    [
                        mx.max(x).astype(mx.float32).view(mx.int32),
                        mx.argmax(x).astype(mx.int32),
                    ]
                )
                candidates = mx.distributed.all_gather(
                    packet, group=self.group
                ).reshape(-1, 2)
                lane = mx.argmax(candidates[:, 0].view(mx.float32)).astype(mx.int32)
                x = lane * (m.vocab // l.tp) + candidates[lane, 1]
            elif code == "gather_tail":
                # Keep the hybrid tail on the same ordered stream as the reductions.
                mx.eval(x)
                x = mx.distributed.all_gather(x, group=self.world, stream=mx.cpu)[
                    -m.vocab :
                ]
                mx.eval(x)
            elif code == "recv":
                x = mx.distributed.recv(
                    (n, m.hidden), self.dt, op["peer"], group=self.world
                )
            elif code in ("attention", "swiglu"):
                residual = x
                norm = "norm1" if code == "attention" else "norm2"
                x = mx.fast.rms_norm(x, self.w[f"{i}.{norm}"], m.eps)
                if observer:
                    observer.value(
                        "input_norm" if code == "attention" else "post_norm", x
                    )
                if code == "attention":
                    x = self.attention(x, i)
                else:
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
                    x = self.linear(x, f"{i}.down")
            elif code == "reduce":
                if l.pp > 1:
                    # The lazy evaluator may reorder independent zero contributions.
                    # Materialize every hybrid collective in program order.
                    mx.eval(x)
                    x = mx.distributed.all_sum(x, group=self.group, stream=mx.cpu)
                    mx.eval(x)
                else:
                    x = mx.distributed.all_sum(x, group=self.group)
            elif code == "residual":
                x = x + residual
            elif code == "send":
                x = mx.distributed.send(x, op["peer"], group=self.world)
            elif code == "logits":
                last = mx.fast.rms_norm(x[-1:], self.w["norm"], m.eps)
                if observer:
                    observer.value("final_norm", last)
                x = self.linear(last, op["weight"]).reshape(-1)
            elif code == "gather":
                x = mx.distributed.all_gather(x, group=self.group)
            else:
                raise ValueError(code)
            if observer:
                observer.end(x)
            if self.profile:
                mx.eval(x)
                self.events.append(
                    dict(
                        name=code,
                        ph="X",
                        pid=self.rank,
                        tid=0,
                        ts=start / 1000,
                        dur=(time.perf_counter_ns() - start) / 1000,
                        args=dict(layer=i, position=self.position, tokens=n),
                    )
                )
        mx.eval(x, self.cache)
        self.position += n
        return x if self.stage == l.pp - 1 else None

    def choose(self, logits):
        # Only the first lane of the final stage proposes a token.
        token = (
            mx.argmax(logits).astype(mx.int32)
            if self.rank == self.output_rank
            else mx.array(0, mx.int32)
        )
        if self.world is not None:
            if self.layout.pp > 1 and self.layout.tp > 1:
                mx.eval(token)
                token = mx.distributed.all_sum(
                    token.reshape(1), group=self.world, stream=mx.cpu
                )
            else:
                token = mx.distributed.all_sum(token.reshape(1), group=self.world)
        return int(token.item())
