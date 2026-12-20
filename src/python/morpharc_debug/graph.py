"""Typed inspection views for matrix graphs and dense decoder programs."""

import copy, difflib, json, math, re
from dataclasses import dataclass, field, replace, asdict
from pathlib import Path
import numpy as np
from morpharc import Graph
from morpharc_compiler.edit import edit
from morpharc_compiler.ir import default_dialect
from morpharc_compiler.pipeline import Pipeline, specialize
from morpharc_llm.compiler import read_plan, digest
from morpharc_llm.ir import lower


@dataclass(frozen=True)
class Node:
    name: str
    op: str
    inputs: tuple
    shape: tuple
    attrs: dict = field(default_factory=dict)
    dtype: str = "float32"
    layer: int | None = None

    def text(self):
        expr = ", ".join("%" + x for x in self.inputs)
        attrs = " ".join(f"{k}={v}" for k, v in self.attrs.items())
        shape = "x".join(map(str, self.shape))
        suffix = " " + attrs if attrs else ""
        return f"%{self.name} = {self.op}({expr}){suffix} -> {self.dtype}[{shape}]"


def decoder_nodes(m, n, relu):
    h, q, k, f = m.hidden, m.q_width, m.kv * m.dim, m.ffn
    nodes = [
        Node("input_ids", "input", (), (n,), dtype="int32"),
        Node("embedding", "embedding", ("input_ids",), (n, h)),
    ]
    x = "embedding"
    for i in range(m.layers):

        def add(name, op, args, width, **attrs):
            key = f"layers.{i}.{name}"
            shape = width if isinstance(width, tuple) else (n, width)
            nodes.append(Node(key, op, tuple(args), shape, attrs, layer=i))
            return key

        a = add("input_norm", "rms_norm", [x], h, eps=m.eps)
        query, key, val = [
            add(c + "_proj", "linear", [a], w, bias=m.family == "qwen2")
            for c, w in zip("qkv", (q, k, k))
        ]
        if m.family == "qwen3":
            query = add("q_norm", "head_norm", [query], q, eps=m.eps)
            key = add("k_norm", "head_norm", [key], k, eps=m.eps)
        query = add("q_rope", "rope", [query], q, theta=m.theta)
        key = add("k_rope", "rope", [key], k, theta=m.theta)
        scores = add("scores", "scaled_qk", [query, key], (m.heads, n, n))
        probs = add("probabilities", "causal_softmax", [scores], (m.heads, n, n))
        context = add("context", "attention_value", [probs, val], q)
        out = add("o_proj", "linear", [context], h)
        x = add("attention_residual", "add", [x, out], h)
        z = add("post_norm", "rms_norm", [x], h, eps=m.eps)
        gate = add("gate_proj", "linear", [z], f)
        up = add("up_proj", "linear", [z], f)
        act = add("activation", "relu" if i in relu else "silu", [gate], f)
        gated = add("gated", "mul", [act, up], f)
        down = add("down_proj", "linear", [gated], h)
        x = add("output", "add", [x, down], h)
    nodes.extend(
        [
            Node("final_norm", "rms_norm", (x,), (n, h), dict(eps=m.eps)),
            Node("logits", "last_linear", ("final_norm",), (m.vocab,)),
        ]
    )
    return nodes


class Model:
    def __init__(self, path, bindings=None):
        self.path = Path(path).resolve()
        self.name = self.path.stem
        self.decoder = self.path.is_dir()
        self.metal = False
        self.relu = frozenset()
        if not self.decoder:
            if self.path.suffix == ".masm":
                from morpharc_compiler import assemble

                if bindings:
                    raise ValueError("assembly requires static dimensions")
                self.graph = assemble(self.path.read_text())
                return
            doc = json.loads(self.path.read_text())
            self.graph = specialize(doc, bindings or {}, default_dialect())
            return
        if bindings:
            raise ValueError("decoder lengths follow the token input")
        spec, self.m, self.layout = read_plan(self.path)
        self.name = f"{self.m.family} / {self.path.name}"
        self.programs = spec["programs"]
        self.metal = spec["target"] == "metal"
        if self.metal:
            return
        if (
            spec["target"] != "cpu"
            or self.layout.world != 1
            or self.layout.precision != "fp32"
        ):
            raise ValueError("decoder debugger requires a single-rank FP32 CPU bundle")
        self.program = lower(self.m, self.layout, 0)
        self.slices = {}
        cursor = 0
        for parts in self.program.weights.values():
            for p in parts:
                self.slices[p.source] = (cursor, p.shape)
                cursor += math.prod(p.shape)
        self.weight_path = self.path / "weights.bin"
        self.checksum = spec["files"]["weights.bin"]
        if self.weight_path.stat().st_size != cursor * 4:
            raise ValueError("invalid weight size")
        self._weights = None

    @property
    def weights(self):
        if self._weights is None:
            if digest(self.weight_path) != self.checksum:
                raise ValueError("weights changed")
            self._weights = np.memmap(self.weight_path, dtype=np.float32, mode="r")
        return self._weights

    def weight(self, name):
        off, shape = self.slices[name]
        return self.weights[off : off + math.prod(shape)].reshape(shape)

    def sample(self):
        if self.decoder:
            return [1, 2, 3, 4][: self.layout.capacity]
        rng = np.random.default_rng(42)
        return {
            k: rng.normal(0, 0.1, v).astype("f") for k, v in self.graph.inputs.items()
        }

    def clone(self):
        if self.metal:
            raise ValueError("repack Metal edits before tracing")
        new = copy.copy(self)
        if not self.decoder:
            new.graph = Graph(copy.deepcopy(self.graph.schema()))
        return new

    def nodes(self, length=1):
        if self.decoder:
            if not 1 <= length <= self.layout.capacity:
                raise ValueError("invalid prefix length")
            nodes = decoder_nodes(self.m, length, self.relu)
            if self.metal:
                dtype = "float32" if self.layout.precision == "fp32" else "float16"
                for i, n in enumerate(nodes):
                    if n.op != "input":
                        shape = (
                            (1, self.m.hidden) if n.name == "final_norm" else n.shape
                        )
                        nodes[i] = replace(n, dtype=dtype, shape=shape)
            return nodes
        g = self.graph
        return [Node(k, "input", (), g.shapes[k]) for k in g.inputs] + [
            Node(k, op, tuple(args), g.shapes[k]) for k, op, *args in g.nodes
        ]

    def replace_op(self, name, implementation):
        new = self.clone()
        if self.decoder:
            match = re.fullmatch(r"layers\.(\d+)\.activation", name)
            if (
                not match
                or int(match[1]) >= self.m.layers
                or implementation not in ("relu", "silu")
            ):
                raise ValueError("expected layers.N.activation with relu or silu")
            i = int(match[1])
            new.relu = self.relu | {i} if implementation == "relu" else self.relu - {i}
        else:
            new.graph = Graph(
                edit(
                    self.graph.schema(),
                    [dict(edit="replace", name=name, op=implementation)],
                )
            )
        return new

    def edit(self, recipe):
        new = self.clone()
        if not self.decoder:
            new.graph = Graph(edit(self.graph.schema(), recipe["changes"]))
            return new
        if set(recipe) - {"replace", "attributes"}:
            raise ValueError("unknown decoder edit")
        for k, v in recipe.get("replace", {}).items():
            new = new.replace_op(k, v)
        for k, v in recipe.get("attributes", {}).items():
            if (
                k not in ("eps", "theta")
                or type(v) not in (int, float)
                or not math.isfinite(v)
                or v <= 0
            ):
                raise ValueError("invalid decoder attribute")
            new.m = replace(new.m, **{k: v})
        return new

    def optimize(self):
        if self.metal:
            return self, [
                dict(name="lower_rank_" + str(p["rank"]), ir=p["ops"])
                for p in self.programs
            ]
        if self.decoder:
            schedule = copy.deepcopy(self.program.export())
            for op in schedule["ops"]:
                if op["code"] == "swiglu" and op["layer"] in self.relu:
                    op["code"] = "reglu"
            return self, [dict(name="lower_decoder", ir=schedule["ops"])]
        pipeline = Pipeline()
        optimized = self.clone()
        optimized.graph = pipeline.run(self.graph)
        return optimized, pipeline.history

    def dump(self, stage="model", length=1, layer=None):
        if stage == "model":
            return "\n".join(
                n.text()
                for n in self.nodes(length)
                if layer is None or n.layer == layer
            )
        if stage == "tensor":
            if self.decoder:
                return self.dump("model", length, layer)
            return self.optimize()[0].dump("model")
        if stage == "distributed" and self.decoder:
            if self.metal:
                return json.dumps(self.programs, indent=2)
            program = self.program.export()
            program["ops"] = self.optimize()[1][0]["ir"]
            return json.dumps(program, indent=2)
        if stage == "passes":
            return json.dumps(self.optimize()[1], indent=2)
        if stage == "json":
            return json.dumps([asdict(x) for x in self.nodes(length)], indent=2)
        raise ValueError(f"unsupported graph stage {stage}")

    def print_graph(self, **options):
        print(self.dump("model", **options))

    def diff(self, other, length=1):
        return "\n".join(
            difflib.unified_diff(
                self.dump(length=length).splitlines(),
                other.dump(length=length).splitlines(),
                "original",
                "edited",
                n=1,
                lineterm="",
            )
        )

    def compile(self, **options):
        from .compiler import Compiler

        return Compiler(**options).compile(self)


def load(path, bindings=None):
    return Model(path, bindings)
