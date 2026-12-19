"""Extensible operation definitions and shape-checked SSA construction."""

from dataclasses import dataclass
from collections import Counter
import json
from morpharc import Graph, OPS
from .pipeline import as_spec


@dataclass(frozen=True)
class Value:
    name: str
    shape: tuple[int, int]
    dtype: str = "f32"


@dataclass(frozen=True)
class Operation:
    opcode: str
    operands: tuple[Value, ...]
    result: Value


class Dialect:
    """Custom ops expand into primitive SSA instructions before target selection."""

    def __init__(self):
        self.rules = {}

    def define(self, name, arity, expand):
        if (
            name in OPS
            or name in self.rules
            or "." not in name
            or arity < 1
            or not callable(expand)
        ):
            raise ValueError(f"invalid or duplicate opcode: {name}")
        self.rules[name] = (arity, expand)

    def lower(self, spec):
        known = set(spec["inputs"])
        reserved = known | {n[0] for n in spec["nodes"]}
        nodes = []
        for index, (out, op, *args) in enumerate(spec["nodes"]):
            if out in known or any(x not in known for x in args):
                raise ValueError(f"invalid SSA at instruction {index}")
            if op in self.rules:
                arity, expand = self.rules[op]
                if len(args) != arity:
                    raise ValueError(f"{op}: expected {arity} operands")
                available = set(args)

                def emit(code, *operands):
                    if code not in OPS or not set(operands) <= available:
                        raise ValueError("invalid expansion")
                    key = f"_tmp{len(nodes)}"
                    while key in reserved:
                        key += "_"
                    available.add(key)
                    nodes.append([key, code, *operands])
                    return key

                first = len(nodes)
                result = expand(emit, *args)
                if len(nodes) == first or result != nodes[-1][0]:
                    raise ValueError("expansion must return its last result")
                nodes[-1][0] = out
            else:
                nodes.append([out, op, *args])
            known.add(out)
        return Graph(dict(spec, nodes=nodes))


def default_dialect():
    dialect = Dialect()
    dialect.define(
        "nn.linear", 3, lambda emit, x, w, b: emit("add", emit("matmul", x, w), b)
    )
    dialect.define("nn.swiglu", 2, lambda emit, a, b: emit("mul", emit("silu", a), b))
    return dialect


class Module:
    def __init__(self, graph):
        self.graph = Graph(as_spec(graph))
        values = {name: Value(name, dims) for name, dims in self.graph.shapes.items()}
        self.ops = tuple(
            Operation(op, tuple(values[a] for a in args), values[out])
            for out, op, *args in self.graph.nodes
        )
        self.uses = Counter(v for op in self.ops for v in op.operands)

    def dumps(self):
        return json.dumps(dict(version=1, **as_spec(self.graph)), indent=2)

    @classmethod
    def loads(cls, text):
        doc = json.loads(text)
        if doc.pop("version") != 1:
            raise ValueError("unsupported IR version")
        return cls(Graph(doc))
