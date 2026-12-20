"""Explicit shape binding and composable SSA rewrites for matrix programs."""

from collections import Counter
import copy, re, time
from morpharc import Graph, native_core


def specialize(spec, bindings, dialect=None):
    spec = copy.deepcopy(spec)
    used = set()
    for key, shape in spec["inputs"].items():
        dims = []
        for d in shape:
            if isinstance(d, str):
                if not re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", d) or d not in bindings:
                    raise ValueError(f"unbound dimension {d}")
                used.add(d)
                d = bindings[d]
            dims.append(d)
        spec["inputs"][key] = dims
    if used != set(bindings):
        raise ValueError("unused dimension binding")
    return dialect.lower(spec) if dialect is not None else Graph(spec)


def as_spec(g):
    return copy.deepcopy(g.schema())


def rewrite(g, rule):
    """Rewrite live expressions in dominance order. The verifier drops new dead code."""
    uses = Counter(a for _, _, *args in g.nodes for a in args)
    producers = {}
    result = as_spec(g)
    result["nodes"] = []
    for out, op, *args in g.nodes:
        change = rule(op, tuple(args), producers, uses)
        expr = tuple(change) if change else (op, *args)
        result["nodes"].append([out, *expr])
        producers[out] = expr
    return Graph(result)


DEFAULT_PASSES = ("cse", "fuse", "coalesce")
BUILTINS = DEFAULT_PASSES + ("simplify", "fuse_rhs", "schedule")


class Pipeline:
    def __init__(self):
        self.passes = {}
        self.history = []

    def register(self, name, transform):
        if (
            not name
            or name in BUILTINS
            or name in self.passes
            or not callable(transform)
        ):
            raise ValueError("invalid or duplicate pass")
        self.passes[name] = transform

    def _native(self, graph, names):
        # One binding call for each contiguous group of built-in passes.
        result = native_core().graph(*graph._args(), names)
        out = Graph.__new__(Graph)
        out.inputs = copy.deepcopy(graph.inputs)
        out.output = graph.output
        before, total = len(graph.nodes), graph.total
        for name, (nodes, size, coalesced, elapsed) in zip(names, out._apply(result)):
            spec = dict(
                inputs=copy.deepcopy(graph.inputs), nodes=nodes, output=out.output
            )
            if coalesced:
                spec["planner"] = "coalesce-v1"
            self.history.append(
                dict(
                    name=name,
                    before=before,
                    after=len(nodes),
                    bytes_before=4 * total,
                    bytes_after=4 * size,
                    time_us=elapsed,
                    ir=spec,
                )
            )
            before, total = len(nodes), size
        return out

    def run(self, g, passes=DEFAULT_PASSES):
        self.history = []
        pending = []
        for name in passes:
            if name in BUILTINS:
                pending.append(name)
                continue
            if name not in self.passes:
                raise ValueError(f"unknown pass {name}")
            if pending:
                g = self._native(g, pending)
                pending = []
            start = time.perf_counter_ns()
            candidate = self.passes[name](Graph(as_spec(g)))
            checked = Graph(as_spec(candidate))
            if (
                checked.output != g.output
                or list(checked.inputs.items()) != list(g.inputs.items())
                or checked.shapes[checked.output] != g.shapes[g.output]
            ):
                raise ValueError(f"{name}: incompatible public signature")
            self.history.append(
                dict(
                    name=name,
                    before=len(g.nodes),
                    after=len(checked.nodes),
                    bytes_before=g.total * 4,
                    bytes_after=checked.total * 4,
                    time_us=(time.perf_counter_ns() - start) / 1000,
                    ir=as_spec(checked),
                )
            )
            g = checked
        return self._native(g, pending) if pending else g
