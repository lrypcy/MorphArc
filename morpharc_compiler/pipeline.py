"""Explicit shape binding and composable SSA rewrites for matrix programs."""

from collections import Counter
import copy, re, time
from morpharc import Graph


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


def fuse(op, args, defs, uses):
    a = args[0]
    if uses[a] != 1 or a not in defs:
        return
    parent, *operands = defs[a]
    if parent == "add" and op in ("silu", "relu"):
        return ("add_" + op, *operands)
    if parent == "silu" and op == "mul":
        return ("silu_mul", *operands, args[1])


def cse(g):
    spec = as_spec(g)
    aliases = {}
    seen = {}
    nodes = []
    for out, op, *args in g.nodes:
        key = (op, *(aliases.get(a, a) for a in args))
        if key in seen:
            if out == g.output:
                # Keep the public output name even if it duplicates an earlier value.
                nodes.append([out, *key])
            else:
                aliases[out] = seen[key]
        else:
            seen[key] = out
            nodes.append([out, *key])
    return Graph(dict(spec, nodes=nodes))


def coalesce(g):
    """Coalesce adjacent free intervals after each last use."""
    g.plan(coalesce=True)
    return g


class Pipeline:
    def __init__(self):
        self.passes = {
            "cse": cse,
            "fuse": lambda g: rewrite(g, fuse),
            "coalesce": coalesce,
        }
        self.history = []

    def register(self, name, transform):
        if not name or name in self.passes or not callable(transform):
            raise ValueError("invalid or duplicate pass")
        self.passes[name] = transform

    def run(self, g, passes=("cse", "fuse", "coalesce")):
        self.history = []
        for name in passes:
            if name not in self.passes:
                raise ValueError(f"unknown pass {name}")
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
        return g
