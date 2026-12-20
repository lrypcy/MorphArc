"""Portable register bytecode with verification, bounded decoding and dataflow execution."""

import json, struct
import numpy as np
from morpharc import Graph, OPS, native_core

MAGIC = b"MARC\x01"
HEADER = struct.Struct("<5sIII")
INST = struct.Struct("<BII")
UNARY = 0xFFFFFFFF


def encode(g):
    table = json.dumps(list(g.inputs.items()), separators=(",", ":"))
    return native_core().encode(*g._args(), table)


def decode(blob):
    if len(blob) < HEADER.size:
        raise ValueError("truncated header")
    magic, length, count, result = HEADER.unpack_from(blob)
    end = HEADER.size + length
    if (
        magic != MAGIC
        or length > 2**20
        or count > 100000
        or len(blob) != end + count * INST.size
    ):
        raise ValueError("invalid bytecode size or version")
    entries = json.loads(blob[HEADER.size : end])
    if not isinstance(entries, list) or not entries:
        raise ValueError("invalid input table")
    inputs = {}
    for item in entries:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or item[0] in inputs
            or not isinstance(item[1], list)
        ):
            raise ValueError("invalid input binding")
        inputs[item[0]] = item[1]
    names = list(inputs)
    nodes = []
    for op, x, y in INST.iter_unpack(memoryview(blob)[end:]):
        if op >= len(OPS) or x >= len(names) or (y != UNARY and y >= len(names)):
            raise ValueError("invalid register or opcode")
        out = f"%{len(names)}"
        while out in inputs:
            out = "%" + out
        args = [names[x]] + ([] if y == UNARY else [names[y]])
        nodes.append([out, OPS[op], *args])
        names.append(out)
    if not len(inputs) <= result < len(names):
        raise ValueError("invalid output register")
    g = Graph(
        dict(inputs=inputs, nodes=nodes, output=names[result], planner="coalesce-v1")
    )
    if len(g.nodes) != count:
        raise ValueError("unreachable instruction")
    return g


def execute(op, args):
    a = args[0]
    if op == "matmul":
        return a @ args[1]
    if op == "mul":
        return a * args[1]
    if op.startswith("add"):
        a = a + args[1]
        if op == "add":
            return a
    if op in ("relu", "add_relu"):
        return np.maximum(a, 0)
    if op == "softmax":
        z = np.exp(a - a.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)
    if op in ("silu", "add_silu", "silu_mul"):
        value = a / (1 + np.exp(-a))
        return value * args[1] if op == "silu_mul" else value
    raise ValueError(op)


def validate_inputs(g, data):
    if set(data) != set(g.inputs):
        raise ValueError("unexpected input bindings")
    for name in g.inputs:
        if data[name].dtype != np.float32 or data[name].shape != g.shapes[name]:
            raise ValueError(f"{name}: expected f32 {g.shapes[name]}")


class VirtualMachine:
    def __init__(self, blob):
        self.graph = decode(blob)

    def run(self, data, workers=1):
        """Execute independent branches on bounded native CPU workers."""
        g = self.graph
        validate_inputs(g, data)
        buffers = [data[key].tobytes(order="C") for key in g.inputs]
        raw, events = native_core().execute(*g._args(), buffers, workers)
        return (
            np.frombuffer(raw, dtype=np.float32).reshape(g.shapes[g.output]).copy(),
            events,
        )
