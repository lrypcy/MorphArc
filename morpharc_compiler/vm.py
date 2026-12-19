"""Portable register bytecode with verification, bounded decoding and dataflow execution."""

import json, struct, time
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import numpy as np
from morpharc import Graph, OPS

MAGIC = b"MARC\x01"
HEADER = struct.Struct("<5sIII")
INST = struct.Struct("<BII")
UNARY = 0xFFFFFFFF


def encode(g):
    # Inputs occupy registers [0, N). Each instruction defines the next register.
    table = json.dumps(list(g.inputs.items()), separators=(",", ":")).encode()
    ids = {x: i for i, x in enumerate(g.inputs)}
    code = bytearray()
    for out, op, a, *rest in g.nodes:
        code.extend(INST.pack(OPS.index(op), ids[a], ids[rest[0]] if rest else UNARY))
        ids[out] = len(ids)
    return HEADER.pack(MAGIC, len(table), len(g.nodes), ids[g.output]) + table + code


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
        self.users = {v: [] for v in self.graph.shapes}
        self.pending = {}
        self.instructions = {}
        for out, op, *args in self.graph.nodes:
            self.instructions[out] = (op, args)
            self.pending[out] = sum(a not in self.graph.inputs for a in set(args))
            for a in set(args):
                self.users[a].append(out)

    def run(self, data, workers=1):
        """Schedule ready nodes only. Concurrent branches cannot alias a static arena."""
        g = self.graph
        validate_inputs(g, data)
        if type(workers) != int or not 1 <= workers <= 64:
            raise ValueError("invalid worker count")
        values = dict(data)
        left = {a: len(users) for a, users in self.users.items()}
        pending = self.pending.copy()
        ready = [x for x in pending if not pending[x]]
        active = {}
        events = []

        def task(op, args):
            start = time.monotonic_ns()
            value = execute(op, args)
            return value, start, time.monotonic_ns() - start

        with ThreadPoolExecutor(max_workers=workers) as pool:
            while ready or active:
                while ready and len(active) < workers:
                    name = ready.pop()
                    op, args = self.instructions[name]
                    future = pool.submit(task, op, [values[a] for a in args])
                    active[future] = name
                    for a in set(args):
                        left[a] -= 1
                        if not left[a]:
                            del values[a]
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    name = active.pop(future)
                    values[name], start, elapsed = future.result()
                    events.append(
                        dict(
                            node=name,
                            op=self.instructions[name][0],
                            start_ns=start,
                            duration_ns=elapsed,
                        )
                    )
                    for user in self.users[name]:
                        pending[user] -= 1
                        if not pending[user]:
                            ready.append(user)
        return values[g.output], events
