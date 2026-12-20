"""Differential and rejection tests for the compilation pipeline."""

import json, os, tempfile, unittest
from pathlib import Path
import numpy as np
from morpharc import Graph, Runtime
from morpharc_compiler import Pipeline, specialize
from morpharc_compiler.engine import Engine, tune
from morpharc_compiler.ir import Module, default_dialect
from morpharc_compiler.loops import LoopExecutable, Schedule
from morpharc_compiler.vm import (
    VirtualMachine,
    encode,
    decode,
    INST,
    HEADER,
    UNARY,
    MAGIC,
)


def sample(g):
    rng = np.random.default_rng(12)
    return {k: rng.normal(size=v).astype("f") for k, v in g.inputs.items()}


def compare(y, expected):
    np.testing.assert_allclose(y, expected, rtol=1e-4, atol=1e-5)


class Compiler(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(Path("src/examples/dynamic.json").read_text())
        self.raw = Graph(
            dict(
                inputs={"x": [3, 5], "w": [5, 19], "b": [1, 19]},
                nodes=[
                    ["p", "matmul", "x", "w"],
                    ["q", "add", "p", "b"],
                    ["r", "relu", "q"],
                    ["s", "add", "p", "r"],
                    ["t", "silu", "s"],
                    ["a", "silu", "p"],
                    ["v", "mul", "a", "t"],
                    ["out", "softmax", "v"],
                ],
                output="out",
            )
        )
        self.g = Pipeline().run(self.raw)
        self.data = sample(self.raw)
        self.expected = self.raw.reference(self.data)

    def test_fused_native(self):
        self.assertEqual(
            [n[1] for n in self.g.nodes],
            ["matmul", "add_relu", "add_silu", "silu_mul", "softmax"],
        )
        rt = self.g.compile()
        compare(rt.run(self.data)[0], self.expected)
        if os.environ.get("TEST_METAL") == "1":
            compare(rt.run(self.data, 0)[0], self.expected)
        reordered = dict(
            self.g.schema(), inputs=dict(reversed(list(self.g.inputs.items())))
        )
        with self.assertRaises(ValueError):
            Runtime(Graph(reordered), rt.path)

    def test_shapes(self):
        for op in ("add_silu", "add_relu", "silu_mul"):
            with self.assertRaises(ValueError):
                Graph(
                    dict(
                        inputs={"x": [2, 3], "b": [1, 3 if op == "silu_mul" else 2]},
                        nodes=[["out", op, "x", "b"]],
                        output="out",
                    )
                )
        for bindings in ({}, {"B": 0}, {"B": 1, "C": 3}):
            with self.assertRaises(ValueError):
                specialize(self.spec, bindings, default_dialect())

    def test_loop_tails(self):
        for g, order in ((self.g, "ijk"), (self.raw, "ikj")):
            exe = LoopExecutable(g, Schedule(7, order))
            compare(exe.run(self.data), self.expected)
            self.assertNotIn("@dispatch", (exe.path / "loops.mlir").read_text())

    def test_vm(self):
        blob = encode(self.g)
        vm = VirtualMachine(blob)
        for workers in (1, 3):
            y, events = vm.run(self.data, workers)
            compare(y, self.expected)
            self.assertEqual(len(events), len(self.g.nodes))
        for bad in (
            b"",
            b"X" + blob[1:],
            blob[:-1],
            blob + b"x",
            blob[: -INST.size] + INST.pack(2, 999, 0xFFFFFFFF),
        ):
            with self.assertRaises(ValueError):
                decode(bad)
        with self.assertRaises(ValueError):
            vm.run(dict(self.data, x=self.data["x"].astype("d")))

    def test_bytecode_invariants(self):
        table = b'[["x",[2,3]]]'
        duplicate = b'[["x",[2,3]],["x",[2,3]]]'
        relu = INST.pack(2, 0, UNARY)
        for reason, inputs, count, code in [
            ("size", table, 2, relu),
            ("input binding", duplicate, 1, relu),
            ("register", table, 1, INST.pack(2, 1, UNARY)),
            ("opcode", table, 1, INST.pack(254, 0, UNARY)),
            ("unreachable", table, 2, relu + relu),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(
                ValueError, reason
            ):
                decode(HEADER.pack(MAGIC, len(inputs), count, 1) + inputs + code)

    def test_cse_shared_operand(self):
        raw = Graph(
            dict(
                inputs={"x": [2, 3], "b": [1, 3]},
                nodes=[
                    ["a", "add", "x", "b"],
                    ["b2", "add", "x", "b"],
                    ["c", "relu", "a"],
                    ["d", "mul", "b2", "c"],
                    ["e", "mul", "d", "d"],
                ],
                output="e",
            )
        )
        pipeline = Pipeline()
        g = pipeline.run(raw)
        self.assertEqual(len(g.nodes), 4)
        self.assertEqual(g.nodes[1][1], "relu")
        data = sample(g)
        compare(VirtualMachine(encode(g)).run(data, 2)[0], raw.reference(data))
        self.assertEqual(pipeline.history[0]["after"], 4)

    def test_extensions(self):
        dialect = default_dialect()
        dialect.define("custom.square", 1, lambda emit, x: emit("mul", x, x))
        g = dialect.lower(
            dict(
                inputs={"_tmp0": [1, 2]},
                nodes=[["a", "custom.square", "_tmp0"]],
                output="a",
            )
        )
        mod = Module.loads(Module(g).dumps())
        self.assertEqual(mod.uses[mod.ops[0].operands[0]], 2)
        pipeline = Pipeline()
        pipeline.register("wrong", lambda _: g)
        with self.assertRaises(ValueError):
            pipeline.run(self.raw, ["wrong"])
        with self.assertRaises(ValueError):
            pipeline.register("cse", lambda x: x)

    def test_engine(self):
        engine = Engine(self.spec, "vm", capacity=1)
        for b in (2, 7):
            g = specialize(self.spec, {"B": b}, default_dialect())
            inputs = sample(g)
            compare(engine.run(inputs, 2), g.reference(inputs))
            first = next(iter(engine.cache.values()))
            engine.run(inputs)
            self.assertIs(first, next(iter(engine.cache.values())))
            self.assertEqual(len(engine.cache), 1)
        engine = Engine(
            dict(
                inputs={"a": ["B", 4], "b": ["B", 4]},
                nodes=[["c", "mul", "a", "b"]],
                output="c",
            ),
            "vm",
        )
        with self.assertRaises(ValueError):
            engine.run({"a": np.ones((2, 4), "f"), "b": np.ones((1, 4), "f")})

    def test_coalescing(self):
        # The adjacent x and y slots are both dead before the wide result.
        raw = Graph(
            dict(
                inputs={"x": [2, 3], "y": [2, 3], "w": [3, 6]},
                nodes=[["a", "mul", "x", "y"], ["out", "matmul", "a", "w"]],
                output="out",
            )
        )
        optimized = Pipeline().run(raw)
        self.assertEqual(raw.total - optimized.total, 12)
        self.assertEqual(optimized.offset["out"], 0)
        data = sample(raw)
        compare(optimized.compile().run(data)[0], raw.reference(data))

    def test_tune(self):
        with tempfile.TemporaryDirectory() as d:
            db = Path(d) / "schedules.db"
            _, cold = tune(self.g, self.data, db, 2)
            exe, warm = tune(self.g, self.data, db, 2)
            self.assertFalse(cold["hit"])
            self.assertTrue(warm["hit"])
            self.assertEqual(cold["best"], warm["best"])
            compare(exe.run(self.data), self.expected)
