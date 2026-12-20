"""Exercise the native compiler through the public Python interface."""

from concurrent.futures import ThreadPoolExecutor
import unittest

from morpharc import Graph
from morpharc_compiler import Pipeline
from morpharc_compiler.vm import encode, HEADER, MAGIC, INST, UNARY


def graph():
    return Graph(
        dict(
            inputs={"x": [2, 3], "bias": [1, 3]},
            nodes=[["a", "add", "x", "bias"], ["y", "relu", "a"]],
            output="y",
        )
    )


class NativeBoundary(unittest.TestCase):
    def test_custom_pass_between_native_groups(self):
        def activation(g):
            g.nodes[-1][1] = "silu"
            return g

        original = graph()
        pipeline = Pipeline()
        pipeline.register("activation", activation)
        result = pipeline.run(original, ("cse", "activation", "fuse", "coalesce"))
        self.assertEqual(result.nodes, [["y", "add_silu", "x", "bias"]])
        self.assertEqual(original.nodes[-1][1], "relu")
        result.nodes[-1][1] = "add"
        self.assertEqual(
            [h["ir"]["nodes"][-1][1] for h in pipeline.history],
            ["relu", "silu", "add_silu", "add_silu"],
        )
        pipeline.register("drop", lambda g: Graph(dict(g.schema(), output="a")))
        with self.assertRaisesRegex(ValueError, "signature"):
            pipeline.run(original, ("cse", "drop", "fuse"))

    def test_bytecode_registers(self):
        raw = Graph(
            dict(
                inputs={"x": [1, 2]},
                nodes=[
                    ["a", "relu", "x"],
                    ["b", "relu", "x"],
                    ["y", "mul", "a", "b"],
                ],
                output="y",
            )
        )
        table = b'[["x",[1,2]]]'
        expected = (
            HEADER.pack(MAGIC, len(table), 2, 2)
            + table
            + INST.pack(2, 0, UNARY)
            + INST.pack(4, 1, 1)
        )
        self.assertEqual(encode(Pipeline().run(raw)), expected)

    def test_parallel_compilation(self):
        original = graph()

        def compile_one(i):
            names = ("cse", "fuse") if i % 2 else ("coalesce",)
            result = Pipeline().run(original, names)
            return result.mlir(), result.coalesce

        expected = [compile_one(i) for i in range(2)]
        self.assertNotEqual(*expected)
        with ThreadPoolExecutor(max_workers=4) as workers:
            self.assertEqual(list(workers.map(compile_one, range(64))), expected * 32)

    def test_malformed_inputs(self):
        for shape in ([True, 1], [3, 2**65], [1, 2**28], [2, 0], [1]):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                Graph(dict(inputs={"x": shape}, nodes=[["y", "relu", "x"]], output="y"))
        with self.assertRaisesRegex(ValueError, "arity"):
            Graph(dict(graph().schema(), nodes=[["y", "mul", "x"]]))
