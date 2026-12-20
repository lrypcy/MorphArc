"""Check the native scheduler, search controller and both assembly paths."""

from pathlib import Path
import platform
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from morpharc import native_core
from morpharc_compiler import assemble, Pipeline
from morpharc_compiler.assembly import AssemblyKernel, compile_kernel
from morpharc_compiler.vm import VirtualMachine, encode
from morpharc_compiler.loops import LoopExecutable
from morpharc_compiler.engine import tune
from morpharc_debug import load

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class Runtime(unittest.TestCase):
    def test_vm_branches(self):
        graph = assemble(
            """
        .op sq %a
          mul %t %a %a
          relu %z %t
        .end
        .input %x 7 9
        .input %y 7 9
        sq %a %x
        sq %b %y
        add %result %a %b
        .return %result
        """
        )
        vm = VirtualMachine(encode(graph))

        def run(seed):
            rng = np.random.default_rng(seed)
            inputs = {
                name: rng.normal(size=(7, 18)).astype("f")[:, ::2]
                for name in graph.inputs
            }
            y, trace = vm.run(inputs, workers=4)
            np.testing.assert_allclose(y, graph.reference(inputs), rtol=1e-5)
            self.assertEqual(len(trace), 5)
            self.assertEqual(trace[-1]["op"], "add")

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(run, range(20)))
        for invalid in (0, 65, True):
            with self.assertRaises(ValueError):
                vm.run({k: np.ones((7, 9), "f") for k in graph.inputs}, workers=invalid)

    def test_custom_instruction(self):
        path = EXAMPLES / "gated.masm"
        g = assemble(path.read_text())
        self.assertEqual(g.schema(), load(path).graph.schema())
        rng = np.random.default_rng(9)
        data = {k: rng.normal(size=v).astype("f") for k, v in g.inputs.items()}
        shifted = data["x"] @ data["w"] + data["bias"]
        expected = shifted / (1 + np.exp(-shifted)) * data["up"]
        optimized = Pipeline().run(g)
        for out in (
            LoopExecutable(optimized).run(data),
            VirtualMachine(encode(optimized)).run(data)[0],
        ):
            np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)

    def test_rejected_assembly(self):
        for program in (
            "relu %x %x",
            "relu %r %bad",
            "add %r %x",
            "bad %r %x",
            ".op relu %x",
            ".op f %x\nf %r %x\n.end",
            ".op f %x\nrelu %r %missing\n.end",
            "relu %r %x\n.return %r\nrelu %t %x",
        ):
            with self.subTest(program=program), self.assertRaisesRegex(
                ValueError, "assembly line"
            ):
                assemble(".input %x 1 2\n" + program + "\n.return %r")

    def test_failed_timing(self):
        g = assemble(".input %x 1 1\nrelu %y %x\n.return %y")
        with self.assertRaisesRegex(ValueError, "non-finite"):
            tune(g, {"x": np.array([[np.nan]], dtype="f")}, ":memory:")

        def validate(result):
            raise ArithmeticError("numerical mismatch")

        with self.assertRaisesRegex(ArithmeticError, "numerical mismatch"):
            native_core().tune("loops", 2, lambda c, o: lambda: 1, validate)
        with self.assertRaises(ValueError):
            native_core().tune("cpu", 0, None, None)

    @unittest.skipUnless(
        platform.system() == "Darwin" and platform.machine() == "arm64",
        "requires Apple Silicon",
    )
    def test_arm_kernels(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as d:
            for name, isa, abi in (
                ("mul_f32", "neon", "f32-binary"),
                ("dot_i8", "dotprod", "i8-dot4"),
            ):
                path = compile_kernel(
                    EXAMPLES / (name + ".S"), Path(d) / name, isa=isa, abi=abi
                )
                op = AssemblyKernel(path)
                for n in (1, 2, 3, 4, 5, 7, 13, 32):
                    if isa == "dotprod":
                        a, b = rng.integers(-128, 128, (2, 3, n * 4), dtype="i1")
                        expected = (a.astype("i") * b).reshape(3, n, 4).sum(-1)
                    else:
                        a, b = rng.normal(size=(2, 3, n)).astype("f")
                        expected = a * b
                    np.testing.assert_array_equal(op(a, b), expected)
                with self.assertRaises(ValueError):
                    op(a.astype("d"), b)
            with self.assertRaises(ValueError):
                op(a[:, :3], b[:, :3])
