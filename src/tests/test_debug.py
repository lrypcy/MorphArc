"""Offline graph debugger acceptance checks."""

import unittest
import numpy as np
import morpharc as arc


class Debugger(unittest.TestCase):
    def test_graph(self):
        model = arc.load("src/examples/mlp.json")
        self.assertIn("activated", model.dump("model"))
        inputs = model.sample()
        changed = model.replace_op("activated", "relu")
        self.assertEqual(arc.compare(model, changed, inputs).first, "activated")
        self.assertIn("silu", model.dump("model"))
        self.assertIn("add_silu", model.dump("tensor"))
        steps = (
            step
            for step in arc.Interpreter(model).steps(inputs)
            if step.node.op != "input"
        )
        self.assertEqual(next(steps).node.name, "hidden")
        self.assertEqual(next(steps).node.name, "biased")
        self.assertTrue(arc.compare(model, model.compile(), inputs).passed)

    def test_report_and_cli(self):
        import json, tempfile, subprocess, sys
        from pathlib import Path
        from morpharc_debug.compare import metrics

        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            name = "</script><b>escape</b>"
            source = root / "model.json"
            source.write_text(
                json.dumps(
                    dict(inputs={"x": [1, 2]}, nodes=[[name, "relu", "x"]], output=name)
                )
            )
            m = arc.load(source)
            html = arc.visualize(m, root / "view.html")
            self.assertNotIn(name, html.read_text())
            self.assertNotIn("/*MODEL_DATA*/", html.read_text())
            args = [sys.executable, "-m", "morpharc", "run", str(source), "--step"]
            trial = subprocess.run(
                args, text=True, input="p\n\n\n", capture_output=True, check=True
            )
            self.assertIn("Output", trial.stdout)
            out = root / "snapshot.npz"
            subprocess.run(
                args[:-1] + ["--dump-tensors", str(out)],
                check=True,
                capture_output=True,
            )
            with np.load(out, allow_pickle=False) as archive:
                np.testing.assert_allclose(
                    archive[name], arc.Interpreter(m).run(m.sample()).output
                )
        self.assertFalse(metrics(np.array([1.0]), np.array([np.nan]))["finite"])
        with self.assertRaises(ValueError):
            metrics(np.ones(2), np.ones(3))

    def test_decoder(self):
        from pathlib import Path
        from test_llm import CFG, fixture
        from tempfile import TemporaryDirectory
        from morpharc_llm.compiler import pack, Layout
        from morpharc_llm.native import NativeSession

        for family in ("qwen2", "qwen3"):
            with self.subTest(family=family), TemporaryDirectory() as d:
                root = Path(d)
                fixture(root, CFG | dict(model_type=family))
                dest = root / "bundle"
                pack(root, dest, Layout(precision="fp32", capacity=8), target="cpu")
                m = arc.load(dest)
                x = [1, 7, 4]
                original = arc.Interpreter(m).run(x, True)
                np.testing.assert_allclose(
                    original.output,
                    NativeSession(dest).forward(x),
                    atol=1e-4,
                    rtol=1e-4,
                )
                self.assertEqual(original.tensor("layers.1.context").shape, (3, 24))
                edited = m.replace_op("layers.1.activation", "relu")
                self.assertEqual(arc.compare(m, edited, x).first, "layers.1.activation")
                compiled = edited.compile()
                comparison = arc.compare(edited, compiled, x)
                self.assertTrue(comparison.passed)
                self.assertIn("layers.0.scores", comparison.missing)
                self.assertEqual(len(comparison.missing), 4 * m.m.layers)
                self.assertIn("@arc_ffn_relu", compiled.dump("mlir"))
                self.assertTrue(compiled.dump("asm"))
                self.assertNotIn("relu", m.dump())
                with self.assertRaises(ValueError):
                    m.replace_op("layers.0.context", "relu")
                with self.assertRaises(ValueError):
                    arc.Interpreter(m).run([-1])
                with self.assertRaises(ValueError):
                    m.edit({"attributes": {"theta": 0}})
                self.assertTrue(arc.compare(edited, compiled, x).passed)
