"""Contract checks that run without Torch or an accelerator."""

import unittest
from pathlib import Path
import tempfile
import numpy as np
from morpharc_debug.parity import read_reference, match, distance, first
from morpharc_debug.metal import Rank, validate_links
from morpharc_llm.ir import Layout
import os
import morpharc as arc


class Parity(unittest.TestCase):
    def test_reference(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reference.npz"
            np.savez(path, version=1, input_ids=[3, 4], logits=np.ones(5))
            self.assertEqual(read_reference(path, [3, 4], 5)["logits"].shape, (5,))
            with self.assertRaises(ValueError):
                read_reference(path, [4, 3], 5)
            with self.assertRaises(ValueError):
                read_reference(path, [3, 4], 4)
            np.savez(path, version=1, input_ids=[3], logits=np.array([np.nan]))
            with self.assertRaises(ValueError):
                read_reference(path, [3], 1)
            np.savez(
                path,
                version=1,
                input_ids=[3],
                logits=np.array([0.0]),
                all_logits=[[1.0]],
            )
            with self.assertRaises(ValueError):
                read_reference(path, [3], 1)

    def test_tp_slices(self):
        x = np.arange(8, dtype="f").reshape(2, 4)
        name = "layers.1.q_proj"
        ref = {name: x, "logits": x[-1], "final_norm": x}
        local = {name: x[:, 2:], "logits.shard": x[-1, 2:], "final_norm": x[-1:]}
        self.assertIsNone(first(match(ref, local, lane=1, tp=2), 0))
        self.assertEqual(first(match(ref, local, lane=0, tp=2), 0), name)
        self.assertEqual(distance(x[-1], x[-1], 2)["kl"], 0)
        with self.assertRaises(ValueError):
            match(ref, {name: x[:1]})

    def test_links(self):
        ranks = []
        for i in range(2):
            rows = [
                dict(
                    name="embedding",
                    op="reduce",
                    inputs=["local"],
                    shape=[1],
                    dtype="float16",
                    layer=None,
                    attrs={},
                )
            ]
            ranks.append(
                Rank(
                    i,
                    0,
                    i,
                    rows,
                    {
                        "local": np.array([i], dtype="e"),
                        "embedding": np.ones(1, dtype="e"),
                    },
                )
            )
        layout = Layout(tp=2)
        validate_links(ranks, layout)
        with self.assertRaises(ValueError):
            validate_links(ranks[:1], layout)
        ranks[1].tensors["local"][:] = 0
        with self.assertRaisesRegex(ValueError, "invalid sum"):
            validate_links(ranks, layout)
        ranks[1].rows[0]["op"] = "gather"
        with self.assertRaisesRegex(ValueError, "order"):
            validate_links(ranks, layout)

    def test_pipeline(self):
        ranks = [
            Rank(i, i, 0, [dict(op=name, attrs=dict(peer=1 - i))], {name: np.ones(2)})
            for i, name in enumerate(("send", "recv"))
        ]
        validate_links(ranks, Layout(pp=2))
        ranks[1].tensors["recv"][0] = 4
        with self.assertRaises(ValueError):
            validate_links(ranks, Layout(pp=2))

    def test_external_cpu(self):
        from test_llm import fixture, CFG
        from morpharc_llm.compiler import pack

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fixture(d, CFG | dict(model_type="qwen2"))
            pack(d, d / "bundle", Layout(precision="fp32", capacity=8), target="cpu")
            m = arc.load(d / "bundle")
            ids = [3, 4]
            y = arc.Interpreter(m).run(ids, True)
            path = d / "ref.npz"
            np.savez(
                path,
                version=1,
                input_ids=ids,
                logits=y.output,
                embedding=y.tensor("embedding") + 1,
            )
            report = arc.parity(m, ids, reference=path)
            self.assertTrue(report.passed)
            self.assertEqual(report.summary["first_difference"], "embedding")
            self.assertFalse(
                arc.parity(m, ids, reference=path, strict_nodes=True).passed
            )
            self.assertIn(
                "Framework parity", report.visualize(d / "index.html").read_text()
            )
            with self.assertRaises(ValueError):
                arc.parity(m, ids, reference=path, limit=float("nan"))

    @unittest.skipUnless(os.getenv("TEST_METAL") == "1", "Metal required")
    def test_device_capture(self):
        from test_llm import fixture, CFG
        from morpharc_llm.compiler import pack
        from morpharc_llm.reference import Reference

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            fixture(d, CFG | dict(model_type="qwen3", head_dim=8))
            pack(d, d / "bundle", Layout(precision="fp32", capacity=8))
            m = arc.load(d / "bundle")
            ids = [3, 4]
            ref = Reference(d)
            path = d / "ref.npz"
            y = np.stack([ref.forward(ids[:n]) for n in (1, 2)])
            np.savez(path, version=1, input_ids=ids, logits=y[-1], all_logits=y)
            report = arc.parity(m, ids, reference=path)
            self.assertTrue(report.passed)
            self.assertEqual(len(report.summary["positions"]), 2)
            self.assertIn(
                "layers.1.q_norm", [step.node.name for step in report.trace.steps()]
            )
            self.assertNotIn("layers.1.scores", report.values)

    def test_fp16_terminal_output(self):
        import io
        from contextlib import redirect_stdout
        from types import SimpleNamespace
        from morpharc_debug.cli import print_output

        out = io.StringIO()
        with np.errstate(all="raise"), redirect_stdout(out):
            print_output(
                SimpleNamespace(output=np.array([15.5, -19.0], np.float16)), True
            )
        self.assertIn("15.5", out.getvalue())
        self.assertNotIn("nan", out.getvalue())
