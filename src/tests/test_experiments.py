import json
from pathlib import Path
import tempfile
import unittest

import morpharc as arc


class Experiments(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.source = self.root / "model.json"
        self.source.write_text(
            json.dumps(
                dict(inputs={"x": [2, 3]}, nodes=[["y", "relu", "x"]], output="y")
            )
        )
        self.base = self.root / "base.json"
        self.base.write_text(
            json.dumps(
                dict(
                    version=1,
                    name="tiny",
                    kind="matrix",
                    source="model.json",
                    bench=dict(repeat=2),
                    variants=dict(short=dict(bench=dict(repeat=1))),
                )
            )
        )
        self.child = self.root / "child" / "experiment.json"
        self.child.parent.mkdir()
        self.child.write_text(
            json.dumps(dict(extends="../base.json", bench=dict(warmup=2)))
        )
        self.runs = self.root / "runs"

    def test_resolution(self):
        p = arc.experiments.resolve(
            self.child, variant="short", overrides=["bench.warmup=0"]
        )
        self.assertEqual(p.config["source"], str(self.source))
        self.assertEqual(p.config["bench"], dict(warmup=0, repeat=1))
        self.assertEqual(p.origins["bench.warmup"], "override")
        self.assertEqual(p.origins["bench.repeat"], f"{self.base}#short")
        self.assertEqual(arc.experiments.variants(self.child), ["short"])

    def test_invalid(self):
        for value in [
            "bench.repeat=0",
            "bench.warmup=true",
            "bench.repat=1",
            "layout.tp=2",
            "matrix.seed=-1",
            "matrix.passes=[1]",
            "target=unknown",
            "graph=1",
            "bad",
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                arc.experiments.resolve(self.child, overrides=[value])
        with self.assertRaisesRegex(ValueError, "unknown variant"):
            arc.experiments.resolve(self.child, variant="missing")
        self.base.write_text('{"name":"first","name":"last"}')
        with self.assertRaisesRegex(ValueError, "duplicate key"):
            arc.experiments.resolve(self.child)
        self.base.write_text('{"extends":"child/experiment.json"}')
        with self.assertRaisesRegex(ValueError, "cycle"):
            arc.experiments.resolve(self.child)
        self.assertFalse(self.runs.exists())

    def test_replay_and_diff(self):
        exp = arc.experiments
        one = exp.run(self.child, root=self.runs)
        two = exp.run(self.child, variant="short", root=self.runs)
        change = exp.compare(one.name, two.name, root=self.runs)
        self.assertTrue(change["outputs_match"])
        self.assertEqual(change["settings"], {"bench.repeat": [2, 1]})
        self.assertIn("median_us", change["metrics"])
        self.assertTrue((one / "graph.html").exists())
        self.child.write_text("{}")
        again = exp.replay(two.name, root=self.runs)
        self.assertNotEqual(two, again)
        self.assertEqual(exp.history(self.runs)[0]["variant"], "short")
        self.assertEqual(
            (two / "resolved.json").read_bytes(), (again / "resolved.json").read_bytes()
        )
        self.assertEqual(exp.history(self.runs)[0]["replay_of"], two.name)
        self.source.write_text(self.source.read_text() + "\n")
        with self.assertRaisesRegex(RuntimeError, "fingerprint changed"):
            exp.replay(one, root=self.runs)
        self.assertEqual(exp.history(self.runs)[0]["state"], "failed")
        self.assertEqual(len(exp.history(self.runs)), 4)

    def test_frozen_config(self):
        folder = arc.experiments.run(self.base, root=self.runs)
        frozen = folder / "resolved.json"
        c = json.loads(frozen.read_text())
        c["matrix"]["seed"] += 1
        frozen.write_text(json.dumps(c))
        with self.assertRaisesRegex(ValueError, "configuration changed"):
            arc.experiments.replay(folder, root=self.runs)

    def test_decoder(self):
        from test_llm import fixture, CFG

        src = self.root / "checkpoint"
        src.mkdir()
        fixture(src, CFG | dict(model_type="qwen3"))
        c = dict(
            version=1,
            name="tiny",
            kind="decoder",
            target="cpu",
            source="checkpoint",
            decoder=dict(ids=[1, 2], tokens=3),
            bench=dict(warmup=0, repeat=2),
        )
        self.base.write_text(json.dumps(c))
        exp = arc.experiments
        self.assertEqual(exp.resolve(self.base).execution["action"], "compile")
        for bad in [
            "layout.tp=2",
            "decoder.ids=[]",
            "decoder.ids=[true]",
            "decoder.tokens=16",
            "parity.reference=missing.npz",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                exp.resolve(self.base, overrides=[bad])
        folder = exp.run(self.base, root=self.runs)
        r = exp.history(self.runs)[0]
        self.assertEqual(r["state"], "passed")
        self.assertEqual(len(r["metrics"]["samples_ms"]), 2)
        self.assertTrue((folder / "deployment.json").is_file())
        self.assertFalse(list(folder.glob("*/weights.bin")))

    def test_cli_export(self):
        import subprocess, sys

        out = self.root / "config.json"
        cmd = [
            sys.executable,
            "-m",
            "morpharc_debug.cli",
            "exp",
            "show",
            "mlp",
            "-v",
            "parallel",
            "--set",
            "bench.repeat=7",
            "--out",
            str(out),
        ]
        subprocess.run(cmd, cwd=self.root, check=True, capture_output=True)
        recipe = arc.experiments.resolve(out)
        self.assertEqual(recipe.config["matrix"]["workers"], 2)
        self.assertEqual(recipe.config["bench"]["repeat"], 7)
        self.assertNotEqual(
            subprocess.run(cmd, cwd=self.root, capture_output=True).returncode, 0
        )
