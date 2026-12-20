"""Guarded rewrites, schedule simulation and deployment search."""

from dataclasses import replace
import json
import os
from pathlib import Path
from unittest.mock import patch
import tempfile
import unittest

import numpy as np

import morpharc as arc
from morpharc_compiler.pipeline import Pipeline
from morpharc_compiler.predictor import train
from morpharc_experiments.runner import read_run
from test_llm import CFG, fixture


class Optimization(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hw = arc.hardware.load("src/examples/hardware/illustrative.json")

    def recipe(self):
        fixture(self.root, CFG | dict(model_type="qwen2"))
        path = self.root / "plan.json"
        path.write_text(
            json.dumps(
                dict(
                    version=1,
                    name="tiny",
                    kind="decoder",
                    source=".",
                    decoder=dict(ids=[1, 2], tokens=3),
                    layout=dict(pp=2, cuts=[1]),
                    bench=dict(warmup=1, repeat=2),
                    graph=False,
                )
            )
        )
        return path

    def test_relu(self):
        g = arc.Graph(
            dict(
                inputs={"x": [2, 3]},
                nodes=[["a", "relu", "x"], ["b", "relu", "a"], ["y", "relu", "b"]],
                output="y",
            )
        )
        out = Pipeline().run(g, ["simplify"])
        self.assertEqual(len(out.nodes), 1)
        self.assertEqual(out.output, "y")

    def test_branch_schedule(self):
        nodes = [[f"x{i}", "relu", "x"] for i in range(4)] + [
            [f"y{i}", "silu", f"x{i}"] for i in range(4)
        ]
        last = "y0"
        for i in range(1, 4):
            nodes.append([f"z{i}", "add", last, f"y{i}"])
            last = f"z{i}"
        g = arc.Graph(dict(inputs={"x": [3, 5]}, nodes=nodes, output=last))
        out = Pipeline().run(g, ["schedule"])
        self.assertEqual((g.total, out.total), (75, 60))
        data = {"x": np.arange(-7, 8, dtype="f").reshape(3, 5)}
        np.testing.assert_array_equal(out.reference(data), g.reference(data))

    def test_rhs_fusion(self):
        g = arc.load("src/examples/gated.json").graph
        out = Pipeline().run(g, ["simplify", "fuse_rhs"])
        self.assertEqual([r[1] for r in out.nodes], ["relu", "silu_mul"])
        rng = np.random.default_rng(1)
        data = {k: rng.normal(size=v).astype("f") for k, v in g.inputs.items()}
        np.testing.assert_allclose(g.reference(data), out.reference(data))
        branched = arc.Graph(
            dict(
                inputs={"x": [1, 2]},
                nodes=[
                    ["a", "silu", "x"],
                    ["m", "mul", "x", "a"],
                    ["y", "add", "m", "a"],
                ],
                output="y",
            )
        )
        self.assertEqual(Pipeline().run(branched, ["fuse_rhs"]).nodes, branched.nodes)

    def test_measured_search(self):
        result = arc.optimize(
            "src/examples/experiments/gated.json",
            hardware=self.hw,
            max_workers=1,
            measure=3,
            out=self.root / "measured",
            overrides=["bench.repeat=2"],
        )
        self.assertIn("duplicate", [t["state"] for t in result["trials"]])
        self.assertEqual(result["trials"][0]["state"], "passed")
        self.assertGreater(len(result["ranking"]), 1)
        self.assertEqual(
            arc.experiments.resolve(self.root / "measured/best.json").fingerprint,
            result["trials"][result["selected_index"]]["config_sha256"],
        )
        self.assertEqual(
            result["ranking"][0]["value"], min(x["value"] for x in result["ranking"])
        )

    def test_replay_decision(self):
        for last, expected in [(95, 3), (125, 0)]:
            times = iter([100, 90, last, 100])

            def sample(c, folder):
                np.save(folder / "output.npy", np.ones((2, 2), dtype="f"))
                return dict(median_us=next(times))

            with patch("morpharc_experiments.runner._matrix", side_effect=sample):
                result = arc.optimize(
                    "src/examples/experiments/gated.json",
                    hardware=self.hw,
                    max_workers=1,
                    measure=1,
                    out=self.root / str(last),
                )
            self.assertEqual(result["selected_index"], expected)
            self.assertEqual(
                result["recommended"],
                json.loads((self.root / str(last) / "best.json").read_text()),
            )
            self.assertEqual([t["index"] for t in result["confirmation"]], [3, 0])

    def test_pipeline(self):
        plan = arc.experiments.resolve(self.recipe())
        shared = arc.estimate(plan, hardware=self.hw)
        split = arc.estimate(plan, hardware=replace(self.hw, shared=False))
        self.assertAlmostEqual(
            shared.simulate()["makespan_us"], shared.summary()["total_ms"] * 1000
        )
        self.assertAlmostEqual(
            shared.simulate(3)["makespan_us"], 3 * shared.simulate()["makespan_us"]
        )
        self.assertLess(
            split.simulate(3)["makespan_us"], shared.simulate(3)["makespan_us"]
        )
        self.assertEqual(
            shared.simulate(2)["rank_bytes"][0],
            shared.rank_costs()[0]["weight_bytes"]
            + 2 * shared.rank_costs()[0]["kv_bytes"],
        )
        with self.assertRaises(ValueError):
            shared.simulate(0)

    def test_layouts(self):
        recipe = self.recipe()
        search = arc.optimize(
            recipe, hardware=self.hw, max_ranks=4, requests=2, out=self.root / "search"
        )
        self.assertTrue(
            any(t["layout"]["pp"] == t["layout"]["tp"] == 2 for t in search["trials"])
        )
        self.assertEqual(
            arc.experiments.resolve(self.root / "search/predicted.json").fingerprint,
            search["trials"][search["predicted_order"][0]]["config_sha256"],
        )
        self.assertFalse((self.root / "search/best.json").exists())
        with self.assertRaises(ValueError):
            arc.optimize(recipe, hardware=self.hw, max_rank_mib=0.00001)
        with self.assertRaises(ValueError):
            arc.optimize(
                recipe,
                hardware=self.hw,
                requests=2,
                measure=1,
                out=self.root / "invalid",
            )

    def test_ridge(self):
        x = np.array([[1, 2], [1, 4], [2, 5], [3, 4]], dtype=float)
        y = np.array([3, 5, 7, 1.0])
        center, width, w, b = arc.native_core().fit_residual(
            np.column_stack((x, y)).tolist(), 0.5
        )
        z = (x - x.mean(axis=0)) / x.std(axis=0)
        np.testing.assert_allclose(
            w, np.linalg.solve(z.T @ z + 0.5 * np.eye(2), z.T @ (y - y.mean()))
        )
        self.assertAlmostEqual(b, y.mean())
        with self.assertRaises(ValueError):
            arc.native_core().fit_residual([[1, 1], [2, 2], [float("nan"), 4]], 0.1)

    @unittest.skipUnless(os.getenv("TEST_METAL") == "1", "requires Metal")
    def test_trace_and_deploy(self):
        path = self.recipe()
        result = arc.optimize(
            path,
            hardware=self.hw,
            max_ranks=2,
            measure=1,
            out=self.root / "runs",
            overrides=["trace=true"],
        )
        self.assertEqual(len(result["ranking"]), 2)
        run = self.root / "runs" / result["reference"]
        _, record = read_run(run)
        model = train(self.hw, [run])
        report = arc.estimate(
            arc.experiments.resolve(path), hardware=self.hw, predictor=model
        )
        self.assertAlmostEqual(
            report.summary()["ttft_ms"], record["metrics"]["ttft_ms"]
        )
        self.assertTrue(report.analytical)
        self.assertNotEqual(report.analytical, report.phases)
        with self.assertRaises(ValueError):
            train(self.hw, [run, run])
        with self.assertRaises(ValueError):
            train(self.hw, [run], method="ridge")
        changed = arc.estimate(
            arc.experiments.resolve(path, overrides=["decoder.tokens=2"]),
            hardware=self.hw,
            predictor=model,
        )
        self.assertFalse(changed.summary()["calibrated"])
        (run / "trace.1.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            train(self.hw, [run])
