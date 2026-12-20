"""Analytical costs, scheduling and calibration integration."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import morpharc as arc
from morpharc_compiler.cost import from_run
from morpharc_experiments.runner import read_run
from test_llm import CFG, fixture


class CostTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.hw = arc.hardware.load("src/examples/hardware/illustrative.json")

    def test_matrix(self):
        g = arc.load("src/examples/mlp.json").graph
        hw = self.hw
        report = arc.estimate(g, hardware=hw)
        legacy = list(g.simulate(hw.fp32_gflops, hw.bandwidth_gbps, hw.launch_us))
        self.assertAlmostEqual(
            report.summary()["latency_us"], sum(n["estimated_us"] for n in legacy)
        )
        node = report.phases["matrix"]["ranks"][0]["nodes"][0]
        self.assertEqual(node["flops"], 2 * 64 * 128 * 256)
        self.assertEqual(node["bytes"], 4 * (64 * 128 + 128 * 256 + 64 * 256))
        self.assertEqual(report.summary()["arena_bytes"], 4 * g.total)
        self.assertEqual(len(report.bottlenecks(2)), 2)
        with self.assertRaises(ValueError):
            arc.estimate(g, hardware=hw, sequence_length=2)

    def test_pipeline_traffic(self):
        fixture(self.root, dict(CFG, model_type="qwen3"))

        def cost(capacity):
            bundle = arc.reshard(
                self.root,
                self.root / str(capacity),
                cuts=[1],
                capacity=capacity,
                precision="fp16",
            )
            return arc.estimate(
                bundle, hardware=self.hw, sequence_length=3, decode_tokens=3, chunk=2
            )

        report = cost(8)
        self.assertEqual(report.export()["details"]["boundaries"], [0, 1, 3])
        first, second, cached, _ = report.rank_costs()
        self.assertEqual(first["kv_traffic_bytes"], 2 * 2 * 12 * (3 + 2 + 3))
        self.assertEqual(second["kv_traffic_bytes"], 2 * first["kv_traffic_bytes"])
        self.assertEqual(cached["kv_traffic_bytes"], 2 * 2 * 12 * (1 + 4.5))
        self.assertEqual(first["transfer_bytes"], 3 * 24 * 2 + 4)
        larger = cost(16).rank_costs()[0]
        self.assertEqual(larger["kv_bytes"], 2 * first["kv_bytes"])
        self.assertEqual(larger["kv_traffic_bytes"], first["kv_traffic_bytes"])
        for options in (
            dict(batch_size=2),
            dict(sequence_length=8, decode_tokens=2),
            dict(chunk=0),
            dict(decode_tokens=True),
        ):
            with self.assertRaises(ValueError):
                arc.estimate(self.root / "8", hardware=self.hw, **options)

    def test_tensor_parallel(self):
        fixture(self.root, dict(CFG, model_type="qwen2"))
        tp = arc.reshard(
            self.root, self.root / "tp", tp=2, precision="fp16", capacity=8
        )
        shared = arc.estimate(tp, hardware=self.hw, sequence_length=3)
        other = arc.estimate(
            tp, hardware=replace(self.hw, shared=False), sequence_length=3
        )
        self.assertLess(other.summary()["ttft_ms"], shared.summary()["ttft_ms"])
        self.assertEqual(
            other.summary()["device_resident_bytes"], shared.summary()["max_rank_bytes"]
        )
        self.assertIsNone(shared.summary()["decode_tokens_s"])
        for rank in shared.phases["prefill"]["ranks"]:
            events = rank["nodes"]
            self.assertEqual(events[-1]["op"], "gather")
            self.assertEqual(events[-1]["transfer_bytes"], 8)
            self.assertEqual(
                [e["transfer_bytes"] for e in events if e["op"] == "reduce"],
                [3 * 24 * 2] * 7,
            )
        chunked = arc.estimate(tp, hardware=self.hw, sequence_length=3, chunk=2)
        self.assertEqual(
            chunked.phases["prefill"]["ranks"][0]["nodes"][-1]["transfer_bytes"],
            8 + 20 * 2,
        )

    def test_calibration(self):
        run = arc.experiments.run("mlp", root=self.root)
        _, record = read_run(run)
        fitted = arc.calibrate(self.hw, [run])
        path = fitted.save(self.root / "fit.json")
        report = from_run(run, path)
        self.assertTrue(report.summary()["calibrated"])
        self.assertAlmostEqual(
            report.summary()["latency_us"], record["metrics"]["median_us"]
        )
        self.assertEqual(report.calibration["runs"], [record["id"]])
        self.assertFalse(
            from_run(run, replace(fitted, launch_us=10)).summary()["calibrated"]
        )
        partial = arc.experiments.sweep(
            "mlp-sweep", hardware=fitted, top_k=1, dry_run=True
        )
        self.assertIn("prediction_warning", partial)
        self.assertTrue(all(t["state"] == "ready" for t in partial["trials"]))
        for runs in ([], [run, run]):
            with self.assertRaises(ValueError):
                arc.calibrate(self.hw, runs)

    def test_plan_before_packing(self):
        import json

        fixture(self.root, dict(CFG, model_type="qwen3"))
        recipe = self.root / "plan.json"
        recipe.write_text(
            json.dumps(
                dict(
                    version=1,
                    kind="decoder",
                    name="tiny",
                    source=".",
                    layout=dict(pp=2, cuts=[1]),
                    decoder=dict(ids=[1, 2], tokens=3, chunk=1),
                )
            )
        )
        plan = arc.experiments.resolve(recipe)
        report = arc.estimate(plan, hardware=self.hw)
        self.assertEqual(report.details["config_sha256"], plan.fingerprint)
        self.assertEqual(report.details["boundaries"], [0, 1, 3])
        self.assertEqual(report.scope["chunk"], 1)
        self.assertFalse((self.root / "manifest.json").exists())
        with self.assertRaises(ValueError):
            arc.estimate(plan, hardware=self.hw, workers=2)

    def test_shortlist_keeps_ties(self):
        sweep = arc.experiments.sweep
        report = sweep("mlp-sweep", hardware=self.hw, top_k=1, root=self.root)
        self.assertEqual(
            [r["state"] for r in report["trials"]],
            ["passed", "pruned", "passed", "pruned"],
        )
        self.assertEqual(len(report["ranking"]), 2)
        self.assertEqual(report["predicted_order"], [0, 2, 1, 3])
        self.assertEqual(len(arc.experiments.history(self.root)), 2)
        with self.assertRaises(ValueError):
            sweep("mlp-sweep", top_k=1, dry_run=True)

    def test_profile_and_report(self):
        for changes in (
            dict(launch_us=-1),
            dict(link_gbps=float("nan")),
            dict(shared=1),
            dict(version=2),
            dict(calibration={"bad": {}}),
        ):
            with self.assertRaises(ValueError):
                replace(self.hw, **changes)
        name = "</script><script>fail()</script>"
        report = arc.estimate(
            "src/examples/mlp.json", hardware=replace(self.hw, name=name)
        )
        output = report.visualize(self.root / "report.html")
        self.assertNotIn(name, output.read_text())
        self.assertNotIn("/*REPORT*/", output.read_text())
        with self.assertRaises(FileExistsError):
            report.visualize(output)
