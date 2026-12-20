"""Check preflight, ranking, baseline protection and persistent sweep evidence."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from morpharc import experiments as exp


class Sweeps(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "runs"

    def test_preflight_and_execute(self):
        plan = exp.sweep("mlp-sweep", root=self.root, dry_run=True)
        self.assertEqual(len(plan["trials"]), 4)
        self.assertFalse(self.root.exists())
        result = exp.sweep(
            "mlp-sweep", root=self.root, overrides=["graph=false", "bench.repeat=1"]
        )
        folder = self.root / "sweeps" / result["id"]
        self.assertEqual(result, json.loads((folder / "sweep.json").read_text()))
        self.assertEqual(len(exp.history(self.root)), 4)
        self.assertEqual(len(result["ranking"]), 4)
        best = exp.resolve(folder / "best.json")
        self.assertEqual(best.fingerprint, result["ranking"][0]["config_sha256"])
        scores = [r["value"] for r in result["ranking"]]
        self.assertEqual(scores, sorted(scores))

    def _spec(self, **changes):
        from morpharc_experiments.config import EXAMPLES

        path = self.root.parent / "custom.json"
        spec = dict(
            version=1,
            recipe=str(EXAMPLES / "mlp.json"),
            grid={"matrix.workers": [1, 2]},
            metric="median_us",
        )
        path.write_text(json.dumps(spec | changes))
        return path

    def test_reject_invalid_grid_before_execution(self):
        for options in [
            dict(grid={"matrix.workers": [1, 1]}),
            dict(grid={"matrix.seed": [1, 2]}),
            dict(grid={"matrix.workers": [1, 0]}),
            dict(grid={"matrix.workers": list(range(1, 130))}),
            dict(grid={}),
            dict(grid={"matrix.passes": []}),
            dict(max_rank_mib=10),
            dict(metric="decode_tokens_s"),
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                exp.sweep(self._spec(**options), root=self.root)
        with self.assertRaisesRegex(ValueError, "conflicts"):
            exp.sweep(self._spec(), root=self.root, overrides=["matrix.workers=2"])
        self.assertFalse(self.root.exists())

    def test_failed_reference_stops(self):
        with patch(
            "morpharc_experiments.runner._matrix",
            side_effect=ValueError("test failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid reference"):
                exp.sweep(self._spec(), root=self.root)
        self.assertEqual(len(exp.history(self.root)), 1)
        report = json.loads(next(self.root.glob("sweeps/*/sweep.json")).read_text())
        self.assertEqual(report["state"], "failed")
        self.assertFalse(list(self.root.glob("sweeps/*/best.json")))

    def test_failed_and_divergent_trials_are_excluded(self):
        import numpy as np

        def fake(c, folder):
            workers = c["matrix"]["workers"]
            if workers == 2:
                raise ValueError("broken target")
            np.save(folder / "output.npy", np.array([workers == 3], dtype="f"))
            return {"median_us": 100 / workers}

        with patch("morpharc_experiments.runner._matrix", side_effect=fake):
            report = exp.sweep(
                self._spec(grid={"matrix.workers": [1, 2, 3, 4]}), root=self.root
            )
        self.assertEqual(
            [t["state"] for t in report["trials"]],
            ["passed", "failed", "rejected", "passed"],
        )
        self.assertEqual([t["value"] for t in report["ranking"]], [25, 100])
        self.assertIn("matrix outputs differ", report["trials"][2]["reason"])

    def test_decoder_budget_and_throughput(self):
        from test_llm import CFG, fixture

        src = self.root.parent / "hf"
        src.mkdir()
        fixture(src, CFG | dict(model_type="qwen2"))
        recipe = src / "decoder.json"
        recipe.write_text(
            json.dumps(
                dict(
                    version=1,
                    kind="decoder",
                    name="budget",
                    source=".",
                    decoder=dict(ids=[1], tokens=3),
                    layout=dict(pp=2),
                )
            )
        )
        path = self._spec(
            recipe=str(recipe),
            grid={"layout.cuts": [[1], [2]]},
            metric="decode_tokens_s",
            max_rank_mib=1,
        )
        plan = exp.sweep(path, root=self.root, dry_run=True)
        self.assertEqual(len(plan["trials"][0]["rank_bytes"]), 2)

        def fake(c, folder):
            return dict(output_ids=[3, 4, 5], decode_tokens_s=c["layout"]["cuts"][0])

        with patch("morpharc_experiments.runner._decoder", side_effect=fake):
            result = exp.sweep(path, root=self.root)
            self.assertEqual(result["ranking"][0]["value"], 2)
        with patch(
            "morpharc_experiments.sweeps._estimate", return_value=[2**20 + 1, 1]
        ):
            plan = exp.sweep(path, root=self.root, dry_run=True)
            self.assertTrue(all(t["state"] == "excluded" for t in plan["trials"]))
            with self.assertRaisesRegex(RuntimeError, "all configurations"):
                exp.sweep(path, root=self.root)
        self.assertEqual(len(exp.history(self.root)), 2)
