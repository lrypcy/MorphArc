"""Round trips and failure atomicity for independently compiled decoder ranks."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

import morpharc as arc
from morpharc_llm.checkpoint import Checkpoint
from morpharc_llm.compiler import digest, read_plan
from test_llm import CFG, fixture


def mutate(path, edit):
    data = json.loads(path.read_text())
    edit(data)
    path.write_text(json.dumps(data))


class PartitionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def source(self, family="qwen2", tied=False):
        src = self.root / family
        src.mkdir()
        fixture(src, CFG | dict(model_type=family, tie_word_embeddings=tied))
        return src

    def test_branch_and_skip(self):
        from morpharc_compiler.vm import VirtualMachine

        graph = arc.Graph(
            dict(
                inputs={"x": [3, 5], "b": [1, 5]},
                nodes=[
                    ["first", "relu", "x"],
                    ["skip", "add", "x", "b"],
                    ["square", "mul", "first", "first"],
                    ["sum", "add", "square", "skip"],
                    ["result", "add", "sum", "first"],
                ],
                output="result",
            )
        )
        data = dict(x=np.arange(-7, 8, dtype="f").reshape(3, 5), b=np.ones((1, 5), "f"))
        plan = arc.partition(graph, self.root / "plan", cuts=[2, 3])
        parts = [arc.compile_part(graph, plan, i, self.root / str(i)) for i in range(3)]
        first = arc.run_part(parts[0], data)
        self.assertEqual(set(first), {"first", "skip"})
        second = arc.run_part(parts[1], first)
        with self.assertRaisesRegex(ValueError, "missing named"):
            arc.run_part(parts[2], second)
        expected = graph.reference(data)
        np.testing.assert_array_equal(
            arc.run_part(parts[2], first | second)["result"], expected
        )
        linked = arc.link(parts[::-1], self.root / "linked")
        result, _ = VirtualMachine((linked / "program.marc").read_bytes()).run(data)
        np.testing.assert_array_equal(result, expected)
        with self.assertRaisesRegex(ValueError, "incompatible matrix ranks"):
            arc.link(parts[1:], self.root / "incomplete")
        (parts[0] / "result-1.marc").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "bytecode"):
            arc.link(parts, self.root / "bad")

    def test_matrix_cuts(self):
        graph = arc.Graph(
            dict(
                inputs={"x": [2, 2]},
                nodes=[["a", "relu", "x"], ["b", "relu", "a"]],
                output="b",
            )
        )
        for cuts in [[0], [1, 1], [-1], [2]]:
            with self.assertRaises(ValueError):
                arc.partition(graph, self.root / "invalid", cuts=cuts)
        plan = arc.partition(graph, self.root / "plan", pp=2)
        self.assertEqual(json.loads((plan / "plan.json").read_text())["cuts"], [1])

    def test_round_trip(self):
        for family, tied, precision in [
            ("qwen2", True, "fp16"),
            ("qwen3", False, "fp32"),
        ]:
            src = self.source(family, tied)
            tp = arc.reshard(src, src / "tp", tp=2, precision=precision, capacity=8)
            pp = arc.reshard(tp, src / "pp", cuts=[1])
            hybrid = arc.reshard(pp, src / "hybrid", tp=2, cuts=[2])
            spec, m, l = read_plan(hybrid)
            self.assertEqual(l.world, 4)
            self.assertEqual(len(spec["links"]), 4 * (2 * m.layers + 2))
            self.assertEqual(
                sum(p["kv_bytes"] for p in spec["programs"]),
                2 * m.layers * m.kv * m.dim * l.capacity * (2 if tied else 4),
            )
            merged = arc.merge(hybrid, src / "merged")
            a, b = Checkpoint(src), Checkpoint(merged)
            self.assertEqual(set(a.entries), set(b.entries))
            for key in b.entries:
                np.testing.assert_array_equal(
                    a.read(key).astype("f2" if tied else "f4"), b.read(key)
                )

    def test_independent_link(self):
        src = self.source()
        plan = arc.partition(src, self.root / "plan", cuts=[1])
        a, b = [arc.compile_part(src, plan, i, self.root / str(i)) for i in range(2)]
        for parts in [[a], [a, a]]:
            with self.assertRaises(ValueError):
                arc.link(parts, self.root / "failed")
            self.assertFalse((self.root / "failed").exists())
        linked = arc.link([b, a], self.root / "linked")
        spec, _, _ = read_plan(linked)
        self.assertEqual([p["layers"] for p in spec["programs"]], [[0], [1, 2]])
        self.assertEqual(spec["links"][0]["elements"], 24)
        mutate(linked / "manifest.json", lambda s: s["links"].clear())
        with self.assertRaisesRegex(ValueError, "communication"):
            read_plan(linked)
        mutate(b / "part.json", lambda s: s["contract"].update(source="different"))
        with self.assertRaisesRegex(ValueError, "mixed source"):
            arc.link([a, b], self.root / "failed")
        mutate(a / "part.json", lambda s: s["program"]["ops"].pop())
        with self.assertRaisesRegex(ValueError, "altered"):
            arc.link([a, b], self.root / "failed")

    def test_reject_bad_plan_and_stale_source(self):
        src = self.source()
        for opts in (
            dict(cuts=[1, 1]),
            dict(cuts=[3]),
            dict(precision="int4"),
            dict(tp=3),
        ):
            with self.assertRaises(ValueError):
                arc.partition(src, self.root / "bad", **opts)
        plan = arc.partition(src, self.root / "plan", pp=2)
        mutate(plan / "plan.json", lambda s: s["ports"][0][5][-1].__setitem__(2, 9))
        with self.assertRaisesRegex(ValueError, "communication"):
            arc.compile_part(src, plan, 0, self.root / "zero")
        (src / "tokenizer.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "source"):
            arc.compile_part(src, plan, 0, self.root / "zero")

    def test_space_failure(self):
        from unittest.mock import patch

        src = self.source()
        deployment = arc.reshard(src, self.root / "packed", tp=2)
        with patch("morpharc_llm.partition.shutil.disk_usage") as usage:
            usage.return_value.free = 1
            with self.assertRaisesRegex(OSError, "insufficient disk space"):
                arc.merge(deployment, self.root / "merged")
        self.assertFalse((self.root / "merged").exists())

    def test_integrity_and_replicas(self):
        src = self.source()
        tp = arc.reshard(src, self.root / "tp", tp=2)
        name = "rank-1.safetensors"
        path, offset, *_ = Checkpoint(tp, filename=name).entries["0.norm1"]
        with path.open("r+b") as f:
            f.seek(offset)
            value = f.read(1)[0]
            f.seek(offset)
            f.write(bytes([value ^ 1]))
        with self.assertRaisesRegex(ValueError, "integrity"):
            arc.merge(tp, self.root / "merged")
        mutate(tp / "manifest.json", lambda s: s["files"].update({name: digest(path)}))
        with self.assertRaisesRegex(ValueError, "conflicting replica"):
            arc.merge(tp, self.root / "merged")
        self.assertFalse((self.root / "merged").exists())

    @unittest.skipUnless(os.getenv("TEST_METAL") == "1", "requires Metal")
    def test_stage_execution(self):
        from morpharc_llm.backend import Session

        for family, prec in [("qwen2", "fp16"), ("qwen3", "fp32")]:
            src = self.source(family, True)
            single = arc.reshard(src, src / "single", capacity=8, precision=prec)
            plan = arc.partition(single, src / "plan", pp=3)
            parts = [arc.compile_part(single, plan, i, src / str(i)) for i in range(3)]
            ids = [1, 2, 3]
            report = arc.visualize(arc.load(single), src / "graph.html", ids=ids)
            self.assertIn('"topology":', report.read_text())
            self.assertIn("Subgraphs", report.read_text())
            value = ids
            for part in parts:
                value = arc.run_part(part, value)
            np.testing.assert_array_equal(value, np.array(Session(single).forward(ids)))
            for bad in (
                np.zeros((2, 23), "f2"),
                np.zeros((3, 24), "f8"),
                np.full((3, 24), np.nan, "f2"),
            ):
                with self.assertRaises(ValueError):
                    arc.run_part(parts[1], bad)
