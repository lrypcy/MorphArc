import json, os, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from morpharc import Graph


class TestGraph(unittest.TestCase):
    def setUp(self):
        self.spec = dict(
            inputs={"x": [5, 7], "w": [7, 13], "b": [1, 13]},
            nodes=[
                ["y", "matmul", "x", "w"],
                ["z", "add", "y", "b"],
                ["r", "relu", "z"],
                ["dead", "silu", "r"],
                ["branch", "mul", "r", "y"],
                ["out", "softmax", "branch"],
            ],
            output="out",
        )

    def test_invalid(self):
        for node in (
            ["y", "relu", "x"],
            ["new", "add", "b", "x"],
            ["new", "mul", "x", "w"],
            ["new", "matmul", "x", "b"],
            ["new", "relu", "future"],
            ["new", "bad", "x"],
        ):
            with self.subTest(node=node), self.assertRaises(ValueError):
                Graph(dict(self.spec, nodes=self.spec["nodes"] + [node]))
        for n in [0, -1, True, 2**30]:
            with self.assertRaises(ValueError):
                Graph(
                    dict(inputs={"x": [1, n]}, nodes=[["a", "relu", "x"]], output="a")
                )

    def test_planning(self):
        g = Graph(self.spec)
        self.assertNotIn("dead", g.offset)
        self.assertNotEqual(g.offset["r"], g.offset["y"])
        self.assertLess(g.total, sum(g.size(x) for x in g.offset))
        events = list(g.simulate(100, 50, 3))
        self.assertAlmostEqual(
            events[0]["ideal_us"],
            max(2 * 5 * 7 * 13 / 100, 4 * (35 + 91 + 65) / 50) / 1000,
        )
        self.assertEqual(events[1]["start_us"], events[0]["estimated_us"])
        with self.assertRaises(ValueError):
            list(g.simulate(0, 0, 0))

    def check_graph(self, spec):
        g = Graph(spec)
        rt = g.compile()
        self.assertTrue((rt.path / "graph.ll").exists())
        rng = np.random.default_rng(11)
        tiles = [1, 16, 32, 64, 128, 256]
        if os.getenv("TEST_METAL") == "1":
            tiles.append(0)
        with ThreadPoolExecutor(max_workers=3) as pool:
            work = []
            for tile in tiles:
                data = {
                    x: rng.normal(size=g.shapes[x][::-1]).astype("f").T * 0.2
                    for x in g.inputs
                }
                work.append((rt.submit(pool, data, tile), g.reference(data)))
            for future, ref in work:
                out, trace = future.result()
                np.testing.assert_allclose(out, ref, atol=1e-5, rtol=1e-4)
                self.assertTrue((trace >= 0).all())
        with self.assertRaises(ValueError):
            rt.run(data, -1)
        with self.assertRaises(ValueError):
            rt.run(dict(data, x=data["x"].astype("d")))
        with self.assertRaises(ValueError):
            rt.run(dict(data, x=data["x"][:1]))

    def test_branch_and_tail(self):
        self.check_graph(self.spec)

    def test_mlp(self):
        self.check_graph(json.loads(Path("src/examples/mlp.json").read_text()))

    def test_register_tail(self):
        self.check_graph(
            dict(
                inputs={"x": [7, 9], "w": [9, 48]},
                nodes=[["a", "matmul", "x", "w"], ["out", "mul", "a", "a"]],
                output="out",
            )
        )

    def test_deployment(self):
        from deploy import load

        g = Graph(self.spec)
        path = g.compile().path
        (path / "report.json").write_text('{"best_tile":16}')
        rt, tile = load(path)
        data = {name: np.ones(shape, np.float32) for name, shape in g.inputs.items()}
        out, _ = rt.run(data, tile)
        np.testing.assert_allclose(out, g.reference(data))
