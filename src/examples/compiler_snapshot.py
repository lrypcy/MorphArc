"""Print deterministic graph and rank fixtures for cross-revision comparisons."""

import random, json
from morpharc import Graph
from morpharc_compiler import Pipeline
from morpharc_compiler.vm import encode
from morpharc_llm.ir import Model, Layout, lower
from morpharc_llm.placement import place


def snapshot():
    rng = random.Random(17)
    for _ in range(500):
        n = rng.randint(1, 80)
        inputs = {"a": [3, 7], "b": [3, 7], "bias": [1, 7]}
        nodes = []
        names = ["a", "b"]
        for i in range(n):
            name = "x" + str(i)
            op = rng.choice(
                [
                    "relu",
                    "silu",
                    "mul",
                    "softmax",
                    "add",
                    "add_relu",
                    "add_silu",
                    "silu_mul",
                ]
            )
            args = [rng.choice(names)]
            if op not in ["relu", "silu", "softmax"]:
                args.append(
                    rng.choice(names + (["bias"] if op.startswith("add") else []))
                )
            nodes.append([name, op, *args])
            names.append(name)
        g = Graph(dict(inputs=inputs, nodes=nodes, output=names[-1]))
        pipeline = Pipeline()
        f = pipeline.run(g)
        snap = [[x["name"], x["ir"], x["bytes_after"]] for x in pipeline.history]
        print(
            json.dumps(
                [g.offset, g.total, f.offset, f.total, snap, f.mlir(), encode(f).hex()],
                sort_keys=True,
            )
        )
    for family in ("qwen2", "qwen3", "llama"):
        for tp in (1, 2, 4):
            for pp in (1, 2, 4):
                for tied in (True, False):
                    for prec in ("fp16", "fp32", "int4"):
                        m = Model(
                            512,
                            1024,
                            8,
                            8,
                            4,
                            1024,
                            8192,
                            10000.0,
                            1e-6,
                            tied,
                            None,
                            family,
                            128 if family == "qwen3" else None,
                        )
                        layout = Layout(tp, pp, 64, prec)
                        ds = [
                            dict(budget_mib=500, bandwidth_gbps=rng.randrange(1, 10))
                            for i in range(layout.world)
                        ]
                        result, cost = place(m, layout, ds)
                        print(
                            json.dumps(
                                [
                                    vars(result),
                                    cost,
                                    [
                                        lower(m, result, i).export()
                                        for i in range(layout.world)
                                    ],
                                ]
                            )
                        )


if __name__ == "__main__":
    snapshot()
