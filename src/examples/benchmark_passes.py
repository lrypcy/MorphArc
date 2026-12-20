"""Time the default pass pipeline, including snapshots, on live unary chains."""

from statistics import median
from time import perf_counter_ns
from morpharc import Graph
from morpharc_compiler import Pipeline


def benchmark(n):
    graph = Graph(
        dict(
            inputs={"x": [1, 16]},
            nodes=[[str(i), "relu", str(i - 1) if i else "x"] for i in range(n)],
            output=str(n - 1),
        )
    )
    samples = []
    for _ in range(6):
        start = perf_counter_ns()
        pipeline = Pipeline()
        optimized = pipeline.run(graph)
        samples.append((perf_counter_ns() - start) / 1e6)
        assert len(pipeline.history) == 3 and optimized.nodes == graph.nodes
    return median(samples[1:])


if __name__ == "__main__":
    for size in (100, 1000, 10000):
        print(f"{size:6d} nodes   {benchmark(size):9.3f} ms")
