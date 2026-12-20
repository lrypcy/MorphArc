"""Static matrix graph compiler and runtime."""

import argparse, ctypes, json, math, os, platform, statistics, subprocess, tempfile, time
from pathlib import Path
from functools import cache
from importlib.util import module_from_spec, spec_from_file_location
from concurrent.futures import ThreadPoolExecutor
import numpy as np

SOURCE_DIR = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("MORPH_BUILD", SOURCE_DIR.parent / "build")).resolve()
OPS = (
    "matmul",
    "add",
    "relu",
    "silu",
    "mul",
    "softmax",
    "add_relu",
    "add_silu",
    "silu_mul",
)
LIMIT = 2**28


@cache
def native_core():
    """Load the CMake-built stable ABI module from the selected build tree."""
    path = BUILD / "_morpharc_core.so"
    if not path.is_file():
        raise ImportError(
            f"Missing {path}. Configure and build MorphArc with CMake first."
        )
    spec = spec_from_file_location("_morpharc_core", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Graph:
    def __init__(self, spec):
        self.inputs = spec["inputs"]
        self.output = spec["output"]
        self._apply(
            native_core().graph(
                self.inputs,
                spec["nodes"],
                self.output,
                spec.get("planner", "best-fit"),
                (),
            )
        )

    def _apply(self, result):
        self.nodes, self.shapes, self.offset, self.total, mode, history = result
        self.coalesce = bool(mode)
        return history

    def _args(self):
        return (
            self.inputs,
            self.nodes,
            self.output,
            "coalesce-v1" if self.coalesce else "best-fit",
        )

    def size(self, x):
        return math.prod(self.shapes[x])

    def schema(self):
        spec = dict(inputs=self.inputs, nodes=self.nodes, output=self.output)
        if self.coalesce:
            spec["planner"] = "coalesce-v1"
        return spec

    def plan(self, coalesce=False):
        mode = "coalesce-v1" if coalesce else "best-fit"
        self._apply(native_core().graph(self.inputs, self.nodes, self.output, mode, ()))

    def reference(self, inputs):
        env = dict(inputs)

        def softmax(a):
            z = np.exp(a - a.max(axis=1, keepdims=True))
            return z / z.sum(axis=1, keepdims=True)

        funcs = (
            np.matmul,
            np.add,
            lambda a: np.maximum(a, 0),
            lambda a: a / (1 + np.exp(-a)),
            np.multiply,
            softmax,
            lambda a, b: np.maximum(a + b, 0),
            lambda a, b: (a + b) / (1 + np.exp(-(a + b))),
            lambda a, b: (a / (1 + np.exp(-a))) * b,
        )
        for x, op, *args in self.nodes:
            env[x] = funcs[OPS.index(op)](*(env[a] for a in args))
        return env[self.output]

    def mlir(self):
        return native_core().codegen(*self._args())

    def compile(self):
        path = Path(tempfile.mkdtemp(dir=BUILD))
        (path / "graph.mlir").write_text(self.mlir())
        spec = json.dumps(self.schema())
        # Embed the exact arena layout contract in the deployed library.
        (path / "schema.cpp").write_text(
            'extern "C" const char *morph_graph() { return ' + json.dumps(spec) + "; }"
        )
        commands = [
            [
                "mlir-opt",
                "graph.mlir",
                "--canonicalize",
                "--cse",
                "--convert-arith-to-llvm",
                "--convert-func-to-llvm",
                "--reconcile-unrealized-casts",
                "-o",
                "lowered.mlir",
            ],
            ["mlir-translate", "--mlir-to-llvmir", "lowered.mlir", "-o", "graph.ll"],
            [
                "clang++",
                "-O3",
                "-shared",
                "-fPIC",
                "graph.ll",
                "schema.cpp",
                str(BUILD / "libmorph.a"),
                "-o",
                "model.so",
            ],
        ]
        if platform.system() == "Darwin":
            commands[-1] += [
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-isysroot",
                subprocess.check_output(
                    ["xcrun", "--show-sdk-path"], text=True
                ).strip(),
            ]
        for cmd in commands:
            subprocess.run(cmd, cwd=path, check=True)
        return Runtime(self, path)

    def simulate(self, gflops, gbps, launch_us):
        if (
            not all(math.isfinite(v) and v > 0 for v in [gflops, gbps])
            or not math.isfinite(launch_us)
            or launch_us < 0
        ):
            raise ValueError("invalid hardware parameters")
        clock = 0
        for out, op, *args in self.nodes:
            work = (
                self.size(out)
                * dict(
                    matmul=2 * self.shapes[args[0]][1],
                    add=1,
                    mul=1,
                    relu=1,
                    silu=4,
                    softmax=5,
                    add_relu=2,
                    add_silu=5,
                    silu_mul=5,
                )[op]
            )
            traffic = 4 * (self.size(out) + sum(map(self.size, args)))
            bound = max(work / gflops, traffic / gbps) / 1000
            yield dict(
                node=out, start_us=clock, ideal_us=bound, estimated_us=bound + launch_us
            )
            clock += bound + launch_us


class Runtime:
    def __init__(self, graph, path):
        self.graph, self.path = graph, path
        lib = ctypes.CDLL(str(path / "model.so"))
        lib.morph_graph.restype = ctypes.c_char_p
        embedded = json.loads(lib.morph_graph())
        if embedded != json.loads(json.dumps(graph.schema())) or list(
            embedded["inputs"]
        ) != list(graph.inputs):
            raise ValueError("compiled graph does not match")
        self.fn = lib.run
        self.fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
        self.fn.restype = None

    def run(self, inputs, tile=64):
        if (
            type(tile) != int
            or tile not in (0, 1, 16, 32, 64, 128, 256)
            or (tile == 0 and platform.system() != "Darwin")
        ):
            raise ValueError("unsupported tile or backend")
        g = self.graph
        arena = np.empty(g.total, np.float32)
        for name in g.inputs:
            a = inputs[name]
            if a.shape != g.shapes[name] or a.dtype != np.float32:
                raise ValueError(f"expected float32 {name} {g.shapes[name]}")
            off = g.offset[name]
            arena[off : off + a.size] = a.ravel()
        trace = np.zeros(len(g.nodes), np.int64)
        self.fn(arena.ctypes.data, trace.ctypes.data, tile)
        if np.any(trace < 0):
            raise RuntimeError(f"backend failed at nodes {trace.tolist()}")
        off = g.offset[g.output]
        return (
            arena[off : off + g.size(g.output)].reshape(g.shapes[g.output]).copy(),
            trace,
        )

    def submit(self, pool: ThreadPoolExecutor, inputs, tile=64):
        return pool.submit(self.run, inputs, tile)


def measure(fn, repeats):
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = fn()
        samples.append((time.perf_counter_ns() - start) / 1000)
    return result, statistics.median(samples)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--metal", action="store_true")
    p.add_argument("--repeat", type=int, default=21)
    p.add_argument(
        "--hardware", nargs=3, type=float, metavar=("GFLOPS", "GBPS", "LAUNCH_US")
    )
    p.add_argument("--inputs", type=Path)
    p.add_argument("--save", type=Path)
    p.add_argument("--budget-us", type=float)
    opts = p.parse_args()
    if opts.repeat < 1:
        p.error("repeat must be positive")
    g = Graph(json.loads(opts.model.read_text()))
    rng = np.random.default_rng(42)
    data = (
        np.load(opts.inputs, allow_pickle=False)
        if opts.inputs
        else {
            x: rng.standard_normal(g.shapes[x], dtype=np.float32) * 0.1
            for x in g.inputs
        }
    )
    if opts.inputs:
        with data as archive:
            data = {name: archive[name] for name in g.inputs}
    rt = g.compile()
    ref, base = measure(lambda: g.reference(data), opts.repeat)

    if not np.isfinite(ref).all():
        raise ValueError("non-finite tuning reference")

    def prepare(tile, order):
        return lambda: rt.run(data, tile)

    def validate(result):
        np.testing.assert_allclose(result[0], ref, rtol=1e-4, atol=1e-5)

    index, samples = native_core().tune(
        "metal" if opts.metal else "cpu", opts.repeat, prepare, validate
    )
    times = {tile: us for tile, _, us in samples}
    best = samples[index][0]
    out, trace = rt.run(data, best)
    if opts.save:
        np.save(opts.save, out)
    report = dict(
        model=opts.model.name,
        backend="metal" if opts.metal else "cpu",
        arena_bytes=g.total * 4,
        unplanned_bytes=sum(g.size(x) * 4 for x in g.offset),
        numpy_us=base,
        median_us=times,
        best_tile=best,
        max_abs=float(abs(out - ref).max()),
        repeats=opts.repeat,
    )
    if opts.hardware:
        report["simulation"] = list(g.simulate(*opts.hardware))
    events = []
    for (name, op, *_), start, dur in zip(g.nodes, np.cumsum(trace) - trace, trace):
        events.append(
            dict(
                name=name,
                cat=op,
                ph="X",
                ts=float(start) / 1000,
                dur=float(dur) / 1000,
                pid=1,
                tid=1,
            )
        )
    (rt.path / "trace.json").write_text(json.dumps({"traceEvents": events}))
    (rt.path / "report.json").write_text(json.dumps(report, indent=2))
    print(rt.path)
    print(json.dumps(report, ensure_ascii=False))
    if opts.budget_us is not None and times[best] > opts.budget_us:
        raise SystemExit("latency budget exceeded")


def __getattr__(name):
    if name == "experiments":
        import morpharc_experiments

        return morpharc_experiments
    if name in {"partition", "compile_part", "link", "reshard", "merge", "run_part"}:
        from morpharc_compiler import partition

        return getattr(partition, name)
    if name in {
        "load",
        "Model",
        "Interpreter",
        "Compiler",
        "compare",
        "visualize",
        "trace_metal",
        "parity",
    }:
        import morpharc_debug

        return getattr(morpharc_debug, name)
    raise AttributeError(name)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in {
        "experiment",
        "exp",
        "partition",
        "link",
        "merge",
        "compile-part",
        "run-part",
        "reshard",
        "asm",
        "inspect",
        "run",
        "opt",
        "compile",
        "edit",
        "diff",
        "compare",
        "visualize",
        "debug",
        "parity",
        "--help",
        "-h",
    }:
        from morpharc_debug.cli import main as debug_main

        debug_main()
    else:
        main()
