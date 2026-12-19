"""Lower matrix SSA directly to MLIR loops over a single caller-owned arena."""

from dataclasses import dataclass
import ctypes, platform, subprocess, tempfile
from pathlib import Path
import numpy as np
from morpharc import BUILD
from .vm import validate_inputs


@dataclass(frozen=True)
class Schedule:
    columns: int = 32
    order: str = "ikj"

    def __post_init__(self):
        if (
            type(self.columns) != int
            or not 1 <= self.columns <= 4096
            or self.order not in ("ijk", "ikj")
        ):
            raise ValueError("invalid schedule")


class Emitter:
    def __init__(self, graph, schedule, *, capture=False):
        self.g = graph
        self.schedule = schedule
        self.total = graph.total
        self.snapshots = {}
        if capture:
            for name, *_ in graph.nodes:
                self.snapshots[name] = self.total
                self.total += graph.size(name)
            if self.total > 2**28:
                raise MemoryError("debug arena exceeds 1 GiB")
        self.mem = f"memref<{self.total}xf32>"
        self.lines = []
        self.constants = {}
        self.seq = 0

    def fresh(self):
        self.seq += 1
        return f"%v{self.seq}"

    def constant(self, x):
        if x not in self.constants:
            self.constants[x] = self.fresh()
        return self.constants[x]

    def emit(self, text):
        v = self.fresh()
        self.lines.append(f"{v} = {text}")
        return v

    def loop(self, end, start=None, step=1):
        i = self.fresh()
        stop = self.constant(end) if isinstance(end, int) else end
        self.lines.append(
            f"scf.for {i} = {start or self.constant(0)} to {stop} step {self.constant(step)} {{"
        )
        return i

    def idx(self, op, a, b):
        return self.emit(f"arith.{op} {a}, {b} : index")

    def calc(self, op, a, b):
        return self.emit(f"arith.{op} {a}, {b} : f32")

    def address(self, key, i, j):
        row = self.idx("muli", i, self.constant(self.g.shapes[key][1]))
        return self.idx(
            "addi", self.constant(self.g.offset[key]), self.idx("addi", row, j)
        )

    def load(self, key, i, j):
        return self.emit(f"memref.load %arena[{self.address(key,i,j)}] : {self.mem}")

    def store(self, v, key, i, j):
        self.lines.append(
            f"memref.store {v}, %arena[{self.address(key,i,j)}] : {self.mem}"
        )

    def matmul(self, out, a, b, i, n):
        tile = self.schedule.columns
        base = self.loop(n, step=tile)
        stop = self.idx(
            "minui", self.idx("addi", base, self.constant(tile)), self.constant(n)
        )
        j = self.loop(stop, base)
        self.store("%zero", out, i, j)
        self.lines.append("}")
        indices = {}
        for axis in self.schedule.order[1:]:
            indices[axis] = (
                self.loop(self.g.shapes[a][1]) if axis == "k" else self.loop(stop, base)
            )
        j, k = indices["j"], indices["k"]
        prod = self.calc("mulf", self.load(a, i, k), self.load(b, k, j))
        self.store(self.calc("addf", self.load(out, i, j), prod), out, i, j)
        self.lines.extend(["}"] * 3)

    def softmax(self, out, a, i, n):
        # Two loop-carried scalar reductions followed by normalization.
        hi = self.load(a, i, self.constant(0))
        for mode, init in (("max", hi), ("sum", "%zero")):
            acc, j, res = self.fresh(), self.fresh(), self.fresh()
            self.lines.append(
                f"{res} = scf.for {j} = {self.constant(0)} to {self.constant(n)} step {self.constant(1)} iter_args({acc} = {init}) -> (f32) {{"
            )
            val = self.load(a, i, j)
            if mode == "max":
                v = self.calc("maximumf", acc, val)
                peak = res
            else:
                delta = self.calc("subf", val, peak)
                exp = self.emit(f"math.exp {delta} : f32")
                self.store(exp, out, i, j)
                v = self.calc("addf", acc, exp)
            self.lines.extend([f"scf.yield {v} : f32", "}"])
        j = self.loop(n)
        self.store(self.calc("divf", self.load(out, i, j), res), out, i, j)
        self.lines.append("}")

    def elementwise(self, out, op, a, b, i, n):
        j = self.loop(n)
        x = self.load(a, i, j)
        if op.startswith("add"):
            row = self.constant(0) if self.g.shapes[b][0] == 1 else i
            x = self.calc("addf", x, self.load(b, row, j))
        if "relu" in op:
            x = self.calc("maximumf", x, "%zero")
        if "silu" in op:
            neg = self.emit(f"arith.negf {x} : f32")
            exp = self.emit(f"math.exp {neg} : f32")
            x = self.calc("divf", x, self.calc("addf", "%one", exp))
        if op.endswith("mul"):
            x = self.calc("mulf", x, self.load(b, i, j))
        self.store(x, out, i, j)
        self.lines.append("}")

    def build(self):
        for out, op, a, *rest in self.g.nodes:
            m, n = self.g.shapes[out]
            i = self.loop(m)
            if op == "matmul":
                self.matmul(out, a, rest[0], i, n)
            elif op == "softmax":
                self.softmax(out, a, i, n)
            else:
                self.elementwise(out, op, a, rest[0] if rest else None, i, n)
            self.lines.append("}")
            if out in self.snapshots:
                j = self.loop(m * n)
                src = self.idx("addi", self.constant(self.g.offset[out]), j)
                dest = self.idx("addi", self.constant(self.snapshots[out]), j)
                val = self.emit(f"memref.load %arena[{src}] : {self.mem}")
                self.lines.extend(
                    [f"memref.store {val}, %arena[{dest}] : {self.mem}", "}"]
                )
        return "\n".join(
            [
                "module {",
                f"func.func @compute(%arena: {self.mem}) {{",
                "%zero = arith.constant 0.0 : f32",
                "%one = arith.constant 1.0 : f32",
                *(
                    f"{v} = arith.constant {k} : index"
                    for k, v in self.constants.items()
                ),
                *self.lines,
                "return",
                "}",
                "}",
            ]
        )


class LoopExecutable:
    def __init__(self, graph, schedule=Schedule(), root=BUILD, *, capture=False):
        self.graph = graph
        self.schedule = schedule
        Path(root).mkdir(exist_ok=True, parents=True)
        self.path = Path(tempfile.mkdtemp(dir=root)).resolve()
        self.emitter = Emitter(graph, schedule, capture=capture)
        (self.path / "loops.mlir").write_text(self.emitter.build())
        commands = [
            [
                "mlir-opt",
                "loops.mlir",
                "--canonicalize",
                "--cse",
                "--loop-invariant-code-motion",
                "--convert-scf-to-cf",
                "--convert-math-to-llvm",
                "--finalize-memref-to-llvm",
                "--convert-func-to-llvm=use-bare-ptr-memref-call-conv",
                "--convert-arith-to-llvm",
                "--convert-cf-to-llvm",
                "--reconcile-unrealized-casts",
                "-o",
                "llvm.mlir",
            ],
            ["mlir-translate", "--mlir-to-llvmir", "llvm.mlir", "-o", "loops.ll"],
            ["clang", "-O3", "-shared", "-fPIC", "loops.ll", "-lm", "-o", "loops.so"],
        ]
        if platform.system() == "Darwin":
            commands[-1] += [
                "-isysroot",
                subprocess.check_output(
                    ["xcrun", "--show-sdk-path"], text=True
                ).strip(),
            ]
        for cmd in commands:
            subprocess.run(cmd, cwd=self.path, check=True)
        self.fn = ctypes.CDLL(str(self.path / "loops.so")).compute
        self.fn.argtypes = [ctypes.c_void_p]
        self.fn.restype = None

    def run(self, data, *, snapshots=None):
        g = self.graph
        validate_inputs(g, data)
        arena = np.empty(self.emitter.total, np.float32)
        for name, x in data.items():
            off = g.offset[name]
            arena[off : off + x.size] = x.ravel()
        self.fn(arena.ctypes.data)
        if snapshots is not None:
            for name, base in self.emitter.snapshots.items():
                snapshots[name] = (
                    arena[base : base + g.size(name)].reshape(g.shapes[name]).copy()
                )
        off = g.offset[g.output]
        return arena[off : off + g.size(g.output)].reshape(g.shapes[g.output]).copy()
