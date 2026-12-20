"""Lower matrix SSA directly to MLIR loops over a single caller-owned arena."""

from dataclasses import dataclass
import ctypes, platform, subprocess, tempfile
from pathlib import Path
import numpy as np
from morpharc import BUILD, native_core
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
    """Expose the native loop module and the matching debug arena contract."""

    def __init__(self, graph, schedule, *, capture=False):
        self.text, self.total, self.snapshots = native_core().codegen(
            *graph._args(), schedule.columns, schedule.order, capture
        )

    def build(self):
        return self.text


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
