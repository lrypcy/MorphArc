"""Native debugger builds. Intermediate values come from the executable."""

import ctypes, json, subprocess, tempfile, threading
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from morpharc import BUILD
from morpharc_compiler.loops import LoopExecutable
from morpharc_llm.native import NativeSession, build_code, emit
from .interpreter import Result, Step, tokens
from .graph import Model

Callback = ctypes.CFUNCTYPE(
    None,
    ctypes.c_int64,
    ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_int64,
)


class Compiler:
    def __init__(
        self, print_ir_before_all=False, print_ir_after_all=False, verify_each=True
    ):
        self.before = print_ir_before_all
        self.after = print_ir_after_all
        if not verify_each:
            raise ValueError("verification is mandatory")

    def compile(self, model, target="cpu"):
        if model.metal:
            raise ValueError("Metal bundles are already compiled, use trace_metal")
        if target != "cpu":
            raise ValueError("instrumented builds require CPU")
        optimized, history = self.optimize(model)
        return Compiled(optimized, history)

    def optimize(self, model):
        optimized, history = model.optimize()
        if self.before or self.after:
            prev = model.dump()
            for item in history:
                if self.before:
                    print("Before", item["name"], prev, sep="\n")
                prev = json.dumps(item["ir"], indent=2)
                if self.after:
                    print("After", item["name"], prev, sep="\n")
        return optimized, history


class Compiled:
    def __init__(self, model, history):
        self.model = model
        self.history = history
        self.lock = threading.Lock()
        BUILD.mkdir(parents=True, exist_ok=True)
        if model.decoder:
            self.path = Path(tempfile.mkdtemp(dir=BUILD, prefix="debug-"))
            self.stem = "decoder"
            mlir = emit(
                model.m,
                model.layout,
                model.program,
                model.offsets,
                relu_layers=model.relu,
            )
            build_code(self.path, mlir, debug=True)
            self.exe = NativeSession.__new__(NativeSession)
            self.exe.weights = model.weights
            self.exe.bind(self.path, model.m, model.layout, model.program.kv_bytes)
            self.exe.library.arc_observe.argtypes = [Callback]
            self.exe.library.arc_observe.restype = None
        else:
            self.exe = LoopExecutable(model.graph, capture=True)
            self.path = self.exe.path
            self.stem = "loops"
        (self.path / "passes.json").write_text(json.dumps(history, indent=2))

    def dump(self, stage="mlir"):
        if stage == "asm":
            return subprocess.check_output(
                ["clang", "-O3", "-S", str(self.path / (self.stem + ".ll")), "-o", "-"],
                text=True,
            )
        files = {
            "mlir": self.stem + ".mlir",
            "llvm": self.stem + ".ll",
            "lowered": "lowered.mlir" if self.model.decoder else "llvm.mlir",
            "passes": "passes.json",
        }
        if stage in files:
            return (self.path / files[stage]).read_text()
        if stage == "kernel":
            return self.dump("mlir")
        if stage == "runtime":
            return self.dump("distributed" if self.model.decoder else "tensor")
        return self.model.dump(stage)

    def _decode(self, ids, values, capture):
        ids = tokens(self.model, ids)
        pieces = {}
        errors = []

        @Callback
        def record(layer, label, ptr, count):
            try:
                name = label.decode()
                if layer >= 0:
                    name = f"layers.{layer}.{name}"
                pieces.setdefault(name, []).append(
                    np.ctypeslib.as_array(ptr, shape=(count,)).copy()
                )
            except Exception as e:
                errors.append(e)

        with self.lock:
            self.exe.reset()
            observe = self.exe.library.arc_observe
            if capture:
                observe(record)
            try:
                out = self.exe.forward(ids.tolist())
            finally:
                observe(Callback())
        if errors:
            raise errors[0]
        if capture:
            values["input_ids"] = ids
            for name, rows in pieces.items():
                values[name] = np.stack(rows)
            values["logits"] = out
            fused = {"scores", "probabilities", "o_proj", "down_proj"}
            for node in self.model.nodes(len(ids)):
                if node.name.split(".")[-1] not in fused and (
                    node.name not in values or values[node.name].shape != node.shape
                ):
                    raise RuntimeError(f"invalid native observation for {node.name}")
        return out

    def run(self, inputs, capture_intermediates=False, trace=False):
        values = {}
        capture = capture_intermediates or trace
        start = perf_counter_ns()
        if self.model.decoder:
            out = self._decode(inputs, values, capture)
        else:
            if capture:
                values.update(inputs)
            out = self.exe.run(inputs, snapshots=values if capture else None)
        elapsed = (perf_counter_ns() - start) / 1e6
        rows = []
        if trace:
            for node in self.model.nodes(len(inputs)):
                if node.name in values:
                    rows.append(Step(node, values[node.name], None).trace())
        return Result(out, values if capture_intermediates else {}, rows, elapsed)
