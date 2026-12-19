"""Single-rank CPU target: specialize decoder schedule and weight offsets in MLIR."""

import ctypes, hashlib, json, os, platform, subprocess, time
from pathlib import Path
import numpy as np
from .compiler import digest, read_plan


def symbol(model, layout):
    fields = vars(model).copy()
    if model.family == "llama":
        for name in ("family", "head_dim", "extra_eos"):
            fields.pop(name)
    key = json.dumps([fields, vars(layout)], sort_keys=True).encode()
    return "step_" + hashlib.sha256(key).hexdigest()[:20]


def emit(m, l, program, offsets, *, relu_layers=()):
    ptr = "!llvm.ptr"
    types = {k: ptr for k in ("x", "w", "cache", "logits")}
    types.update(token="i64", pos="i64", eps="f32", theta="f32")
    params = ", ".join(f"%{k}: {v}" for k, v in types.items())
    declarations = {}
    body = [f"func.func @{symbol(m,l)}({params}) {{"]
    constants = {}

    def call(name, *args):
        operands = []
        signature = []
        for arg in args:
            if isinstance(arg, int):
                if arg not in constants:
                    constants[arg] = f"%c{arg}"
                    body.append(f"%c{arg} = arith.constant {arg} : i64")
                operands.append(constants[arg])
                signature.append("i64")
            else:
                operands.append("%" + arg)
                signature.append(types[arg])
        sig = ", ".join(signature)
        declarations[name] = f"func.func private @arc_{name}({sig})"
        body.append(f"func.call @arc_{name}({', '.join(operands)}) : ({sig}) -> ()")

    h = m.hidden
    for op in program.ops:
        code, i = op["code"], op["layer"]
        if code == "embed":
            call("embed", "x", "w", offsets["embed"], "token", h)
        elif code == "attention":
            call(
                "attention_v2",
                "x",
                "w",
                "cache",
                offsets[f"{i}.norm1"],
                offsets[f"{i}.qkv"],
                offsets[f"{i}.out"],
                offsets.get(f"{i}.bias", 0),
                offsets.get(f"{i}.q_norm", 0),
                offsets.get(f"{i}.k_norm", 0),
                m.q_width,
                i,
                "pos",
                l.capacity,
                h,
                m.kv * m.dim,
                m.dim,
                "eps",
                "theta",
            )
        elif code == "swiglu":
            call(
                "ffn_relu" if i in relu_layers else "ffn",
                "x",
                "w",
                offsets[f"{i}.norm2"],
                offsets[f"{i}.gate_up"],
                offsets[f"{i}.down"],
                h,
                m.ffn,
                "eps",
            )
        elif code == "logits":
            call(
                "head",
                "x",
                "w",
                "logits",
                offsets["norm"],
                offsets[op["weight"]],
                h,
                m.vocab,
                "eps",
            )
        elif code != "residual":
            raise ValueError("unsupported CPU instruction")
    return "\n".join(["module {", *declarations.values(), *body, "return", "}", "}"])


def compile_cpu(folder, model, layout, program, source):
    offsets = {}
    with (folder / "weights.bin").open("wb") as file:
        for key, parts in program.weights.items():
            offsets[key] = file.tell() // 4
            for part in parts:
                source.read(part.source, part).tofile(file)
        if file.tell() != program.weight_bytes:
            raise ValueError("incorrect CPU weight layout")
    build_code(folder, emit(model, layout, program, offsets))


def build_code(folder, mlir, *, debug=False):
    build = Path(
        os.getenv("MORPH_BUILD", Path(__file__).resolve().parents[1] / "build")
    ).resolve()
    (folder / "decoder.mlir").write_text(mlir)
    kernels = (
        [
            "-std=c++20",
            "-DMORPHARC_TRACE",
            str(Path(__file__).resolve().parents[1] / "src/decoder.cpp"),
        ]
        if debug
        else [str(build / "libmorph.a")]
    )
    link = [
        "clang++",
        "-O3",
        "-shared",
        "-fPIC",
        "decoder.ll",
        *kernels,
        "-o",
        "decoder.so",
    ]
    if platform.system() == "Darwin":
        link += [
            "-framework",
            "Accelerate",
            "-isysroot",
            subprocess.check_output(["xcrun", "--show-sdk-path"], text=True).strip(),
        ]
    for command in [
        [
            "mlir-opt",
            "decoder.mlir",
            "--canonicalize",
            "--cse",
            "--convert-arith-to-llvm",
            "--convert-func-to-llvm",
            "--reconcile-unrealized-casts",
            "-o",
            "lowered.mlir",
        ],
        ["mlir-translate", "--mlir-to-llvmir", "lowered.mlir", "-o", "decoder.ll"],
        link,
    ]:
        subprocess.run(command, cwd=folder, check=True)


class NativeSession:
    rank = output_rank = 0
    profile = False

    def __init__(self, folder):
        folder = Path(folder).resolve()
        spec, self.m, self.layout = read_plan(folder)
        m = self.m
        if (
            self.layout.world != 1
            or self.layout.precision != "fp32"
            or spec["target"] != "cpu"
        ):
            raise ValueError("invalid CPU plan")
        for name in ("decoder.so", "weights.bin"):
            if digest(folder / name) != spec["files"][name]:
                raise ValueError("CPU artifact integrity failure")
        prog = spec["programs"][0]
        self.weights = np.memmap(folder / "weights.bin", dtype=np.float32, mode="r")
        if self.weights.nbytes != prog["weight_bytes"]:
            raise ValueError("invalid weights length")
        self.bind(folder, m, self.layout, prog["kv_bytes"])

    def bind(self, folder, m, layout, kv_bytes):
        self.m, self.layout = m, layout
        self.cache = np.empty(kv_bytes // 4, np.float32)
        self.scratch = np.empty(
            2 * m.hidden + max(2 * m.q_width + 2 * m.kv * m.dim, 2 * m.ffn), np.float32
        )
        self.library = ctypes.CDLL(str(folder / "decoder.so"))
        self.step = getattr(self.library, symbol(m, self.layout))
        self.step.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_int64] * 2 + [ctypes.c_float] * 2
        )
        self.step.restype = None
        self.reset()

    def reset(self):
        self.position = 0
        self.events = []

    def forward(self, ids):
        if (
            not ids
            or self.position + len(ids) > self.layout.capacity
            or any(type(i) != int or not 0 <= i < self.m.vocab for i in ids)
        ):
            raise ValueError("invalid token or context length")
        logits = np.empty(self.m.vocab, np.float32)
        for token in ids:
            start = time.perf_counter_ns()
            self.step(
                self.scratch.ctypes.data,
                self.weights.ctypes.data,
                self.cache.ctypes.data,
                logits.ctypes.data,
                token,
                self.position,
                self.m.eps,
                self.m.theta,
            )
            if self.profile:
                self.events.append(
                    dict(
                        name="cpu_step",
                        ph="X",
                        pid=0,
                        tid=0,
                        ts=start / 1000,
                        dur=(time.perf_counter_ns() - start) / 1000,
                        args=dict(position=self.position),
                    )
                )
            self.position += 1
        return logits

    def choose(self, logits):
        return int(logits.argmax())
