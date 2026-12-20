"""Compile trusted native leaf kernels. Loading a library executes machine code."""

import ctypes
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import numpy as np

PROFILES = {"neon": "armv8-a+simd", "dotprod": "armv8.2-a+dotprod"}
ABIS = ("f32-binary", "i8-dot4")


def host(isa):
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("native assembly requires Apple arm64")
    if isa not in PROFILES:
        raise ValueError("unknown ISA profile")
    if isa == "dotprod":
        result = subprocess.run(
            ["sysctl", "-n", "hw.optional.arm.FEAT_DotProd"],
            capture_output=True,
            text=True,
        )
        if result.stdout.strip() != "1":
            raise RuntimeError("host does not advertise Arm DotProd")


def compile_kernel(source, output, *, isa, abi):
    """Build a Mach-O object and library without executing the source."""
    host(isa)
    if abi not in ABIS:
        raise ValueError("unknown kernel ABI")
    source = Path(source).resolve(strict=True)
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "kernel"
        folder.mkdir()
        subprocess.run(
            [
                "xcrun",
                "clang",
                "-arch",
                "arm64",
                "-march=" + PROFILES[isa],
                "-x",
                "assembler-with-cpp",
                "-c",
                str(source),
                "-o",
                "kernel.o",
            ],
            cwd=folder,
            check=True,
        )
        subprocess.run(
            [
                "xcrun",
                "clang",
                "-dynamiclib",
                "-arch",
                "arm64",
                "kernel.o",
                "-Wl,-u,_morph_kernel",
                "-o",
                "kernel.dylib",
            ],
            cwd=folder,
            check=True,
        )
        symbols = subprocess.check_output(
            ["xcrun", "nm", "-gU", "kernel.dylib"], cwd=folder, text=True
        )
        if not any(
            row.split()[-2:] == ["T", "_morph_kernel"] for row in symbols.splitlines()
        ):
            raise ValueError("expected a public _morph_kernel function")
        (folder / "kernel.json").write_text(
            json.dumps(dict(version=1, isa=isa, abi=abi), indent=2) + "\n"
        )
        folder.rename(output)
    return output


class AssemblyKernel:
    """Load a trusted compiled kernel and validate arrays before each call."""

    def __init__(self, folder):
        folder = Path(folder).resolve()
        info = json.loads((folder / "kernel.json").read_text())
        if info["version"] != 1 or info["abi"] not in ABIS:
            raise ValueError("unsupported kernel ABI")
        host(info["isa"])
        self.abi = info["abi"]
        self.lib = ctypes.CDLL(str(folder / "kernel.dylib"))
        self.fn = self.lib.morph_kernel
        self.fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_size_t]
        self.fn.restype = None

    def __call__(self, a, b):
        dot = self.abi == "i8-dot4"
        dtype = np.int8 if dot else np.float32
        if a.dtype != dtype or b.dtype != dtype or a.shape != b.shape or not a.size:
            raise ValueError(
                "expected matching nonempty kernel inputs of the declared dtype"
            )
        if dot and (a.ndim < 1 or a.shape[-1] % 4):
            raise ValueError("dot4 requires a final dimension divisible by four")
        shape = (*a.shape[:-1], a.shape[-1] // 4) if dot else a.shape
        out = np.empty(shape, dtype=np.int32 if dot else np.float32)
        a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
        self.fn(a.ctypes.data, b.ctypes.data, out.ctypes.data, out.size)
        return out
