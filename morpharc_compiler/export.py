"""Export static matrix programs or a trusted FP32 decoder bundle to ONNX."""

import argparse, json, math, shutil, subprocess
from pathlib import Path
import numpy as np
from onnx import TensorProto as T, checker, helper as h, numpy_helper
from morpharc_llm.compiler import read_plan, digest
from .ir import default_dialect
from .pipeline import Pipeline, specialize


class Builder:
    def __init__(self, reserved=()):
        self.nodes = []
        self.params = []
        self.names = set(reserved)
        self.index = 0

    def fresh(self):
        while True:
            self.index += 1
            name = f"arc_{self.index}"
            if name not in self.names:
                return name

    def const(self, values, dtype=np.float32):
        name = self.fresh()
        self.params.append(
            numpy_helper.from_array(np.asarray(values, dtype=dtype), name)
        )
        return name

    def op(self, code, *args, out=None, **attrs):
        out = out or self.fresh()
        self.nodes.append(h.make_node(code, list(args), [out], **attrs))
        return out

    def model(self, inputs, output):
        graph = h.make_graph(self.nodes, "MorphArc", inputs, [output], self.params)
        return h.make_model(
            graph,
            producer_name="MorphArc",
            ir_version=8,
            opset_imports=[h.make_opsetid("", 17)],
        )


def matrix(g):
    b = Builder(g.shapes)
    op = b.op

    def info(k):
        return h.make_tensor_value_info(k, T.FLOAT, g.shapes[k])

    for out, code, a, *rest in g.nodes:
        if code.startswith("add_"):
            a = op("Add", a, *rest)
            code = code[4:]
        if code in ("silu", "silu_mul"):
            sig = op("Sigmoid", a)
            if code == "silu_mul":
                op("Mul", op("Mul", a, sig), *rest, out=out)
            else:
                op("Mul", a, sig, out=out)
        elif code == "softmax":
            op("Softmax", a, axis=1, out=out)
        elif code == "relu":
            op("Relu", a, out=out)
        else:
            op(
                {"add": "Add", "matmul": "MatMul", "mul": "Mul"}[code],
                a,
                *rest,
                out=out,
            )
    return b.model([info(k) for k in g.inputs], info(g.output))


def decoder(folder, n):
    spec, m, l = read_plan(folder)
    if (
        spec["target"] != "cpu"
        or l.world != 1
        or l.precision != "fp32"
        or not 1 <= n <= min(l.capacity, 2048)
    ):
        raise ValueError(
            "expected single-rank FP32 CPU bundle and valid prefix length up to 2048"
        )
    path = folder / "weights.bin"
    if digest(path) != spec["files"][path.name]:
        raise ValueError("weight integrity failure")
    b = Builder()
    op = b.op
    offset = 0
    # Physical order is defined by the canonical rank plan, independent of JSON key order.
    from morpharc_llm.ir import lower

    for name, parts in lower(m, l, 0).weights.items():
        shape = [sum(p.shape[0] for p in parts), *parts[0].shape[1:]]
        size = math.prod(shape) * 4
        tensor = T(name=name, data_type=T.FLOAT, dims=shape, data_location=T.EXTERNAL)
        for k, v in dict(location=path.name, offset=offset, length=size).items():
            tensor.external_data.add(key=k, value=str(v))
        b.params.append(tensor)
        offset += size
    if offset != path.stat().st_size:
        raise ValueError("incorrect packed weight length")
    eps = b.const(m.eps)

    def norm(x, key):
        mean = op("ReduceMean", op("Mul", x, x), axes=[-1], keepdims=1)
        return op("Mul", op("Div", x, op("Sqrt", op("Add", mean, eps))), key)

    def linear(x, key):
        return op("MatMul", x, op("Transpose", key, perm=[1, 0]))

    def split(x, widths):
        names = [b.fresh() for _ in widths]
        b.nodes.append(
            h.make_node("Split", [x, b.const(widths, np.int64)], names, axis=-1)
        )
        return names

    d = m.dim
    phase = np.outer(np.arange(n), m.theta ** (-np.arange(0, d, 2) / d))
    phase = np.concatenate([phase, phase], axis=1)
    sine, cosine = b.const(np.sin(phase)), b.const(np.cos(phase))
    heads = b.const(np.arange(m.heads) // (m.heads // m.kv), np.int64)
    mask = b.const(np.triu(np.full((n, n), -np.inf), 1))
    scale = b.const(d**-0.5)

    def reshape(x, shape):
        return op("Reshape", x, b.const(shape, np.int64))

    def project(x, letter, prefix):
        x = op("Transpose", reshape(x, [n, -1, d]), perm=[1, 0, 2])
        if letter != "v":
            if m.family == "qwen3":
                x = norm(x, prefix + letter + "_norm")
            first, second = split(x, [d // 2, d // 2])
            rotated = op("Concat", op("Neg", second), first, axis=-1)
            x = op("Add", op("Mul", x, cosine), op("Mul", rotated, sine))
        return x if letter == "q" else op("Gather", x, heads, axis=0)

    x = op("Gather", "embed", "input_ids", axis=0)
    for i in range(m.layers):
        prefix = f"{i}."
        qkv = linear(norm(x, prefix + "norm1"), prefix + "qkv")
        if m.family == "qwen2":
            qkv = op("Add", qkv, prefix + "bias")
        parts = split(qkv, [m.q_width, m.kv * d, m.kv * d])
        q, k, v = [project(t, c, prefix) for t, c in zip(parts, "qkv")]
        scores = op("MatMul", q, op("Transpose", k, perm=[0, 2, 1]))
        probs = op("Softmax", op("Add", op("Mul", scores, scale), mask), axis=-1)
        ctx = reshape(
            op("Transpose", op("MatMul", probs, v), perm=[1, 0, 2]), [n, m.q_width]
        )
        x = op("Add", x, linear(ctx, prefix + "out"))
        gate, up = split(
            linear(norm(x, prefix + "norm2"), prefix + "gate_up"), [m.ffn, m.ffn]
        )
        act = op("Mul", op("Mul", gate, op("Sigmoid", gate)), up)
        x = op("Add", x, linear(act, prefix + "down"))
    last = op("Gather", x, b.const([n - 1], np.int64), axis=0)
    logits = linear(norm(last, "norm"), "embed" if m.tied else "head")
    op("Identity", logits, out="logits")
    return b.model(
        [h.make_tensor_value_info("input_ids", T.INT32, [n])],
        h.make_tensor_value_info("logits", T.FLOAT, [1, m.vocab]),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--length", type=int)
    parser.add_argument("--bindings", type=json.loads, default={})
    parser.add_argument(
        "--engine", type=Path, help="build on the target NVIDIA machine with trtexec"
    )
    a = parser.parse_args()
    if a.source.is_dir():
        if (
            a.output.parent.resolve() != a.source.resolve()
            or not a.length
            or a.bindings
        ):
            parser.error("supply --length and save the ONNX file beside weights.bin")
        model = decoder(a.source, a.length)
    else:
        if a.length is not None:
            parser.error("--length requires a decoder")
        g = specialize(json.loads(a.source.read_text()), a.bindings, default_dialect())
        model = matrix(Pipeline().run(g))
    with a.output.open("xb") as f:
        f.write(model.SerializeToString())
    checker.check_model(str(a.output))
    print(f"Verified {a.output} with {len(model.graph.node)} nodes")
    if a.engine:
        if a.engine.exists():
            raise FileExistsError(a.engine)
        tool = shutil.which("trtexec")
        if not tool:
            parser.error("ONNX saved. TensorRT requires trtexec on the target host")
        subprocess.run(
            [tool, f"--onnx={a.output}", f"--saveEngine={a.engine}"], check=True
        )
        if not a.engine.stat().st_size:
            raise RuntimeError("empty engine")


if __name__ == "__main__":
    main()
