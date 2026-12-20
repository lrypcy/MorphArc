"""Compare a matrix export or a fixed-prefix decoder with ONNX Runtime on CPU."""

import argparse, json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from morpharc import Graph
from morpharc_llm.native import NativeSession


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.add_session_config_entry("session.disable_prepacking", "1")
    options.intra_op_num_threads = 2
    rt = ort.InferenceSession(
        str(args.model), options, providers=["CPUExecutionProvider"]
    )
    if args.source.is_dir():
        length = rt.get_inputs()[0].shape[0]
        native = NativeSession(args.source)
        ids = [(i * 17 + 1) % native.m.vocab for i in range(length)]
        expected = native.forward(ids)[None, :]
        del native
        data = {"input_ids": np.array(ids, np.int32)}
    else:
        graph = Graph(json.loads(args.source.read_text()))
        rng = np.random.default_rng(17)
        data = {
            k: rng.normal(0, 0.1, size=v).astype("f") for k, v in graph.inputs.items()
        }
        expected = graph.reference(data)
    out = rt.run(None, data)[0]
    relative = float(
        np.linalg.norm(out - expected) / max(np.linalg.norm(expected), 1e-9)
    )
    print(
        json.dumps(
            dict(
                shape=out.shape,
                max_abs=float(abs(out - expected).max()),
                relative_l2=relative,
                top1_match=bool(np.array_equal(out.argmax(-1), expected.argmax(-1))),
            )
        )
    )
    if args.source.is_dir():
        if not relative <= 0.001 or out.argmax() != expected.argmax():
            raise AssertionError("decoder parity failure")
    else:
        np.testing.assert_allclose(out, expected, rtol=1e-4, atol=1e-5)
    key = next(iter(data))
    try:
        rt.run(None, dict(data, **{key: data[key][:-1]}))
    except ort.capi.onnxruntime_pybind11_state.InvalidArgument:
        pass
    else:
        raise AssertionError("wrong input shape accepted")


if __name__ == "__main__":
    main()
