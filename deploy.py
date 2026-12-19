"""Run a trusted native MorphArc build without invoking LLVM."""

import argparse, json, ctypes
from pathlib import Path
import numpy as np
from morpharc import Graph, Runtime


def load(directory):
    directory = Path(directory).resolve()
    library = ctypes.CDLL(str(directory / "model.so"))
    library.morph_graph.restype = ctypes.c_char_p
    graph = Graph(json.loads(library.morph_graph()))
    tile = json.loads((directory / "report.json").read_text())["best_tile"]
    return Runtime(graph, directory), tile


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rt, tile = load(args.directory)
    with np.load(args.inputs, allow_pickle=False) as data:
        out, _ = rt.run(data, tile)
    np.save(args.output, out)
