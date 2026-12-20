"""Standalone Metal rank capture for local and distributed launches."""

import argparse
import json
from pathlib import Path
import numpy as np

from .recorder import Recorder


def collect(bundle, ids, dest, cached):
    from morpharc_llm.backend import Session
    from morpharc_llm.compiler import read_plan, digest

    _, m, layout = read_plan(bundle)
    session = Session(bundle, layout.world > 1, ["capture", ids, cached])
    trace = Recorder(session, ids)
    session.observer = trace
    session.forward(ids)
    session.observer = None
    checks = {}
    if cached:
        session.reset()
        outputs = []
        for token in ids:
            out = session.forward([token])
            if session.rank == session.output_rank:
                outputs.append(np.array(out, copy=True))
        if outputs:
            checks["cached"] = np.stack(outputs)
    meta = dict(
        rank=session.rank,
        stage=session.stage,
        lane=session.plan["lane"],
        rows=trace.rows,
        manifest=digest(bundle / "manifest.json"),
        ids=ids,
    )
    with (dest / f"rank-{session.rank}.npz").open("xb") as f:
        np.savez(f, meta=json.dumps(meta), **trace.tensors, **checks)
    print("Captured rank", session.rank, len(trace.rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument("ids", type=json.loads)
    p.add_argument("dest", type=Path)
    p.add_argument("--cached", action="store_true")
    a = p.parse_args()
    collect(a.bundle, a.ids, a.dest, a.cached)
