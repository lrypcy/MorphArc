"""Shape-specialized execution and measured CPU schedule selection."""

from collections import OrderedDict
from dataclasses import asdict
from threading import RLock
import copy, hashlib, json, platform, sqlite3, subprocess
from contextlib import closing
import numpy as np
from morpharc import native_core
from .loops import LoopExecutable, Schedule
from .ir import default_dialect
from .pipeline import Pipeline, specialize
from .vm import VirtualMachine, encode, validate_inputs

TARGETS = ("loops", "vm", "cpu", "metal")


def tune(graph, data, database, repeat=5):
    """Recompile the winning schedule on a hit. Never load code from the database."""
    if type(repeat) != int or repeat < 1:
        raise ValueError("expected positive repeat count")
    validate_inputs(graph, data)
    expected = graph.reference(data)
    if not np.isfinite(expected).all():
        raise ValueError("non-finite tuning reference")
    tools = [
        subprocess.check_output([tool, "--version"], text=True)
        for tool in ("mlir-opt", "mlir-translate", "clang")
    ]
    fingerprint = [2, graph.schema(), platform.platform(), platform.processor(), tools]
    if platform.system() == "Darwin":
        fingerprint.append(
            subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True,
                capture_output=True,
            ).stdout.strip()
            or "unknown-cpu"
        )
    key = hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
    with closing(sqlite3.connect(database)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS schedules (key TEXT PRIMARY KEY, record TEXT NOT NULL)"
        )
        row = db.execute("SELECT record FROM schedules WHERE key=?", (key,)).fetchone()
        if row:
            record = json.loads(row[0])
            winner = LoopExecutable(graph, Schedule(**record["best"]))
            np.testing.assert_allclose(winner.run(data), expected, rtol=1e-4, atol=1e-5)
            return winner, dict(record, hit=True)
        executables = []

        def prepare(columns, order):
            exe = LoopExecutable(graph, Schedule(columns, order))
            executables.append(exe)
            return lambda: exe.run(data)

        def validate(output):
            np.testing.assert_allclose(output, expected, rtol=1e-4, atol=1e-5)

        index, samples = native_core().tune("loops", repeat, prepare, validate)
        winner = executables[index]
        trials = [
            dict(schedule=dict(columns=c, order=o), median_us=t) for c, o, t in samples
        ]
        record = dict(
            key=key, best=asdict(winner.schedule), trials=trials, repeat=repeat
        )
        with db:
            db.execute(
                "INSERT OR REPLACE INTO schedules VALUES (?,?)",
                (key, json.dumps(record)),
            )
        return winner, dict(record, hit=False)


def compile_target(graph, target):
    if target == "loops":
        return LoopExecutable(graph)
    if target == "vm":
        return VirtualMachine(encode(graph))
    if target in ("cpu", "metal"):
        return graph.compile()
    raise ValueError("unknown target")


def execute_target(executable, target, data, workers=1):
    if target == "vm":
        return executable.run(data, workers)[0]
    if target == "loops":
        return executable.run(data)
    if target in ("cpu", "metal"):
        return executable.run(data, 0 if target == "metal" else 64)[0]
    raise ValueError("unknown target")


class Engine:
    """Infer repeated dimension bindings and retain a bounded set of executables."""

    def __init__(self, spec, target="loops", capacity=8, dialect=None):
        if type(capacity) != int or capacity < 1 or target not in TARGETS:
            raise ValueError("invalid capacity or target")
        self.spec = copy.deepcopy(spec)
        self.dialect = dialect or default_dialect()
        self.target = target
        self.capacity = capacity
        self.cache = OrderedDict()
        self.lock = RLock()

    def run(self, data, workers=1):
        inputs = self.spec["inputs"]
        if set(inputs) != set(data):
            raise ValueError("input names do not match")
        bindings = {}
        for name, dims in inputs.items():
            x = data[name]
            if x.dtype != np.float32 or x.ndim != len(dims):
                raise ValueError(f"invalid input {name}")
            for dim, size in zip(dims, x.shape):
                expected = (
                    bindings.setdefault(dim, size) if isinstance(dim, str) else dim
                )
                if size != expected:
                    raise ValueError(f"dimension mismatch for {name}")
        key = tuple(sorted(bindings.items()))
        with self.lock:
            if key not in self.cache:
                graph = Pipeline().run(specialize(self.spec, bindings, self.dialect))
                self.cache[key] = compile_target(graph, self.target)
                if len(self.cache) > self.capacity:
                    self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            exe = self.cache[key]
        return execute_target(exe, self.target, data, workers)
