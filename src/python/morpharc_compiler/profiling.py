"""Metal microbenchmarks and portable samples for the native hardware fit."""

from contextlib import suppress
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns
import os
import signal
import subprocess
import sys

from morpharc import SOURCE_DIR, native_core
from .artifacts import _key, _publish, _store
from .hardware import Hardware

# The protocol fixes the sizes, ordering and validation patterns for replay.
SIDE = 1536
ELEMENTS = 16 * 2**20
CHAINS = (16, 128)
PAYLOADS = (4, 4 * 2**20, 64 * 1024)
UNITS = {
    "fp32_flops": 2 * SIDE**3,
    "fp16_flops": 2 * SIDE**3,
    "stream_bytes": ELEMENTS * 8,
    "short_adds": CHAINS[0],
    "long_adds": CHAINS[1],
    "small_bytes": PAYLOADS[0],
    "large_bytes": PAYLOADS[1],
    "check_bytes": PAYLOADS[2],
}


def _counts(warmup, repeat):
    if type(warmup) != int or not 1 <= warmup <= 100:
        raise ValueError("expected 1 to 100 warmups")
    if type(repeat) != int or not 3 <= repeat <= 101:
        raise ValueError("expected 3 to 101 repeats")


def _metal():
    try:
        import mlx.core as mx
    except ImportError as exc:
        raise RuntimeError("profiling requires MLX with Metal") from exc
    if not mx.metal.is_available():
        raise RuntimeError("Metal device unavailable")
    return mx


def _local(mx, warmup, repeat):
    def measure(build, check):
        times = []
        for _ in range(warmup + repeat):
            # Submit a fresh lazy graph each time, excluding Python construction.
            result = build()
            start = perf_counter_ns()
            mx.eval(result)
            times.append(perf_counter_ns() - start)
        if not check(result):
            raise RuntimeError("Metal probe failed numerical validation")
        return times[warmup:]

    def constant(value):
        return lambda result: mx.all(result == value).item()

    samples = {}
    with mx.stream(mx.gpu):
        for key, dtype in (("fp32_flops", mx.float32), ("fp16_flops", mx.float16)):
            a = mx.full((SIDE, SIDE), 0.5, dtype=dtype)
            b = mx.full((SIDE, SIDE), 0.25, dtype=dtype)
            mx.eval(a, b)
            samples[key] = measure(lambda: a @ b, constant(SIDE / 8))

        vector = mx.arange(ELEMENTS, dtype=mx.float32)
        mx.eval(vector)
        samples["stream_bytes"] = measure(
            lambda: mx.negative(vector), lambda y: mx.all(y + vector == 0).item()
        )
        step = mx.ones((256,), dtype=mx.float32)
        mx.eval(step)

        def chain(count):
            result = step
            for _ in range(count):
                result = result + step
            return result

        for key, count in zip(("short_adds", "long_adds"), CHAINS):
            samples[key] = measure(lambda: chain(count), constant(count + 1))
    return samples


def _worker(folder, warmup, repeat):
    _counts(warmup, repeat)
    mx = _metal()
    mx.set_default_device(mx.gpu)
    group = mx.distributed.init(strict=True, backend="ring")
    if group.size() != 2:
        raise RuntimeError("expected two local Ring ranks")
    rank = group.rank()
    samples = {}
    for key in ("small_bytes", "large_bytes", "check_bytes"):
        shape = (UNITS[key] // 4,)
        data = mx.arange(shape[0], dtype=mx.int32) + 17
        mx.eval(data)
        times = []
        for _ in range(warmup + repeat):
            if rank == 0:
                start = perf_counter_ns()
                mx.eval(mx.distributed.send(data, 1, group=group))
                reply = mx.distributed.recv(shape, mx.int32, 1, group=group)
                mx.eval(reply)
                times.append(perf_counter_ns() - start)
            else:
                reply = mx.distributed.recv(shape, mx.int32, 0, group=group)
                mx.eval(reply)
                mx.eval(mx.distributed.send(reply, 0, group=group))
        if not mx.array_equal(reply, data).item():
            raise RuntimeError("corrupt Ring payload")
        if rank == 0:
            samples[key] = times[warmup:]
    _store(folder / f"rank-{rank}.json", dict(rank=rank, samples=samples))


def _read(path):
    from morpharc_experiments.config import parse

    return parse(Path(path).read_bytes())


def _ring(warmup, repeat):
    with TemporaryDirectory() as tmp:
        cmd = [
            "mlx.launch",
            "--backend",
            "ring",
            "-n",
            "2",
            "--python",
            sys.executable,
            "--",
            "python3",
            "-m",
            "morpharc_compiler.profiling",
            tmp,
            str(warmup),
            str(repeat),
        ]
        with subprocess.Popen(
            cmd,
            cwd=SOURCE_DIR / "python",
            start_new_session=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as proc:
            try:
                out, err = proc.communicate(timeout=120)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise RuntimeError("Ring probes timed out") from exc
        if proc.returncode or "Traceback" in err or "exited with code" in err:
            raise RuntimeError("Ring probes failed: " + (out + err)[-1000:])
        rows = [_read(Path(tmp) / f"rank-{i}.json") for i in range(2)]
        if [r["rank"] for r in rows] != [0, 1] or rows[1]["samples"] != {}:
            raise ValueError("invalid Ring worker records")
        return rows[0]["samples"]


def _capacity(budget, capacity_mib):
    if type(budget) != int or budget < 2**20:
        raise ValueError("invalid recommended working set")
    limit = budget // 2**20
    if capacity_mib is None:
        capacity_mib = limit
    if type(capacity_mib) != int or not 1 <= capacity_mib <= limit:
        raise ValueError("capacity must be within the recommended working set")
    return capacity_mib


def measure(warmup, repeat, capacity_mib):
    _counts(warmup, repeat)
    mx = _metal()
    info = mx.device_info()
    _capacity(info["max_recommended_working_set_size"], capacity_mib)
    start = datetime.now(timezone.utc).isoformat()
    samples = _local(mx, warmup, repeat)
    samples.update(_ring(warmup, repeat))
    return dict(
        version=1,
        protocol="metal-ring-v1",
        started=start,
        device=info["device_name"],
        architecture=info["architecture"],
        mlx=mx.__version__,
        recommended_bytes=info["max_recommended_working_set_size"],
        physical_chips=1,
        ranks=2,
        warmup=warmup,
        repeat=repeat,
        units=UNITS,
        samples_ns=samples,
    )


def fit(record, capacity_mib=None):
    if (
        not isinstance(record, dict)
        or record.get("protocol") != "metal-ring-v1"
        or type(record.get("version")) != int
        or record.get("version") != 1
    ):
        raise ValueError("unknown profiling protocol")
    _counts(record.get("warmup"), record.get("repeat"))
    if (
        type(record.get("physical_chips")) != int
        or type(record.get("ranks")) != int
        or record.get("physical_chips") != 1
        or record.get("ranks") != 2
        or record.get("units") != UNITS
        or any(type(n) != int for n in record["units"].values())
    ):
        raise ValueError("unexpected profile topology or sizes")
    if not all(
        isinstance(record.get(k), str) and record[k].strip()
        for k in ("device", "architecture", "mlx", "started")
    ):
        raise ValueError("missing profile provenance")
    capacity_mib = _capacity(record.get("recommended_bytes"), capacity_mib)
    samples = record.get("samples_ns")
    if not isinstance(samples, dict) or set(samples) != set(UNITS):
        raise ValueError("missing or unexpected probes")
    for times in samples.values():
        if (
            not isinstance(times, list)
            or len(times) != record["repeat"]
            or any(type(t) != int or not 0 < t < 2**63 for t in times)
        ):
            raise ValueError("invalid nanosecond samples")
    rows = [(size, samples[k]) for k, size in UNITS.items() if k != "check_bytes"]
    rates = native_core().fit_profile(rows)
    return Hardware(
        1,
        f'{record["device"]} / MLX {record["mlx"]} / local Ring',
        *rates,
        True,
        capacity_mib,
    )


def publish(record, output, capacity_mib):
    hardware = fit(record, capacity_mib)
    measured = median(record["samples_ns"]["check_bytes"]) / 1000
    predicted = 2 * (
        hardware.link_latency_us + UNITS["check_bytes"] / hardware.link_gbps / 1000
    )
    summary = dict(
        version=1,
        samples_sha256=_key(record),
        hardware_sha256=_key(asdict(hardware)),
        median_us={k: median(v) / 1000 for k, v in record["samples_ns"].items()},
        check_round_trip_us=measured,
        predicted_round_trip_us=predicted,
        check_error_pct=100 * abs(predicted / measured - 1),
    )
    with _publish(output) as folder:
        _store(folder / "samples.json", record)
        hardware.save(folder / "hardware.json")
        _store(folder / "summary.json", summary)
    return hardware


if __name__ == "__main__":
    _worker(Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]))
