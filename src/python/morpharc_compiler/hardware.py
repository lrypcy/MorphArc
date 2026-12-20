"""Hardware rates are explicit hypotheses. Calibrations retain their evidence."""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


@dataclass(frozen=True)
class Hardware:
    version: int
    name: str
    fp32_gflops: float
    fp16_gflops: float
    bandwidth_gbps: float
    launch_us: float
    link_gbps: float
    link_latency_us: float
    shared: bool
    capacity_mib: int
    calibration: dict = field(default_factory=dict)

    def __post_init__(self):
        if (
            type(self.version) != int
            or self.version != 1
            or not isinstance(self.name, str)
            or not self.name.strip()
        ):
            raise ValueError("expected a named v1 hardware profile")
        if (
            type(self.shared) != bool
            or type(self.capacity_mib) != int
            or self.capacity_mib < 1
        ):
            raise ValueError("invalid device sharing mode or capacity")
        for rate in (
            self.fp32_gflops,
            self.fp16_gflops,
            self.bandwidth_gbps,
            self.link_gbps,
        ):
            if not positive(rate):
                raise ValueError("hardware rates must be positive and finite")
        for delay in (self.launch_us, self.link_latency_us):
            if type(delay) not in (int, float) or delay < 0 or not math.isfinite(delay):
                raise ValueError("latencies must be nonnegative and finite")
        if not isinstance(self.calibration, dict):
            raise ValueError("invalid calibration table")
        for entry in self.calibration.values():
            if (
                not isinstance(entry, dict)
                or not isinstance(entry.get("scales"), dict)
                or not isinstance(entry.get("runs"), list)
                or not entry["runs"]
                or not all(isinstance(run, str) and run for run in entry["runs"])
                or not isinstance(entry.get("host"), dict)
                or not isinstance(entry.get("scope"), dict)
            ):
                raise ValueError("missing calibration evidence")
            scope = entry["scope"]
            if scope.get("kind") == "matrix":
                phases = {"matrix"}
            elif (
                scope.get("kind") == "decoder"
                and type(scope.get("tokens")) == int
                and scope["tokens"] > 0
            ):
                phases = {"prefill", "decode"} if scope["tokens"] > 1 else {"prefill"}
            else:
                raise ValueError("invalid calibration scope")
            if set(entry["scales"]) != phases:
                raise ValueError("invalid calibration phases")
            if any(not positive(v) for v in entry["scales"].values()):
                raise ValueError("invalid calibration scale")

    def native(self):
        return (
            self.fp32_gflops,
            self.fp16_gflops,
            self.bandwidth_gbps,
            self.launch_us,
            self.link_gbps,
            self.link_latency_us,
            self.shared,
        )

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(asdict(self), f, indent=2, allow_nan=False)
            f.write("\n")
        return path


def load(path):
    from morpharc_experiments.config import parse

    try:
        return Hardware(**parse(Path(path).read_bytes()))
    except TypeError as exc:
        raise ValueError(f"invalid hardware profile: {exc}") from exc


def profile(output, *, warmup=3, repeat=11, capacity_mib=None):
    """Measure one Metal device and two local Ring ranks into a fresh directory."""
    from .profiling import measure, publish

    if Path(output).exists():
        raise FileExistsError(output)
    if capacity_mib is not None and (type(capacity_mib) != int or capacity_mib < 1):
        raise ValueError("expected a positive capacity in MiB")
    return publish(measure(warmup, repeat, capacity_mib), output, capacity_mib)


def refit(samples, output, *, capacity_mib=None):
    """Replay a saved measurement without a GPU or MLX."""
    from .profiling import _read, publish

    return publish(_read(samples), output, capacity_mib)
