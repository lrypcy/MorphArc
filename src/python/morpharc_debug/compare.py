"""Compare named tensor observations with explicit coverage and tolerances."""

from dataclasses import dataclass
import numpy as np
from .interpreter import Interpreter, Result
from .graph import Model


def metrics(a, b, topk=5):
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch {a.shape} vs {b.shape}")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"finite": False}
    x, y = (t.astype(np.float64).ravel() for t in (a, b))
    delta = x - y
    norm = lambda v: float(np.sqrt(np.sum(v * v)))
    left, right = norm(x), norm(y)
    cosine = (
        float(np.sum(x * y)) / (left * right) if left * right else float(left == right)
    )
    result = dict(
        finite=True,
        max_abs=float(abs(delta).max()),
        relative_l2=norm(delta) / max(left, 1e-9),
        cosine=float(np.clip(cosine, -1, 1)),
    )
    if topk:
        k = min(topk, a.shape[-1])

        def indices(t):
            return np.argsort(-t, axis=-1, kind="stable")[..., :k].reshape(-1, k)

        u, v = indices(a), indices(b)
        result.update(
            top1=bool(np.array_equal(u[:, 0], v[:, 0])),
            k=k,
            topk_overlap=float(
                np.mean([len(set(i) & set(j)) / k for i, j in zip(u, v)])
            ),
        )
    return result


@dataclass
class Comparison:
    output: dict
    nodes: dict
    first: str | None
    missing: list
    passed: bool
    limit: float
    left_ms: float
    right_ms: float
    left_bytes: int
    right_bytes: int

    def summary(self):
        return dict(
            output=self.output,
            first_difference=self.first,
            limit=self.limit,
            compared=len(self.nodes),
            unpaired=len(self.missing),
            passed=self.passed,
            elapsed_ms=[self.left_ms, self.right_ms],
            captured_bytes=[self.left_bytes, self.right_bytes],
        )

    def print(self):
        import json

        print(json.dumps(self.summary(), indent=2))


def compare(left, right, inputs=None, per_node=True, limit=1e-3, topk=5):
    if not np.isfinite(limit) or limit < 0 or topk < 1:
        raise ValueError("invalid comparison options")

    def run(item):
        if isinstance(item, Result):
            return item
        if isinstance(item, Model):
            item = Interpreter(item)
        return item.run(inputs, capture_intermediates=per_node, trace=False)

    a, b = run(left), run(right)

    def differs(row):
        return not row["finite"] or row["relative_l2"] > limit

    rows = {}
    missing = []
    if per_node:
        for name, x in a.tensors.items():
            if name in b.tensors:
                rows[name] = metrics(x, b.tensors[name], 0)
            else:
                missing.append(name)
        missing.extend(k for k in b.tensors if k not in a.tensors)
    first = next((k for k, v in rows.items() if differs(v)), None)
    out = metrics(a.output, b.output, topk)
    passed = not differs(out) and out["top1"] and first is None
    size = lambda r: sum(t.nbytes for t in r.tensors.values())
    return Comparison(
        out,
        rows,
        first,
        missing,
        passed,
        limit,
        a.elapsed_ms,
        b.elapsed_ms,
        size(a),
        size(b),
    )
