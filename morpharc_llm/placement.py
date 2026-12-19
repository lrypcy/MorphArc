"""Minimax placement of contiguous transformer blocks for heterogeneous ranks."""

from dataclasses import replace
import math
from .ir import lower


def place(m, layout, devices):
    """Minimize slowest stage's estimated persistent-byte scan time.
    Device order is physical rank order. No bandwidth or latency is inferred.
    """
    layout.verify(m)
    if len(devices) != layout.world:
        raise ValueError("expected one device per rank")
    for d in devices:
        if any(
            not math.isfinite(d[k]) or d[k] <= 0
            for k in ("budget_mib", "bandwidth_gbps")
        ):
            raise ValueError("invalid device profile")
    # Derive sizes from the same lowering as the packer. One stage contains
    # the tied embedding only once; separate endpoints require separate copies.
    full = lower(m, replace(layout, pp=1, cuts=()), 0)
    width = 4 if layout.precision == "fp32" else 2
    embed = m.vocab * m.hidden // layout.tp * width
    kv = full.kv_bytes // m.layers
    prefix = [0]
    for i in range(m.layers):
        count = (
            2 * m.hidden * (m.q_width + m.kv * m.dim) // layout.tp
            + 3 * m.hidden * m.ffn // layout.tp
        )
        projections = (
            count // 2 + count // 64 * 4
            if layout.quantized(f"{i}.qkv")
            else count * width
        )
        extra = {
            "llama": 0,
            "qwen2": (m.q_width + 2 * m.kv * m.dim) // layout.tp,
            "qwen3": 2 * m.dim,
        }[m.family]
        prefix.append(prefix[-1] + projections + (2 * m.hidden + extra) * width + kv)
    # dp[end] stores the best bottleneck score for [0,end) and the cut path.
    dp = {0: (0.0, ())}
    for stage in range(layout.pp):
        group = devices[stage * layout.tp : (stage + 1) * layout.tp]
        cap = min(d["budget_mib"] for d in group) * 2**20
        bandwidth = min(d["bandwidth_gbps"] for d in group)
        fixed = embed if stage == 0 else 0
        if stage == layout.pp - 1:
            fixed += m.hidden * width
            if stage or not m.tied:
                fixed += embed
        nxt = {}
        for begin, (score, path) in dp.items():
            for end in range(begin + 1, m.layers - (layout.pp - stage - 1) + 1):
                size = fixed + prefix[end] - prefix[begin]
                if size > cap:
                    break
                candidate = (max(score, size / bandwidth / 1e6), path + (end,))
                if end not in nxt or candidate < nxt[end]:
                    nxt[end] = candidate
        dp = nxt
    if m.layers not in dp:
        raise MemoryError("no contiguous placement meets device budgets")
    score, bounds = dp[m.layers]
    result = replace(layout, cuts=bounds[:-1])
    for rank, device in enumerate(devices):
        prog = lower(m, result, rank)
        if prog.weight_bytes + prog.kv_bytes > device["budget_mib"] * 2**20:
            raise ArithmeticError("placement size mismatch")
    return result, score
