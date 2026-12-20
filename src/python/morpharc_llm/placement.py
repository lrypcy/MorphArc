"""Minimax placement of contiguous transformer blocks for heterogeneous ranks."""

from dataclasses import replace
from morpharc import native_core
from .ir import decoder_config


def place(m, layout, devices):
    profile = [(d["budget_mib"], d["bandwidth_gbps"]) for d in devices]
    cuts, cost = native_core().place(decoder_config(m, layout), profile)
    result = replace(layout, cuts=tuple(cuts))
    result.verify(m)
    return result, cost
