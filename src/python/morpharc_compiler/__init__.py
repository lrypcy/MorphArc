"""Verified tensor graph passes, target adapters and shape specialization."""

from .pipeline import Pipeline, specialize

from morpharc import Graph, native_core


def assemble(text):
    """Assemble a static FP32 tensor program with local instruction definitions."""
    return Graph(native_core().assemble(text))


__all__ = ["Pipeline", "specialize", "assemble"]
