"""Read only the slices needed by the current rank, never deserialize Python objects."""

import json, math, struct, re
from pathlib import Path
import numpy as np


class Checkpoint:
    def __init__(self, path, *, filename=None):
        root = Path(path).resolve()
        index = root / "model.safetensors.index.json"
        mapping = (
            json.loads(index.read_text())["weight_map"]
            if filename is None and index.exists()
            else None
        )
        self.entries = {}
        for file in sorted(
            set(mapping.values()) if mapping else [filename or "model.safetensors"]
        ):
            p = (root / file).resolve()
            # HF snapshots link to a repository-local or shared content store.
            repo = root.parent.parent
            cached = (
                root.parent.name == "snapshots"
                and repo.name.startswith("models--")
                and re.fullmatch("[0-9a-f]{64}", p.name)
                and p.parent in (repo / "blobs", repo.parent / "blobs" / p.name[:2])
            )
            if (
                Path(file).name != file
                or not file.endswith(".safetensors")
                or (p.parent != root and not cached)
            ):
                raise ValueError("invalid shard path")
            length = p.stat().st_size
            with p.open("rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if not 0 < n <= min(length - 8, 100_000_000):
                    raise ValueError("invalid safetensors header")
                header = json.loads(f.read(n))
            cursor = 0
            header.pop("__metadata__", None)
            for name, d in sorted(
                header.items(), key=lambda z: z[1]["data_offsets"][0]
            ):
                dt = d["dtype"]
                dtype = {"BF16": "<u2", "F16": "<f2", "F32": "<f4"}.get(dt)
                start, end = d["data_offsets"]
                shape = tuple(d["shape"])
                if (
                    not dtype
                    or any(type(v) != int or v < 1 for v in shape)
                    or start != cursor
                    or end - start != math.prod(shape) * np.dtype(dtype).itemsize
                    or end > length - n - 8
                ):
                    raise ValueError(f"invalid tensor {name}")
                if name in self.entries or (mapping and mapping.get(name) != file):
                    raise ValueError("inconsistent shard index")
                self.entries[name] = (p, 8 + n + start, shape, dtype, dt)
                cursor = end
            if cursor + 8 + n != length:
                raise ValueError("invalid file length")
        if mapping is not None and set(mapping) != set(self.entries):
            raise ValueError("missing indexed tensor")

    def read(self, name, part=None, *, rows=None):
        p, offset, shape, dtype, dt = self.entries[name]
        a = np.memmap(p, mode="r", dtype=dtype, offset=offset, shape=shape)
        if part:
            a = part.select(a)
        if rows is not None:
            a = a[rows]
        if dt == "BF16":
            return (a.astype(np.uint32) << 16).view(np.float32)
        return np.asarray(a, dtype=np.float32)
