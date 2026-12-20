"""Atomic publication and stable identifiers for compiler artifacts."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import tempfile


@contextmanager
def _publish(dest):
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "bundle"
        folder.mkdir()
        yield folder
        folder.rename(dest)


def _store(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _key(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
