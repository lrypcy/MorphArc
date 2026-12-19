"""Obtain the exact public fixture without importing or executing model code."""

import argparse, hashlib, subprocess, tempfile
from pathlib import Path

REV = "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
BASE = f"https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/{REV}"
FILES = {
    "config.json": "1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843",
    "tokenizer.json": "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
    "model.safetensors": "80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    dest = parser.parse_args().directory
    dest.mkdir(exist_ok=True, parents=True)
    for name, expected in FILES.items():
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            output = dest / name
            file = output if output.exists() else Path(scratch) / name
            if file != output:
                subprocess.run(
                    [
                        "curl",
                        "-fsSL",
                        "--proto",
                        "=https",
                        "--retry",
                        "2",
                        "--max-time",
                        "600",
                        f"{BASE}/{name}",
                        "-o",
                        str(file),
                    ],
                    check=True,
                )
            sha = hashlib.sha256()
            with file.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    sha.update(chunk)
            if sha.hexdigest() != expected:
                raise ValueError(f"unexpected checksum for {name}")
            if file != output:
                file.rename(output)
            print("verified", output)


if __name__ == "__main__":
    main()
