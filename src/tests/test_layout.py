"""Exercise source-tree entry points outside the checkout and without an install."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SRC = Path(__file__).resolve().parents[1]


class SourceLayout(unittest.TestCase):
    def test_launcher_and_web_assets(self):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as work:
            subprocess.run(
                [
                    SRC / "tools/morpharc",
                    "visualize",
                    SRC / "examples/mlp.json",
                    "--out",
                    "graph.html",
                ],
                cwd=work,
                env=env,
                check=True,
                capture_output=True,
            )
            html = (Path(work) / "graph.html").read_text()
            self.assertIn("activated", html)
            self.assertNotIn("/*MODEL_DATA*/", html)

    def test_build_location(self):
        env = dict(os.environ, PYTHONPATH=str(SRC / "python"))
        env.pop("MORPH_BUILD", None)
        with tempfile.TemporaryDirectory() as work:
            for expected in (SRC.parent / "build", Path(work) / "custom"):
                result = subprocess.check_output(
                    [sys.executable, "-c", "import morpharc; print(morpharc.BUILD)"],
                    env=env,
                    cwd=work,
                    text=True,
                )
                self.assertEqual(Path(result.strip()), expected.resolve())
                env["MORPH_BUILD"] = str(Path(work) / "custom")
