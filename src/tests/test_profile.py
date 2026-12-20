"""Reproducible hardware measurements and offline refitting."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from morpharc_compiler import profiling
import morpharc as arc


class HardwareProfile(unittest.TestCase):
    def test_fit(self):
        result = arc.native_core().fit_profile(
            [
                (n, [t, t, 100 * t])
                for n, t in [
                    (1000000, 1000),
                    (1000000, 500),
                    (1000000, 10000),
                    (10, 25000),
                    (110, 225000),
                    (4, 40008),
                    (10004, 60008),
                ]
            ]
        )
        self.assertEqual(result, (1000, 2000, 100, 2, 1, 20))

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.record = dict(
            version=1,
            protocol="metal-ring-v1",
            started="2026-01-01T00:00:00+00:00",
            device="Fixture",
            architecture="test",
            mlx="test",
            physical_chips=1,
            ranks=2,
            recommended_bytes=8 * 2**20,
            warmup=1,
            repeat=3,
            units=dict(profiling.UNITS),
        )
        times = [2000000, 1000000, 1200000, 36000, 148000, 40008, 8428608, 171072]
        self.record["samples_ns"] = {
            k: [v - 1, v, v + 1] for k, v in zip(profiling.UNITS, times)
        }
        self.path = self.root / "samples.json"
        self.path.write_text(json.dumps(self.record))

    def test_replay(self):
        dest = self.root / "results"
        with patch.object(profiling, "_metal", side_effect=AssertionError):
            profile = arc.hardware.refit(self.path, dest, capacity_mib=4)
        self.assertEqual(profile.capacity_mib, 4)
        self.assertEqual(profile.link_latency_us, 20)
        self.assertEqual(profile.link_gbps, 1)
        self.assertEqual(profile.launch_us, 1)
        self.assertEqual(arc.hardware.load(dest / "hardware.json"), profile)
        self.assertEqual(
            json.loads((dest / "summary.json").read_text())["check_error_pct"], 0
        )
        with self.assertRaises(FileExistsError):
            arc.hardware.refit(self.path, dest)
        with self.assertRaises(ValueError):
            arc.hardware.refit(self.path, self.root / "bad", capacity_mib=9)
        self.assertFalse((self.root / "bad").exists())
        report = arc.estimate(arc.experiments.resolve("mlp"), hardware=profile)
        self.assertTrue(report.summary()["fits_budget"])

    def test_bad_probes(self):
        for options in [
            dict(protocol="unknown"),
            dict(version=True),
            dict(repeat=4),
            dict(warmup=0),
            dict(units={}),
            dict(ranks=1),
            dict(recommended_bytes=-1),
            dict(samples_ns={}),
        ]:
            with self.assertRaises(ValueError):
                profiling.fit(self.record | options)
        for times in ([0, 1, 1], [True] * 3, [1, 1]):
            self.record["samples_ns"]["check_bytes"] = times
            with self.assertRaises(ValueError):
                profiling.fit(self.record)
        with self.assertRaises(ValueError):
            arc.hardware.profile(self.root / "unwritten", repeat=1)
        self.assertFalse((self.root / "unwritten").exists())

    def test_cli_replay(self):
        command = [
            arc.SOURCE_DIR / "tools/morpharc",
            "profile",
            "--from-samples",
            self.path,
            "--out",
            "cli",
        ]
        result = subprocess.run(
            command, cwd=self.root, capture_output=True, check=True, text=True
        )
        self.assertEqual(json.loads(result.stdout)["hardware"]["link_gbps"], 1)
        invalid = subprocess.run(
            command + ["--repeat", "5"], cwd=self.root, capture_output=True, text=True
        )
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("recorded", invalid.stderr)

    @unittest.skipUnless(os.getenv("TEST_METAL") == "1", "requires Metal and MLX Ring")
    def test_device(self):
        folder = self.root / "device"
        hw = arc.hardware.profile(folder)
        self.assertEqual(
            hw, arc.hardware.refit(folder / "samples.json", self.root / "replay")
        )
        self.assertEqual(
            (folder / "summary.json").read_bytes(),
            (self.root / "replay/summary.json").read_bytes(),
        )
