"""Exercise the shipped commands on explicitly fictional source observations."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class OfflineDemoTest(unittest.TestCase):
    def test_disclosed_synthetic_roundtrip(self):
        def run(name, *args):
            subprocess.run([sys.executable, str(ROOT / name), *args], cwd=ROOT,
                           check=True, capture_output=True, text=True)

        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory)
            run("make_demo.py", "--out", data)
            provenance = json.loads((data / "demo_provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(provenance["data_kind"], "synthetic_demo")
            run("index_pipeline.py", "--config", ROOT / "config/demo.json",
                "--posts", data / "posts.csv", "--coverage", data / "coverage.csv",
                "--out", data / "index.csv")
            run("event_study.py", "--index", data / "index.csv", "--prices", data / "prices.csv",
                "--calendar", data / "calendar.csv", "--out", data / "study")
            summary = json.loads((data / "study/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["settled_signal_dates"], 3)
            with (data / "study/pairs.csv").open(encoding="utf-8", newline="") as handle:
                effects = [float(row["difference"]) for row in csv.DictReader(handle)]
            self.assertLess(min(effects), 0)
            self.assertGreater(max(effects), 0)
            run("confirm.py", "--index", data / "index.csv", "--prices", data / "prices.csv",
                "--friction", data / "friction.csv", "--instruments", data / "instruments.csv",
                "--out", data / "checks.csv")
            with (data / "checks.csv").open(encoding="utf-8", newline="") as handle:
                checks = list(csv.DictReader(handle))
            self.assertTrue(any(r["assessment"] == "spike_price_and_friction" for r in checks))
            self.assertTrue(any(r["friction_state"] == "high" for r in checks if r["asset"] == "DEMO_A"))
            self.assertFalse(any(r["friction_state"] == "high" for r in checks if r["asset"] != "DEMO_A"))
