"""Source gate integration smoke, with no fabricated real source inputs."""
import tempfile
import json
import unittest
from pathlib import Path
from run_v2 import main
class TestSourceGate(unittest.TestCase):
    def test_missing_sources_are_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            self.assertEqual(main(["--inputs",str(p/"source"),"--out",str(p/"output")]),2)
            r=json.loads((p/"output/source-status.json").read_text())
            self.assertEqual(r["status"],"source_blocked")
            self.assertEqual(r["matured_predictions"],0)
            self.assertIsNone(r["primary_delta_brier"])
            self.assertIn("export",r["missing_inputs"])
            self.assertFalse((p/"output/evaluation/predictions.csv").exists())
