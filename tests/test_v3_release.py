"""Offline score audit of the immutable 2026-12-13 release. No model code needed."""
import csv
import hashlib
import json
import unittest
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/v3-20261213"


class V3Release(unittest.TestCase):
    def test_mature_scores_reconcile(self):
        for name in ("newbie", "titles"):
            summary = json.loads((REPORT / f"{name}.json").read_text())
            ledger = REPORT / f"{name}-risk.csv"
            self.assertEqual(hashlib.sha256(ledger.read_bytes()).hexdigest(), summary["mature_risk_sha256"])
            with ledger.open() as fp:
                rows = list(csv.DictReader(fp))
            self.assertEqual(len(rows), len({(r["date"],r["asset"],r["h"]) for r in rows}))
            for h, data in summary["horizons"].items():
                test = [r for r in rows if r["h"] == h]
                self.assertEqual(len(test), data["mature_n"])
                self.assertEqual(sum(int(r["divergence"]) for r in test), data["active_n"])
                for before, after in (("base","level"), ("level","growth"), ("growth","divergence")):
                    score = data["comparisons"][after]
                    delt = [(float(r["p_"+before])-int(r["y"]))**2 -
                            (float(r["p_"+after])-int(r["y"]))**2 for r in test if r["p_"+after]]
                    self.assertEqual(score["n"], len(delt))
                    self.assertIsNone(score["p_holm"])
                    if delt:
                        self.assertAlmostEqual(fmean(delt), score["delta_brier"], places=13)
                    else:
                        self.assertIsNone(score["delta_brier"])

    def test_no_inference_from_collinear_holdout(self):
        main = json.loads((REPORT / "newbie.json").read_text())["horizons"]["20"]
        self.assertEqual(main["mature_dates"], 21)
        self.assertEqual(main["mature_cells"], dict(rise0_nohigh0=0,rise1_nohigh0=0,
                                                   rise0_nohigh1=78,rise1_nohigh1=6))
        self.assertIn("collinear_interaction", main["comparisons"]["divergence"]["reason"])
        self.assertEqual(main["events"]["market_nonoverlap"], 1)
        self.assertLess(main["attribution"]["trigger"]["delta_brier"], 0)
        self.assertGreater(main["attribution"]["other"]["delta_brier"], 0)
        self.assertIsNone(json.loads((REPORT / "formal.json").read_text())["primary_delta_brier"])
