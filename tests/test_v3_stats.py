"""Inference tests on constructed scores, never used as research results."""
import json
import unittest
from pathlib import Path

from v3_stats import holm15, infer

CFG = json.loads((Path(__file__).resolve().parents[1] / "config/protocol-v3.json").read_text())


def _rows(days=160):
    for i in range(days):
        for a, (rise, no_high) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
            y = int(a == 3)
            strength = (i % 13 + 1) / 120
            yield dict(i=i, date=str(i), asset=str(a), y=y, rise=rise, no_high=no_high,
                       divergence=rise * no_high, p_base=.5, p_level=.5 - strength,
                       p_growth=.5 - strength + .5 * strength * rise,
                       p_divergence=.5 - strength + .5 * strength * rise + .75 * strength * y)


class InferenceTest(unittest.TestCase):
    def test_holm_keeps_untested_slots(self):
        adjusted = holm15([.04, None, .001, .001, .9])
        self.assertIsNone(adjusted[1])
        self.assertEqual(adjusted[4], 1)
        self.assertAlmostEqual(adjusted[0], .04 * 13)
        self.assertAlmostEqual(adjusted[2], .001 * 15)
        self.assertEqual(adjusted[3], adjusted[2])
        self.assertEqual(holm15([None] * 15), [None] * 15)
        for bad in ([0.] * 16, [float("nan")], [1.2]):
            with self.assertRaises(ValueError):
                holm15(bad)

    def test_eligible_formal_reproducible_and_cross_section_preserved(self):
        rows = list(_rows())
        result = infer(rows, 5, CFG, True)
        d = result["divergence"]
        self.assertEqual(result, infer(rows, 5, CFG, True))
        json.dumps(result, allow_nan=False)
        self.assertIsNone(d["reason"])
        self.assertEqual((d["blocks"], d["events"], d["divergence_events"]), (32, 32, 32))
        expected = sum((r["y"] - r["p_growth"])**2 - (r["y"] - r["p_divergence"])**2
                       for r in rows) / len(rows)
        self.assertAlmostEqual(d["delta_brier"], expected)
        self.assertGreater(d["ci95"][0], 0)
        self.assertGreater(d["p_raw"], 0)
        # Duplicating the entire cross-section never creates new time evidence.
        doubled = rows + [dict(r, asset="copy" + r["asset"]) for r in rows]
        other = infer(doubled, 5, CFG, True)["divergence"]
        self.assertEqual(d["events"], other["events"])
        for a, b in zip(d["ci95"], other["ci95"]):
            self.assertAlmostEqual(a, b)

    def test_sparse_dates_and_too_few_events(self):
        sparse = [dict(r, i=r["i"] * 6) for r in _rows(80)]
        d = infer(sparse, 5, CFG, True)["level"]
        self.assertEqual((d["blocks"], d["events"]), (0, 80))
        self.assertIsNone(d["ci95"])
        self.assertIn("insufficient_complete_blocks", d["reason"])
        d = infer(list(_rows(100)), 5, CFG, True)["growth"]
        self.assertEqual(d["blocks"], 20)
        self.assertIsNone(d["p_raw"])
        self.assertIn("insufficient_downside_events", d["reason"])

    def test_interaction_needs_all_cells_and_nonoverlapping_events(self):
        for missing in range(4):
            with self.subTest(missing=missing):
                rows = [r for r in _rows() if r["asset"] != str(missing)]
                d = infer(rows, 5, CFG, True)["divergence"]
                self.assertIn("collinear_interaction", d["reason"])
                if missing == 2:
                    self.assertIn("no_rise_with_breakout", d["reason"])
                self.assertIsNotNone(d["delta_brier"])
                self.assertIsNone(d["ci95"])
                self.assertIsNone(d["p_raw"])
        rows = [dict(r, y=1) for r in _rows() if not r["divergence"] or r["i"] < 10]
        d = infer(rows, 5, CFG, True)["divergence"]
        self.assertEqual(d["divergence_events"], 2)
        self.assertIn("insufficient_divergence_events", d["reason"])

    def test_proxy_never_gets_significance_and_empty_is_null(self):
        for d in infer(list(_rows()), 5, CFG, False).values():
            self.assertIsNone(d["p_raw"])
            self.assertIsNone(d["ci95"])
            self.assertIn("proxy_only", d["reason"])
        empty = dict(next(_rows()), p_base=None, p_level=None, p_growth=None, p_divergence=None)
        for d in infer([empty], 5, CFG, True).values():
            self.assertEqual(d["n"], 0)
            self.assertIsNone(d["delta_brier"])
            self.assertIn("no_paired_scores", d["reason"])

    def test_identical_models_or_unpaired_probabilities(self):
        same = [dict(r, p_growth=r["p_level"]) for r in _rows()]
        d = infer(same, 5, CFG, True)["growth"]
        self.assertEqual(d["delta_brier"], 0.)
        self.assertIsNone(d["p_raw"])
        self.assertIn("degenerate", d["reason"])
        with self.assertRaises(ValueError):
            infer([dict(next(_rows()), p_growth=None)], 5, CFG, True)
