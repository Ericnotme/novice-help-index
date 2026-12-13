"""Offline audit of the v4 ledgers and synthetic checks of forecast timing."""
import csv
import json
from math import fsum, isfinite, log, sqrt
from pathlib import Path
from statistics import fmean, median
import unittest
from unittest.mock import patch

import numpy as np

import run_v4 as v4


REPORT = Path(__file__).resolve().parents[1] / "reports/v4-20261213"


class V4Release(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((REPORT / "results.json").read_text())
        with (REPORT / "pairs.csv").open() as fp:
            cls.pairs = list(csv.DictReader(fp))
        with (REPORT / "block_loss.csv").open() as fp:
            cls.losses = list(csv.DictReader(fp))

    def check_pairs(self, rows, reported):
        if not rows:
            self.assertEqual(reported, {"pairs": 0})
            return
        spreads = [float(r["spread_bp"]) for r in rows]
        self.assertEqual(reported["pairs"], len(rows))
        self.assertEqual(reported["high_smaller"], sum(x < 0 for x in spreads))
        self.assertAlmostEqual(reported["mean_bp"], fmean(spreads))
        self.assertAlmostEqual(reported["median_bp"], median(spreads))
        self.assertAlmostEqual(reported["median_ratio"], median(float(r["amount_ratio"]) for r in rows))
        self.assertAlmostEqual(reported["mean_gap_pp"], fmean(float(r["gap_pp"]) for r in rows))
        spreads.remove(max(spreads, key=abs))
        if spreads:
            self.assertAlmostEqual(reported["mean_ex_largest_abs_bp"], fmean(spreads))
        else:
            self.assertIsNone(reported["mean_ex_largest_abs_bp"])

    def test_all_matched_dates_and_spreads(self):
        self.assertEqual(set(self.results), {"newbie", "titles", "SPY", "IVV"})
        self.assertLessEqual({r["sample"] for r in self.pairs}, set(self.results))
        for name, data in self.results.items():
            with self.subTest(sample=name):
                start = "2018-01-02" if name in ("SPY", "IVV") else "2026-10-19"
                rows = [r for r in self.pairs if r["sample"] == name]
                used = set()
                for r in rows:
                    self.assertIn(r["asset"], data["assets"])
                    self.assertTrue(1 <= float(r["amount_ratio"]) <= 1.20 + 1e-12)
                    self.assertTrue(0 < float(r["gap_pp"]) <= 100)
                    self.assertTrue(isfinite(float(r["spread_bp"])))
                    for day in (r["higher"], r["lower"]):
                        self.assertGreaterEqual(day, start)
                        self.assertNotIn((r["asset"], day), used)
                        used.add((r["asset"], day))
                self.assertEqual(sum(data["counts"].values()), data["n_input"])
                self.assertLessEqual(len(used), data["same_day"]["n"])
                self.check_pairs(rows, data["matched"])
                # Greedy matching in increasing log-distance preserves all tighter matches.
                self.check_pairs([r for r in rows if float(r["amount_ratio"]) <= 1.10 + 1e-12],
                                 data["tighter_10pct"])
                for asset in data["assets"]:
                    self.check_pairs([r for r in rows if r["asset"] == asset], data["by_fund"][asset])
        self.assertEqual(self.results["titles"]["same_day"]["hits"], 0)
        self.assertIsNone(self.results["titles"]["same_day"]["bp_per_pp"])

    def test_all_block_losses_and_intervals(self):
        expected = {(name, spec) for name in self.results for spec in ("lag2_h5", "lag2_h20", "lag5_h5")}
        self.assertEqual({(r["sample"], r["spec"]) for r in self.losses}, expected)
        for name, spec in sorted(expected):
            with self.subTest(sample=name, spec=spec):
                s = self.results[name]["forecasts"][spec]
                rows = [r for r in self.losses if (r["sample"], r["spec"]) == (name, spec)]
                blocks = [int(r["block"]) for r in rows]
                self.assertEqual(blocks, sorted(set(blocks)))
                self.assertEqual(len(rows), s["blocks"])
                self.assertTrue(all(int(r["n"]) > 0 for r in rows))
                self.assertEqual(sum(int(r["n"]) for r in rows), s["n"])
                columns = [[float(r[key + "_sse"]) for r in rows] for key in ("mean", "base", "p", "both")]
                self.assertTrue(all(isfinite(x) and x >= 0 for col in columns for x in col))
                totals = list(map(fsum, columns))
                mean, base, p, both = totals
                np.testing.assert_allclose(s["rmse_bp"], [1e4 * sqrt(x / s["n"]) for x in totals], rtol=1e-12)
                for key, new, old in (("delta_p", p, base), ("delta_interaction_vs_p", both, p),
                                      ("delta_both", both, base), ("base_vs_mean", base, mean),
                                      ("both_vs_mean", both, mean)):
                    self.assertAlmostEqual(s[key], 1 - new / old, places=12)
                b, z = columns[1], columns[3]
                if len(rows) > 1:
                    j = max(range(len(rows)), key=lambda i: b[i] - z[i])
                    self.assertAlmostEqual(s["drop_best_block"], 1 - (both - z[j]) / (base - b[j]), places=12)
                else:
                    self.assertIsNone(s["drop_best_block"])
                if len(rows) >= 10:
                    k = len(rows)
                    weights = np.random.default_rng(12132026).multinomial(k, [1 / k] * k, size=4000)
                    draws = 1 - (weights @ z) / (weights @ b)
                    np.testing.assert_allclose(s["ci95"], np.percentile(draws, [2.5, 97.5]), atol=1e-12)
                else:
                    self.assertIsNone(s["ci95"])
                folds = s["folds"]
                self.assertEqual(sum(f["test_n"] for f in folds), s["n"])
                self.assertTrue(all(f["last_due"] < f["start"] for f in folds))
                self.assertTrue(all(a["start"] < b["start"] and a["train_n"] <= b["train_n"]
                                    for a, b in zip(folds, folds[1:])))


def fixture(i):
    return dict(i=i, date=f"d{i:02}", asset="A", logf=log(100+i), rate=i/100, p=(i % 3)/10,
                controls=[i % 7], intraday=i/1000, daily=-i/1000, hit=i % 3 > 0, y=(i % 4)/100)


class V4Timing(unittest.TestCase):
    def test_positive_only_and_contemporaneous_returns(self):
        raw = [dict(asset="A", date=str(i), i=i, ratio=.2, count=1, controls={}) for i in range(1, 5)]
        fund = {("A", str(i)): (f, .05) for i, f in enumerate((100, -1, 0), 1)}
        rows, audit = v4.join(raw, fund, {"A": [(99, 100), (110, 121)]})
        self.assertEqual(audit, dict(missing=1, redemptions=1, unchanged=1, positive=1))
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["intraday"], .10)
        self.assertAlmostEqual(rows[0]["daily"], .21)
        np.testing.assert_allclose(v4.matrix(rows, ["A"])[0], [log(100), log(100)**2, .05])
        np.testing.assert_allclose(v4.matrix(rows, ["A"], True)[0, -2:], [.10, .21])

    def test_nearest_same_asset_once_with_distinct_signal(self):
        rows = [dict(fixture(i), asset=a, p=p, logf=log(f)) for i, (a, p, f) in enumerate([
            ("A", .1, 100), ("B", .2, 100), ("A", .1, 100), ("A", .4, 120), ("A", .2, 119)])]
        pairs = v4.match(rows)
        self.assertEqual(len(pairs), 1)
        self.assertEqual((pairs[0]["higher"], pairs[0]["lower"]), ("d03", "d04"))
        self.assertAlmostEqual(pairs[0]["gap_pp"], 20)
        self.assertAlmostEqual(pairs[0]["spread_bp"], -10)
        self.assertEqual(len(v4.match(rows[:4])), 1)
        self.assertEqual(v4.match(rows[:4], 1.1), [])

    def test_future_test_data_never_fits_scalers_or_regression(self):
        train = [fixture(i) for i in range(25)]
        one = v4.predict(train, [fixture(26)], ["A"])
        changed = dict(fixture(26), y=-1e6)
        future = dict(fixture(27), p=1e5, logf=1e5, rate=1e5, controls=[1e5], y=1e5)
        two = v4.predict(train, [changed, future], ["A"])
        np.testing.assert_allclose(one[0], two[0], atol=1e-12)
        varied = v4.predict(train, [dict(changed, p=.99)], ["A"])
        np.testing.assert_allclose(one[0, :2], varied[0, :2], atol=1e-12)

    def test_training_labels_mature_strictly_before_fold_and_no_partial_targets(self):
        days = [f"d{i:02}" for i in range(30)]
        bars = [(100+i, 102+i) for i in range(30)]
        rows = [fixture(i) for i in range(30)]
        # Entry at i+2 open, exit at i+6 close, so i=9 is still unavailable on d15.
        with patch.object(v4, "predict", side_effect=lambda _, test, __: np.zeros((len(test), 4))) as spy:
            scored, folds = v4.rolling(rows, {"A": bars}, days, 15, ["A"], 2, 5, 5, 1, 1)
        self.assertEqual([r["i"] for r in scored], list(range(15, 24)))
        self.assertEqual((scored[0]["entry"], scored[-1]["due"]), ("d17", "d29"))
        np.testing.assert_allclose(scored[0]["losses"], (123 / 117 - 1) ** 2)
        self.assertEqual([f["last_due"] for f in folds], ["d14", "d19"])
        for start, call in zip((15, 20), spy.call_args_list, strict=True):
            train, test, _ = call.args
            self.assertEqual([r["i"] for r in train], list(range(start-6)))
            self.assertTrue(all(start <= r["i"] < start+5 for r in test))

    def test_loss_blocks_use_sessions_not_number_of_positions(self):
        rows = [dict(fixture(i), losses=np.array([1., 2., 2., 1.]), entry="d01", due="d09")
                for i in (2, 2, 21, 22, 62)]
        s, detail = v4.summarize(rows, 2)
        self.assertEqual([r[:2] for r in detail], [[0, 3], [1, 1], [3, 1]])
        self.assertEqual((s["dates"], s["blocks"], s["delta_both"]), (4, 3, .5))
        self.assertIsNone(s["ci95"])
