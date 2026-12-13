"""No external data needed for the v3 third-party recheck tests."""
from datetime import date, timedelta
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.third_party_proxy import run_v3_recheck as experiment


class ProxyRecheckTests(unittest.TestCase):
    def test_changed_inputs_stop_comparison(self):
        with TemporaryDirectory() as d:
            Path(d, "mom_public_aggregates.csv").write_text("different")
            with self.assertRaisesRegex(ValueError, "Changed snapshot"):
                experiment.snapshot(Path(d))

    def test_lag_is_calendar_based_and_synchronized(self):
        sessions = np.array([40, 20, 40, 20])
        sectors = np.array(["a", "b", "b", "a"])
        values = np.array([400, 21, 401, 20])
        delayed = experiment.lagged(values, sectors, sessions, sessions == 40)
        np.testing.assert_array_equal(delayed, [20, 21])
        with self.assertRaises(KeyError):
            experiment.lagged(values, sectors, sessions, sessions == 20)

    def test_circular_shifts_preserve_daily_vectors_and_exclude_identity(self):
        sessions = np.array([2, 1, 3, 1, 2, 3])
        sectors = np.array(["b", "a", "b", "b", "a", "a"])
        values = np.array([21, 10, 31, 11, 20, 30])
        offsets = list(experiment.circular_shifts(values, sectors, sessions))
        self.assertEqual(len(offsets), 2)
        np.testing.assert_array_equal(offsets[0], [11, 30, 21, 31, 10, 20])
        np.testing.assert_array_equal(offsets[1], [31, 20, 11, 21, 30, 10])
        with self.assertRaises(ValueError):
            list(experiment.circular_shifts(values[:-1], sectors[:-1], sessions[:-1]))

    def test_next_open_and_future_price_separation(self):
        dates = [date(2026, 7, 1) + timedelta(days=i) for i in range(160)]
        days = [d.isoformat() for d in dates if d.weekday() < 5]
        quotes = [dict(sector=s, date=d, adjusted_open=1, adjusted_close=1, volume=10)
                  for s in (*experiment.SECTORS, "market") for d in days]
        # 16:00 UTC on Friday and Sunday both map to Monday. Latest wins.
        records = [dict(date=d, timestamp=d+"T16:00:00", sector="gold", valid_posts=10,
                        pure_newbie=h, spam_posts=2, total_posts=12, newbie_posts=5, index=20,
                        avg_sentiment=30, mom_buy_index=10, mom_sell_index=10)
                   for d, h in [("2026-08-07", 1), ("2026-08-09", 2), ("2026-10-18", 3)]]
        x, y, ratio, _, sessions, _, _ = experiment.build_panel(records, quotes)
        self.assertEqual([days[i] for i in sessions], ["2026-08-10", "2026-10-19"])
        np.testing.assert_allclose(ratio, [.2, .3])
        for q in quotes:
            if q["sector"] == "gold" and q["date"] == "2026-10-19":
                q["adjusted_close"] = .8
        changed, labels, *_ = experiment.build_panel(records, quotes)
        np.testing.assert_array_equal(x, changed)
        np.testing.assert_array_equal(y, [0, 0])
        np.testing.assert_array_equal(labels, [0, 1])

    def test_old_split_is_exploratory_only(self):
        report = json.loads((experiment.ROOT / "reports/2026-12-13-cn-proxy-v3.json").read_text())
        self.assertFalse(report["new_blind_test"])
        self.assertFalse(report["main_h2_eligible"])
        self.assertIsNone(report["confidence_interval"])
        self.assertIsNone(report["p_value"])
        self.assertEqual(report["split"]["test"]["session_dates"], 18)
        shifts = report["post_hoc_diagnostics_only"]["training_residual_synchronized_circular_shifts"]
        self.assertTrue(shifts["test_residuals_unchanged"])
        self.assertEqual(shifts["nonzero_shifts"], report["split"]["train"]["session_dates"]-1)
        self.assertEqual(shifts["at_least_observed_delta_brier"], 4)
        self.assertLess(shifts["median"], report["paired"]["plus_residual"]["delta_brier"])
        self.assertGreater(shifts["max"], report["paired"]["plus_residual"]["delta_brier"])
        total = sum(r["n"] * r["delta_brier"] for r in report["residual_by_sector"].values())
        self.assertAlmostEqual(total/72, report["paired"]["plus_residual"]["delta_brier"])
