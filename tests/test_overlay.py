import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from overlay import TRIGGER, observations, price_panel, simulate


def sample():
    start = date(2025, 1, 6)  # Monday
    days = [start + timedelta(days=k) for k in range(45)]
    sessions = [d for d in days if d.weekday() < 5]
    history = {d: ("no_observed_spike", None) for d in days}
    prices = {name: {d: (100.0, 100.0) for d in sessions} for name in ["A", "B"]}
    return start, days, sessions, history, prices


class TestOverlay(unittest.TestCase):
    def test_weekend_trigger_next_open_once_and_exit_after_20(self):
        start, days, sessions, history, prices = sample()
        spike = days[1]
        for i in [5, 6, 7]:
            history[days[i]] = TRIGGER, spike
        rows, summary = simulate(history, prices, "A", "B", start, 10)
        actions = [(r["date"], r["action"]) for r in rows if r["action"] != "hold"]
        self.assertEqual(actions, [(str(sessions[0]), "initial_buy"), (str(sessions[5]), "reduce"),
                                   (str(sessions[25]), "restore")])
        self.assertEqual(rows[5]["confirmation_date"], str(days[5]))
        self.assertAlmostEqual(rows[5]["close_weight"], .75)
        self.assertAlmostEqual(rows[25]["close_weight"], 1)
        self.assertEqual(summary["reductions"], 1)
        self.assertLess(summary["excess_vs_asset"], 0)
        self.assertAlmostEqual(1 - rows[-1]["nav"], summary["cost_in_initial_wealth"])
        self.assertAlmostEqual(rows[-1]["asset_hold_nav"], 1 / 1.001)

    def test_price_gaps_and_missed_upside(self):
        start, days, sessions, history, prices = sample()
        history[days[3]] = TRIGGER, days[0]
        entry = sessions[4]
        for d in sessions:
            if d >= entry:
                prices["A"][d] = (110., 121.) if d == entry else (121., 121.)
        rows, summary = simulate(history, prices, "A", "B", start, 0)
        # Initial 10% overnight gap was fully held; reduced position then misses
        # a quarter of the next 10% intraday move, or 2.75% of inception capital.
        self.assertAlmostEqual(rows[4]["nav"], 1.1825)
        self.assertAlmostEqual(summary["missed_up_moves"], .0275)
        self.assertAlmostEqual(summary["avoided_down_moves"], 0)
        self.assertAlmostEqual(summary["excess_vs_asset"], -.0275)

    def test_no_triple_confirmation_no_action(self):
        start, days, _, history, prices = sample()
        history[days[2]] = "spike_and_price", None
        rows, summary = simulate(history, prices, "A", "B", start, 10)
        self.assertEqual(summary["reductions"], 0)
        self.assertAlmostEqual(summary["excess_vs_asset"], 0)
        self.assertTrue(all(r["nav"] == r["asset_hold_nav"] for r in rows))

    def test_missing_calendar_cutoff_rejected(self):
        start, days, _, history, prices = sample()
        del history[days[5]]
        with self.assertRaisesRegex(ValueError, "Missing confirmation date"):
            simulate(history, prices, "A", "B", start, 10)

    def test_future_confirmation_cannot_change_past(self):
        start, days, _, history, prices = sample()
        base_rows, _ = simulate(history, prices, "A", "B", start, 10)
        history[days[6]] = TRIGGER, days[1]
        rows, _ = simulate(history, prices, "A", "B", start, 10)
        self.assertEqual([r for r in rows if r["date"] <= str(days[6])],
                         [r for r in base_rows if r["date"] <= str(days[6])])

    def test_invalid_asof_and_cross_market(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "confirm.csv")
            fields = ["asset", "date", "market", "assessment", "recent_spike_date",
                      "price_asof", "friction_asof"]
            with path.open("w") as handle:
                writer = csv.writer(handle)
                writer.writerow(fields)
                writer.writerow(["A", "2025-01-09", "X", TRIGGER, "2025-01-07",
                                 "2025-01-09", "2025-01-08"])
            with self.assertRaisesRegex(ValueError, "timestamps"):
                observations(path, "A", "B", "X")
            path.write_text("asset,date,market,assessment\nA,2025-01-10,X,signal_unknown\n"
                            "B,2025-01-10,Y,signal_unknown\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "same market"):
                observations(path, "A", "B", None)

    def test_missing_benchmark_quote_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "prices.csv")
            path.write_text("asset,date,open,close,volume\nA,2025-01-10,1,1,10\n"
                            "B,2025-01-10,1,1,10\nA,2025-01-13,1,1,10\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "complete identical"):
                price_panel(path, "A", "B", date(2025, 1, 10))


if __name__ == "__main__":
    unittest.main()
