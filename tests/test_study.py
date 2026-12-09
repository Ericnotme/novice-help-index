import unittest
from datetime import date, timedelta

from event_study import study


class EventStudyTest(unittest.TestCase):
    def setUp(self):
        # Mon-Fri calendar with enough pre-event and future bars.
        dates = (date(2024, 1, 1) + timedelta(days=i) for i in range(115))
        self.days = [d.isoformat() for d in dates if d.weekday() < 5]
        self.calendar = [{"date": d, "market": m} for m in ("CN", "US") for d in self.days]
        self.prices = [dict(date=day, asset=s, open="100", close="100", volume="1000")
                       for s in ("A", "B", "C", "D") for day in self.days]
        self.saturday = "2024-02-03"
        self.entry = "2024-02-05"
        self.exit = self.days[self.days.index(self.entry) + 19]

    def index(self, day=None):
        day = day or self.saturday
        return [dict(date=day, market=m, asset=s, spike=f, signal_state=state, purity=".52")
                for s, m, f, state in (("A", "CN", "1", "spike"), ("B", "CN", "0", "quiet"),
                                       ("C", "CN", "0", "quiet"), ("D", "US", "0", "quiet"))]

    def bar(self, symbol, day):
        return next(r for r in self.prices if (r["asset"], r["date"]) == (symbol, day))

    def test_weekend_and_units(self):
        self.bar("A", self.entry)["open"] = "120"
        self.bar("A", self.exit)["close"] = "108"
        pairs, _, summary = study(self.index(), self.prices, self.calendar)
        self.assertEqual((pairs[0]["entry_session"], pairs[0]["exit_session"], pairs[0]["control"]),
                         (self.entry, self.exit, "B"))
        self.assertAlmostEqual(summary["mean_difference"], -.10)
        self.assertEqual(summary["underperform_share"], 1)

    def test_missing_chosen_exit_keeps_pair(self):
        self.prices.remove(self.bar("B", self.exit))
        pairs, _, summary = study(self.index(), self.prices, self.calendar)
        self.assertEqual(pairs[0]["control"], "B")
        self.assertEqual(pairs[0]["status"], "control:missing_exit")
        self.assertEqual(summary["censored_pairs"], 1)
        self.assertIsNone(summary["mean_difference"])

    def test_truncated_sample_retains_selection(self):
        ix = self.index()
        prices = [r for r in self.prices if r["date"] < self.entry]
        pairs, _, summary = study(ix, prices)
        self.assertEqual(pairs[0]["control"], "B")
        self.assertEqual(summary["matched_pairs"], 1)
        self.assertEqual(summary["settled_pairs"], 0)

    def test_controls_must_be_quiet_and_same_market(self):
        index = self.index()
        index[1]["signal_state"] = "elevated"
        index[2]["spike"] = ""
        index[2]["signal_state"] = "insufficient"
        pairs, events, _ = study(index, self.prices, self.calendar)
        self.assertFalse(pairs)
        self.assertEqual(events[0]["status"], "no_available_quiet_peer")

    def test_volume_caliper_and_no_signal_day_lookahead(self):
        for row in self.prices:
            if row["asset"] == "B":
                row["volume"] = "9000"
        self.bar("C", "2024-02-02")["close"] = "160"
        pairs, _, _ = study(self.index("2024-02-02"), self.prices, self.calendar)
        self.assertEqual(pairs[0]["control"], "C")
        self.assertEqual(pairs[0]["control_prior_return20"], 0)

    def test_volume_spike_ratio_caliper(self):
        for row in self.prices:
            if row["asset"] == "B" and "2024-01-29" <= row["date"] <= "2024-02-02":
                row["volume"] = "2200"
        pairs, _, _ = study(self.index(), self.prices, self.calendar)
        self.assertEqual(pairs[0]["control"], "C")

    def test_no_reuse_as_either_leg_before_exit(self):
        second = self.index("2024-02-04")
        second[0].update(spike="0", signal_state="quiet")
        second[1].update(spike="1", signal_state="spike")
        reopened = self.index(self.exit)
        _, events, summary = study(self.index() + second + reopened, self.prices, self.calendar)
        self.assertEqual([e["status"] for e in events], ["matched", "reserved_asset", "matched"])
        self.assertEqual(summary["matched_pairs"], 2)

    def test_blank_bar_or_suspension_does_not_create_profit(self):
        self.bar("A", self.entry)["volume"] = "0"
        pairs, _, summary = study(self.index(), self.prices, self.calendar)
        self.assertEqual(pairs[0]["status"], "asset:unconfirmed_entry_volume")
        self.assertEqual(summary["settled_pairs"], 0)

    def test_duplicate_price_rejected(self):
        ix = self.index()
        with self.assertRaisesRegex(ValueError, "Repeated price"):
            study(ix, self.prices + self.prices[:1], self.calendar)


if __name__ == "__main__":
    unittest.main()
