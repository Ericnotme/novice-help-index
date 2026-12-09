import csv
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from confirm import friction_check, price_check, run


class ConfirmationTest(unittest.TestCase):
    def test_only_closed_earlier_prices_count(self):
        day = date(2026, 2, 1)
        days = [day - timedelta(days=i) for i in range(21, -2, -1)]
        quotes = [(100, 5)] * 20 + [(90, 8), (200, 8), (40, 1)]
        prior = price_check((days, quotes), day)
        self.assertEqual(prior["break_20d_low"], 1)
        self.assertEqual(prior["high_volume_stall"], 0)
        self.assertEqual(prior, price_check((days[:21], quotes[:21]), day))
        self.assertEqual(price_check((days[:4], quotes[:4]), day)["price_state"], "stale")
        self.assertEqual(price_check((days[-3:], quotes[-3:]), day)["price_state"], "insufficient_history")

    def test_amount_and_stall_are_separate(self):
        day = date(2026, 2, 10)
        days = [day - timedelta(days=i) for i in range(21, 0, -1)]
        result = price_check((days, [(100, 7)] * 20 + [(100.2, 14)]), day)
        self.assertEqual((result["high_volume_stall"], result["break_20d_low"]), (1, 0))

    def test_friction_requires_correct_instrument_prior_observations_and_release(self):
        d = date(2026, 3, 1)
        kind = "cn_etf_premium"
        rows = [(d - timedelta(days=i), d - timedelta(days=i), 0.005) for i in range(23, 2, -1)]
        rows += [(d - timedelta(days=2), d - timedelta(days=2), 0.02)]
        series = {("LOCAL_ETF", kind): rows}
        scopes = {"LOCAL_ETF": kind, "UNDERLYING": "perpetual_funding_8h"}
        expected = friction_check(d, "LOCAL_ETF", series, scopes, True)
        self.assertEqual(expected["friction_state"], "high")
        rows.extend([(d - timedelta(days=1), d, -0.5), (d, d + timedelta(days=2), -0.5)])
        self.assertEqual(friction_check(d, "LOCAL_ETF", series, scopes, True), expected)
        self.assertEqual(friction_check(d, "OTHER", series, scopes, True)["friction_state"], "unverified_scope")
        self.assertEqual(friction_check(d, "UNDERLYING", series, scopes, True)["friction_state"], "no_asof_observation")
        self.assertEqual(friction_check(d, "LOCAL_ETF", series, scopes, False)["friction_state"], "no_feed")

    def test_confirmation_follows_the_spike(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            index = d / "index.csv"
            prices = d / "prices.csv"
            result = d / "confirm.csv"
            index.write_text("date,asset,market,signal_state\n2026-01-22,A,CN,spike\n2026-01-24,A,CN,quiet\n2026-01-29,A,CN,quiet\n", encoding="utf-8")
            quotes = ["date,asset,close,volume"] + [
                f"2026-01-{i:02},A,{100 if i < 21 else 100 - (i-20)},5" for i in range(1, 30)]
            prices.write_text("\n".join(quotes) + "\n", encoding="utf-8")
            run(index, prices, result)
            with result.open() as f:
                out = list(csv.DictReader(f))
            self.assertEqual([r["assessment"] for r in out],
                             ["await_post_spike_quote", "spike_and_price", "no_observed_spike"])


if __name__ == "__main__":
    unittest.main()
