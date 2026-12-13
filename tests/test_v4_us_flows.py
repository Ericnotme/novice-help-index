"""Offline tests of issuer share-flow construction (no real data in these fixtures)."""
from decimal import Decimal
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from experiments import v4_us_flows as u


class USFlowTest(unittest.TestCase):
    def test_change_times_same_close_nav_and_prior_shares_denominator(self):
        bars, _, _ = u.normalise("IVV", [
            ("2010-10-04", 950000, 100, None),
            ("2010-10-01", 1050000, 103, None),
            (u.WARMUP, 1000000, 102, None)])
        first, second = list(u.flow_rows("IVV", bars))
        self.assertEqual(first[0], "2010-10-01")
        self.assertEqual(Decimal(first[4]), 5150000)
        self.assertEqual(Decimal(first[5]), Decimal("0.05"))
        self.assertEqual(Decimal(second[4]), -10000000)
        self.assertAlmostEqual(float(second[5]), -100000 / 1050000)

    def test_inconsistent_aum_censors_two_legs(self):
        bars, _, invalid = u.normalise("SPY", [
            (u.WARMUP, 1000000, 110, 110000000),
            ("2010-10-01", 800000, 111, 111000000),
            ("2010-10-04", 1000000, 112, 112000000),
            ("2010-10-05", 1000000, 113, 113000000)])
        self.assertEqual(invalid, ["2010-10-01"])
        rows = list(u.flow_rows("SPY", bars))
        self.assertEqual([r[4] for r in rows], ["", "", "0.000000"])

    def test_non_session_change_not_lost(self):
        bars, excluded, _ = u.normalise("SPY", [
            (u.WARMUP, 1000000, 50, 50000000),
            ("2012-10-29", 1050000, 51, 53550000),
            ("2012-10-31", 1050000, 52, 54600000)])
        self.assertEqual(excluded, ["2012-10-29"])
        self.assertEqual(list(u.flow_rows("SPY", bars))[0][4], "2600000.000000")

    def test_bad_values_split_duplicates(self):
        for shares in [0, -100, 1.1, "NaN"]:
            with self.assertRaises(ValueError):
                u.normalise("IVV", [("2016-01-04", shares, 80, None)])
        with self.assertRaises(ValueError):
            u.normalise("IVV", [("2016-01-04", 1000000, 80, None)] * 2)
        for new in (1000001, 2000000):
            bars, _, _ = u.normalise("IVV", [(u.WARMUP, 1000000, 100, None),
                                               ("2010-10-01", new, 50, None)])
            with self.assertRaises(ValueError):
                list(u.flow_rows("IVV", bars))

    def test_revised_response_does_not_replace_frozen_output(self):
        with TemporaryDirectory() as name:
            with self.assertRaises(ValueError):
                u.save(Path(name), b"changed", {}, "0" * 64)
            self.assertEqual(list(Path(name).iterdir()), [])

    def test_wrong_or_missing_issuer_sheet(self):
        for raw in (b"", b"iShares Core S&P 500 ETF"):
            with self.assertRaises(ValueError):
                list(u.ivv_rows(raw))
