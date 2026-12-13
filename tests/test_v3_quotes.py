"""Validate quote handling offline using small synthetic bars."""
import json
import unittest
from decimal import Decimal
from unittest.mock import patch

from experiments import v3_quotes as q


class QuoteChecks(unittest.TestCase):
    def setUp(self):
        self.bars = [[day, "1.230", "1.240", "1.250", "1.210", "127.000"] for day in q.DAYS]

    def parse(self):
        item = {"qt": {"sh513100": ["1", "", "513100"]}, "qfqday": self.bars}
        payload = json.dumps({"code": 0, "data": {"sh513100": item}})
        return q.parse_bars(payload, "513100", "qfqday")

    def test_sse_calendar_and_quote_order(self):
        self.assertEqual(len(q.DAYS), 151)
        self.assertEqual(q.DAYS[0], "2026-05-06")
        self.assertEqual(q.DAYS[-1], "2026-12-11")
        self.assertNotIn("2026-10-01", q.DAYS)
        self.assertEqual(self.parse()[q.DAYS[0]][1], Decimal("1.240"))

    def test_missing_and_duplicate_bars(self):
        self.bars.pop()
        with self.assertRaises(ValueError):
            self.parse()
        self.bars.append(self.bars[-1])
        with self.assertRaises(ValueError):
            self.parse()

    def test_inconsistent_prices_or_volume(self):
        for field, value in [(1, "NaN"), (3, "0.8"), (4, "1.60"), (5, "0")]:
            with self.subTest(field=field):
                previous = self.bars[0][field]
                self.bars[0][field] = value
                with self.assertRaises(ValueError):
                    self.parse()
                self.bars[0][field] = previous

    def test_adjustment_audit(self):
        adjusted = self.parse()
        self.bars[0][1] = "1.220"
        original = self.parse()
        with patch.object(q, "download", side_effect=[(adjusted, {}), (original, {})]):
            _, _, info = q.fetch("513100")
        self.assertEqual(info["differing_dates"], [q.DAYS[0]])
        self.assertEqual(info["differences_since_2026_08_04"], 0)
        self.bars[0][5] = "1"
        with patch.object(q, "download", side_effect=[(adjusted, {}), (self.parse(), {})]):
            with self.assertRaises(ValueError):
                q.fetch("513100")
