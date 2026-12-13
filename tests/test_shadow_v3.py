import json
import math
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import unittest

from shadow_v3 import SH, SECTORS, MODEL, replay, seal, price_terms, dot


class FrozenContentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.at = datetime(2027, 1, 1, 7, tzinfo=SH)
        self.snapshot = {"fetched_at": self.at.isoformat(),
                         "timestamp": (self.at-timedelta(hours=8)).isoformat()}
        self.raw = {"sectors": {s: {"index": 22, "ignore": "PRIVATE",
                    "details": dict(valid_posts=50, newbie_posts=10, pure_newbie=2, spam_posts=5,
                                    total_posts=55, avg_sentiment=32, mom_buy_index=25, mom_sell_index=5)}
                    for s in SECTORS}}
        self.sessions = [(self.at + timedelta(days=i, hours=2, minutes=30),
                          self.at + timedelta(days=i, hours=8)) for i in range(-21, 21)]
        self.quotes = {s: {o.date(): dict(close=95., open=100., volume=15., available_at=c)
                            for o, c in self.sessions} for s in (*SECTORS, "market")}

    def receipt(self):
        self.assertTrue(seal(self.raw, self.snapshot, self.root))
        return json.loads((self.root/"2027-01-01.json").read_text())

    def test_content_only_and_first_seen(self):
        row = self.receipt()
        self.assertNotIn("PRIVATE", json.dumps(row))
        self.assertNotIn("newbie_posts", json.dumps(row))
        self.assertFalse(row["main_h2_eligible"])
        self.raw["sectors"]["gold"]["index"] = 1
        self.assertFalse(seal(self.raw, self.snapshot, self.root))
        self.assertEqual(row, json.loads((self.root/"2027-01-01.json").read_text()))

    def test_same_quote_history_unchanged_when_outcome_changes(self):
        row = self.receipt()
        result, _ = replay([row], self.sessions, self.quotes, self.sessions[-1][1])
        self.assertEqual(len(result), 4)
        self.quotes["gold"][self.sessions[40][0].date()]["close"] = 85.
        new, _ = replay([row], self.sessions, self.quotes, self.sessions[-1][1])
        self.assertEqual(sum(x["y"] for x in new), 1)
        self.assertEqual(sum(x["y"] for x in result), 0)
        self.assertEqual([x["pred_p2"] for x in new], [x["pred_p2"] for x in result])
        model = json.loads(MODEL.read_text())
        terms = price_terms([95.]*21, [15.]*21, [95.]*21)
        # Every coefficient enters once. Verify against an explicit raw feature vector.
        self.assertEqual(set(terms), set(range(1,8)) | set(range(12,19)))
        x = [0., 0., 0., 0., 1., 0., 0., math.log1p(50), 32, 25, 5]
        v = [1.] + x + [k*k for k in x] + [1., 0., 0., 5/55, 22., 2/50]
        z = dot(model, "plus_residual", dict(enumerate(v)))
        self.assertAlmostEqual(new[1]["pred_p2"], 1/(1+math.exp(-z)))

    def test_pending_and_missing_never_zero(self):
        row = self.receipt()
        pending, reasons = replay([row], self.sessions, self.quotes, self.sessions[39][1])
        self.assertFalse(pending)
        self.assertEqual(reasons, {"pending_outcome": 1})
        del self.quotes["gold"][self.at.date()]
        lost, reasons = replay([row], self.sessions, self.quotes, self.sessions[-1][1])
        self.assertFalse(lost)
        self.assertEqual(reasons, {"unusable_outcome": 1})

    def test_source_clock_and_quote_vintage(self):
        bad = dict(self.snapshot, timestamp=(self.at+timedelta(seconds=1)).isoformat())
        with self.assertRaises(ValueError):
            seal(self.raw, bad, self.root)
        self.quotes["gold"][self.sessions[20][0].date()]["available_at"] = self.at+timedelta(minutes=1)
        self.assertEqual(replay([self.receipt()], self.sessions, self.quotes, self.sessions[-1][1]),
                         ([], {"late_pricing_history": 1}))

    def test_wrong_lock_rejected(self):
        row = dict(self.receipt(), model_sha256="wrong")
        with self.assertRaises(ValueError):
            replay([row], self.sessions, self.quotes, self.sessions[-1][1])
