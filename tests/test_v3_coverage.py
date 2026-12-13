import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.prospective_review import stamp, summarize
from tools.prospective_window import ASSETS, PROTOCOL, TZ, due_windows, missing_proxy, reconcile, write_once


class WindowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.day = dt.date(2026, 12, 12)
        self.now = stamp("2026-12-12T12:00:00+08:00")
        self.path = self.root / "jetstream/2026-12-12/early.json"

    def sample(self):
        return {
            "date_beijing": self.day.isoformat(), "pool": "early",
            "data_kind": "third_party_prospective_proxy", "run_kind": "prospective_proxy",
            "sampling_protocol": PROTOCOL, "requested_span_minutes": 5,
            "main_h2_eligible": False, "complete_proxy_window": True,
            "coverage": "observed_stream_bracketed", "window_counts": {"create": 3},
            "capture_started_at_utc": "2026-12-12T01:12:00Z",
            "capture_finished_at_utc": "2026-12-12T01:12:12Z",
            "first_event_at": "2026-12-11T23:59:55Z", "last_event_at": "2026-12-12T00:05:01Z",
            "window_start_utc": "2026-12-12T00:00:00Z", "window_end_utc": "2026-12-12T00:05:00Z",
            "exact_code_han_sample": {a: {"eligible_authors": 0, "denominator_gate": False}
                                      for a in ASSETS},
        }

    def test_boundaries(self):
        self.assertEqual(list(due_windows(stamp("2026-12-10T21:09:59+08:00"))), [])
        self.assertEqual(len(list(due_windows(stamp("2026-12-10T13:10:00Z")))), 1)
        no_due = summarize(self.root, stamp("2026-12-10T13:09:00Z"))
        self.assertIsNone(no_due["proxy_5min_complete_fraction_of_due"])
        self.assertIsNone(no_due["complete_proxy_counts"]["create"])
        with self.assertRaises(ValueError):
            list(due_windows(dt.datetime(2026, 12, 13)))

    @patch("tools.prospective_window.subprocess.run")
    def test_pilot_stops_but_primary_continues(self, run):
        now = stamp("2026-12-18T21:11:00+08:00")
        reconcile(self.root, now)
        run.assert_not_called()
        summary = summarize(self.root, now)
        self.assertEqual(summary["primary_windows_due"], 17)
        self.assertEqual(summary["proxy_5min_due"], 14)
        self.assertEqual(len(summary["proxy_5min_expired_unattempted"]), 14)
        self.assertEqual(summary["proxy_5min_attempted"], 0)
        self.assertEqual(summary["primary_complete_windows"], 0)
        self.assertIsNone(summary["primary_delta_brier"])
        receipts = {p: p.read_bytes() for p in self.root.rglob("*.json")}
        reconcile(self.root, now + dt.timedelta(seconds=30))
        self.assertEqual(receipts, {p: p.read_bytes() for p in self.root.rglob("*.json")})
        row = json.loads((self.root / "xhs-status/2026-12-10/late.json").read_text())
        self.assertTrue(row["recorded_after_beijing_day"])
        self.assertEqual(row["recorded_at"], now.isoformat())
        self.assertIsNone(row["assets"][ASSETS[0]]["eligible_authors"])

    @patch("tools.prospective_window.subprocess.run")
    def test_current_missing_then_failed_attempt_is_frozen(self, run):
        reconcile(self.root, self.now, status_only=True)
        run.assert_not_called()
        review = summarize(self.root, self.now)
        self.assertEqual(review["proxy_5min_missing_receipts"], ["2026-12-12/early"])
        self.assertEqual(review["proxy_5min_due"], 4)
        missing_proxy(self.path, self.day, "early", self.now, attempted=True)
        reconcile(self.root, self.now)
        run.assert_not_called()
        review = summarize(self.root, self.now)
        self.assertEqual(review["proxy_5min_failures"], {"collector_failed_before_evidence": 1})
        self.assertEqual(review["proxy_5min_attempted"], 1)
        self.assertEqual(review["proxy_5min_complete"], 0)
        self.assertEqual(sum(review["exact_zero_author_windows_by_asset"].values()), 0)

    @patch("tools.prospective_window.subprocess.run")
    def test_reconcile_only_attempts_open_receipts_for_today(self, run):
        reconcile(self.root, self.now)
        args = run.call_args.args[0]
        self.assertEqual(args[args.index("--date") + 1], "2026-12-12")
        self.assertEqual(args[args.index("--pool") + 1], "early")
        reconcile(self.root, self.now)
        run.assert_called_once()

    def test_late_capture_and_private_cells(self):
        row = self.sample()
        row["exact_code_han_sample"][ASSETS[1]]["eligible_authors"] = None
        write_once(self.path, row)
        write_once(self.root / "jetstream/2026-12-10/early-calibration-5m.json",
                   {"run_kind": "calibration"})
        old = summarize(self.root, stamp("2026-12-12T01:11:00Z"))
        self.assertEqual(old["proxy_5min_complete"], 0)
        review = summarize(self.root, self.now)
        self.assertEqual(review["calibration_windows"], 1)
        self.assertEqual(review["proxy_5min_complete_fraction_of_due"], .25)
        self.assertEqual(sum(review["exact_zero_author_windows_by_asset"].values()), 4)
        self.assertEqual(review["proxy_start_minus_schedule_seconds"], {"2026-12-12/early": 120})
        self.assertEqual(sum(review["eligible_windows_by_asset"].values()), 0)

    def test_cross_day_receipt_cannot_claim_success(self):
        row = self.sample()
        row["capture_finished_at_utc"] = "2026-12-12T16:01:00Z"
        write_once(self.path, row)
        with self.assertRaisesRegex(ValueError, "invalid completion"):
            summarize(self.root, self.now + dt.timedelta(days=1))

    def test_reject_incorrect_ledger_kind(self):
        row = self.sample()
        row["main_h2_eligible"] = True
        write_once(self.path, row)
        with self.assertRaisesRegex(ValueError, "wrong proxy"):
            summarize(self.root, self.now)


if __name__ == "__main__":
    unittest.main()
