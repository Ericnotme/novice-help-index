"""Check chronology and the nested design. All fixtures here are synthetic."""
import copy
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

from run_v3 import execute
from v3_model import design, events, run, walk
from v3_proxy import CONF, DAYS, numeric_snapshot, select


def fake(i, a="A"):
    d = date(2026, 8, 10) + timedelta(days=i)
    s = (i + (a == "B")) % 4
    counts = [10, 12, 15, 18]
    c = [10.] * 20 + [9., 11. if s in (1, 2) else 9.]
    return dict(i=i, asset=a, date=d.isoformat(), decision=f"{d-timedelta(days=1)}T20:00:00+08:00",
                ratio=counts[s]/100, count=counts[s], closes=c, controls={"price":float(i)},
                outcomes={h: dict(ret=0.01*(i%7-3), adverse=-.2 if s in (0, 2) else -.03,
                                  due=f"{d+timedelta(days=h-1)}T15:00:00+08:00")
                          for h in CONF["horizons"]})


class SignalTest(unittest.TestCase):
    def setUp(self):
        self.rows = [fake(i) for i in range(3)]
        self.rows[-1]["closes"][-2:] = [10., 9.8]

    def test_equal_high_counts_as_failure_but_a_prior_breakout_excludes_it(self):
        f = design(self.rows)[0]
        self.assertEqual((f["divergence"], f["rise"], f["no_high"]), (1, 1, 1))
        self.rows[-1]["closes"][-2] = 10.1
        self.assertEqual(design(self.rows)[0]["divergence"], 0)

    def test_denominator_only_and_plateau_do_not_count(self):
        self.rows[1]["count"] = 10
        self.assertEqual(design(self.rows)[0]["rise"], 0)
        self.rows[1]["count"] = 12
        self.rows[1]["ratio"] = .15
        self.assertEqual(design(self.rows)[0]["rise"], 0)

    def test_gap_never_bridged_duplicates_not_allowed(self):
        self.assertFalse(design(self.rows[:2]+[fake(3)]))
        self.assertFalse(design(self.rows[:2]+[fake(2, "B")]))
        with self.assertRaises(ValueError):
            design(self.rows+self.rows)

    def test_same_session_selection_utc_and_stale_snapshot(self):
        reports = [dict(asset="A", observed="2026-10-16T15:30:00"),
                   dict(asset="A", observed="2026-10-17T23:00:00"),
                   dict(asset="A", observed="2026-10-18T15:30:00")]
        group, skipped = select(reports[::-1])
        self.assertEqual(group["A", DAYS.index("2026-10-19")], reports[-1])
        self.assertEqual(skipped["older_than_limit"], 1)
        self.assertEqual(skipped["superseded"], 1)
        self.assertFalse(select([dict(asset="A", observed="2026-10-19T02:00:00")])[0])

    def test_no_private_text_survives_title_aggregation(self):
        t = "开户手续费是多少？"
        data = dict(details=dict(valid_posts=80, newbie_posts=18, total_posts=80,
                                 spam_posts=0, avg_sentiment=0, mom_buy_index=0, mom_sell_index=0),
                    top_newbie_posts=[dict(title=t, url="example.org/private", date="2026-12-01")])
        raw = dict(records=[dict(date="2026-12-12", timestamp="2026-12-12T15:30:00",
                                 sectors=dict(gold=data))])
        rows, counts = numeric_snapshot(json.dumps(raw).encode())
        self.assertEqual((counts["help_titles"], rows[0]["help_n"]), (1, 1))
        self.assertNotIn(t, str(rows))
        self.assertNotIn("example.org", str(rows))
        data["details"]["newbie_posts"] = 120
        with self.assertRaises(ValueError):
            numeric_snapshot(json.dumps(raw).encode())

    def test_formal_missing_never_falls_back_to_proxy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            r = execute("formal", root/"absent", root/"result")
            self.assertEqual(r["status"], "source_blocked")
            self.assertIsNone(r["primary_delta_brier"])
            self.assertFalse((root/"result/predictions.csv").exists())
            with self.assertRaises(FileExistsError):
                execute("formal", root/"absent", root/"result")


class TimeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [fake(i, a) for i in range(91) for a in ("A", "B")]

    def test_mutating_future_features_and_unseen_outcomes_does_not_change_first_prediction(self):
        original = design(self.rows)
        p, folds = walk(original, 20, CONF, False)
        self.assertEqual(folds[0]["start"], "2026-10-19")
        self.assertEqual(folds[0]["latest_train_entry"], "2026-09-28")
        self.assertLess(folds[0]["latest_label"], folds[0]["cutoff"])
        changed = copy.deepcopy(self.rows)
        for r in changed:
            if r["i"] >= 50:
                r["outcomes"][20]["adverse"] = -.8
                r["outcomes"][20]["ret"] = .8
            if r["i"] > 70:
                r["controls"]["price"] += 1e7
                r["ratio"] = .99
        q, _ = walk(design(changed), 20, CONF, False)
        for k in p[0]:
            if k.startswith(("p_", "r_")):
                self.assertEqual(p[0][k], q[0][k])
        self.assertIsNotNone(p[0]["p_divergence"])

    def test_late_training_label_excluded_missing_test_label_still_forecast(self):
        rows = copy.deepcopy(self.rows)
        rows[2*49]["outcomes"][20]["due"] = "2026-10-19T09:30:00+08:00"
        del rows[2*70]["outcomes"][20]
        p, folds = walk(design(rows), 20, CONF, False)
        self.assertEqual(folds[0]["train_n"], (50-2)*2-1)
        self.assertIsNone(p[0]["y"])
        self.assertIsNotNone(p[0]["p_base"])

    def test_no_breakouts_abstain_on_interaction_not_lower_order(self):
        rows = copy.deepcopy(self.rows)
        for r in rows:
            r["closes"] = [10.] * 22
        s, _ = run(rows, CONF)
        d = s["horizons"]["20"]["comparisons"]
        self.assertGreater(d["growth"]["n"], 0)
        self.assertIsNone(d["divergence"]["delta_brier"])
        self.assertIsNone(s["primary_delta_brier"])

    def test_formal_start_purge_and_all_horizons(self):
        rows = design([fake(i) for i in range(520)])
        for h in CONF["horizons"]:
            p, folds = walk(rows, h, CONF, True)
            self.assertEqual(folds[0]["train_dates"], 252)
            self.assertEqual(p[0]["i"], 254+h)
            self.assertTrue(all(f["latest_label"] < f["cutoff"] for f in folds))

    def test_overlay_nonoverlap_and_fees(self):
        rows = [dict(i=i, asset=a, divergence=1, date=str(i), y=0, ret=.1,
                     adverse=-.01, due="x") for i,a in [(1,"A"), (2,"B"), (5,"A"), (6,"A")]]
        r = events(rows, 5, CONF)
        self.assertEqual((r["raw_n"], r["per_asset_nonoverlap"], r["market_nonoverlap"]), (4,3,2))
        self.assertIsNone(r["mean_minus_same_day"])
        self.assertAlmostEqual(r["mean_overlay_excess_by_one_way_bps"]["10"], .25*(-.10-.001*2.1))
