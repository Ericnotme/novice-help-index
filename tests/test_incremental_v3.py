"""Synthetic counterexamples are pipeline checks, never market evidence."""
import copy
import json
import tempfile
import unittest
from datetime import date, datetime

from pathlib import Path
import numpy as np

from evaluate_incremental_v3 import evaluate, NET
from run_incremental_v3 import check_reviews, run
from tests.test_evaluate_incremental import CFG, AS_OF, TZ, fixture
from v2_dataset import get_control, prepare_controls
from experiments.money_proxy.operations import OPERATIONS


NAMES = ("return1", "attention", NET)


def sample(n=130):
    return [dict(r, return1=r["returns"], **{NET: .1}) for r in fixture(n)]


def remeasure():
    data = sample(300)
    rng = np.random.default_rng(20261213)
    for i, r in enumerate(data):
        if i % 3 == 0:
            x = int(rng.integers(-2, 3))
        h = 10 + 10*x*x
        r.update(return1=x/10, attention=0, y=int(abs(x)==2), h_early=h,
                 h_late=h, n_early=100, n_late=100, purity=h/100)
    return evaluate(data, NAMES, as_of=AS_OF, cfg=CFG)[0]["standard"]


class TestResearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = sample()
        cls.rep, cls.ledgers = evaluate(cls.rows, NAMES, as_of=AS_OF, cfg=CFG)

    def test_planted_and_crossfit(self):
        for arm in ("standard", "forward_crossfit"):
            s = self.rep[arm]
            self.assertGreater(s["contrasts"]["primary"]["delta_brier"], .04)
            self.assertEqual(s["contrasts"]["strong"]["n"], s["matured_n"])
            self.assertTrue(all(p["last_train_label_at"] < p["fit_cutoff"] <= p["decision_at"]
                                for p in self.ledgers[arm]))
        self.assertEqual(self.rep["forward_crossfit"]["folds"][0]["status"],
                         "insufficient_after_common_warmup")
        self.assertFalse(self.rep["independent_value_established"])
        self.assertFalse(self.rep["trading_enabled"])
        json.dumps(self.rep, allow_nan=False)

    def test_predictable_nonlinear_transform_is_not_new_information(self):
        s = remeasure()
        self.assertGreater(s["contrasts"]["primary"]["delta_brier"], .10)
        self.assertEqual(s["contrasts"]["orthogonal"]["delta_brier"], 0)
        self.assertFalse(s["diagnostics"]["orthogonal_robust"])

    def test_future_outcome_and_features_never_change_earlier_forecasts(self):
        rows = copy.deepcopy(self.rows)
        for r in rows[-30:]:
            r.update(return1=1000, y=1-r["y"])
        _, new = evaluate(rows, NAMES, as_of=AS_OF, cfg=CFG)
        for key in self.ledgers:
            self.assertEqual([r for r in self.ledgers[key] if r["fold"] < 3],
                             [r for r in new[key] if r["fold"] < 3])

    def test_missing_sentiment_and_pending_excluded_on_same_rows(self):
        rows = copy.deepcopy(self.rows)
        rows[-1][NET] = ""
        rows[-2].update(y=None, label_reason="pending_horizon", label_due_at="2027-01-01T15:00:00+08:00")
        r, p = evaluate(rows, NAMES, as_of=AS_OF, cfg=CFG)
        self.assertEqual(r["row_audit"]["excluded_missing_or_nonfinite_controls"], 1)
        self.assertEqual(r["standard"]["pending_or_censored"], 1)
        self.assertEqual(len(p["standard"]), len(self.ledgers["standard"])-1)
        self.assertIsNone(p["standard"][-1]["y"])
        for arm in ("p0", "p2", "strong", "strong_r", "novel"):
            self.assertEqual(r["standard"]["metrics"][arm]["n"], len(p["standard"])-1)

    def test_invalid_net(self):
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluate([dict(self.rows[0], **{NET: 1.09})], NAMES, as_of=AS_OF, cfg=CFG)
        with self.assertRaises(ValueError):
            evaluate(self.rows, NAMES[:-1], as_of=AS_OF, cfg=CFG)

    def test_ingested_later_than_decision(self):
        record = dict(asset="A", feature=NET, date="2025-03-01", source="fixture", value=".2",
                      available_at="2025-03-01T18:00:00+08:00", ingested_at="2025-03-02T09:00:00+08:00")
        data = prepare_controls([record], {"A"}, {NET}, AS_OF, TZ)
        missing = get_control(data, "A", NET, date(2025, 3, 1), datetime(2025, 3, 1, 23, tzinfo=TZ), 0)
        self.assertEqual(missing, (None, None))

    def test_review_flag_alone_is_insufficient(self):
        with self.assertRaises(ValueError):
            check_reviews(dict(classifier_version="v", review_date="2025-01-01",
                               eligible_for_real_gate=True, dataset_kind="real"), "v")

    def test_no_data_never_becomes_a_score_or_overwritten(self):
        with tempfile.TemporaryDirectory() as root:
            source, out = Path(root)/"src", Path(root)/"out"
            self.assertEqual(run(source, out), 2)
            result = json.loads((out/"report.json").read_text())
            self.assertIsNone(result["primary_delta_brier"])
            self.assertEqual(result["matured_predictions"], 0)
            with self.assertRaises(FileExistsError):
                run(source, out)

    def test_operations_marker(self):
        for question in ("how do i open an account?", "how long do funds take to settle?",
                         "what is the minimum deposit?", "when does the market open?"):
            self.assertTrue(OPERATIONS.search(question))
        for question in ("should i buy now?", "i am new to investing", "will stocks rise?"):
            self.assertFalse(OPERATIONS.search(question))
