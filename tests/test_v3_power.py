"""Power planning fixtures are deliberately synthetic, never investment evidence."""
import json
import unittest
from datetime import date, timedelta

import numpy as np

from v3_power import _days, _episodes, _inner_lower, plan_power


def sample(days=180):
    return [dict(trade_date=(date(2001, 1, 1)+timedelta(days=i)).isoformat(),
                 asset=str(asset), y=int(i % 5 == 0), pred_p0=.2,
                 pred_p2=.2+(i % 7)*.001)
            for i in range(days) for asset in range(1+i % 3)]


SMALL = dict(blocks=(4, 7), paths=160, draws=160, delta=.01,
             start_days=80, step_days=7, max_days=115, event_gap=4,
             min_events=10, min_dev_blocks=5, min_dev_events=5)


class PowerTests(unittest.TestCase):
    def test_strictly_development_and_paired(self):
        good = sample(1)[0]
        for patch in (dict(y=None), dict(pred_p0=float("nan")), dict(pred_p2=1.01),
                      dict(asset=""), dict(phase="blind_B"), dict(trade_date="20010101")):
            with self.assertRaises(ValueError):
                plan_power([{**good, **patch}])
        with self.assertRaises(ValueError):
            plan_power([good, good])

    def test_no_inference_when_sparse_or_degenerate(self):
        for rows in ([], sample(599), [{**r, "y": 0} for r in sample(600)],
                     [{**r, "pred_p2": .2} for r in sample(600)]):
            answer = plan_power(rows)
            self.assertEqual(answer["status"], "insufficient_development_data")
            self.assertIsNone(answer["a_days"])
            self.assertIsNone(answer["b_days"])
            self.assertEqual(answer["by_block"], {})
            json.dumps(answer, allow_nan=False)

    def test_heterogeneous_days_and_event_decluster(self):
        records = sample(12)
        sums, sizes, flags = _days(reversed(records))
        self.assertEqual(sizes.tolist(), [1, 2, 3]*4)
        expected = np.mean([(r["y"]-r["pred_p0"])**2 -
                            (r["y"]-r["pred_p2"])**2 for r in records])
        self.assertAlmostEqual(sums.sum()/sizes.sum(), expected)
        self.assertEqual(int(flags.sum()), 3)
        counts = list(_episodes(flags[:, None], [5, 10, 11], 10))
        self.assertEqual([int(c[0]) for c in counts], [1, 1, 2])

    def test_sparse_bootstrap_matches_literal_date_resampling(self):
        rng = np.random.default_rng(100)
        sums = rng.normal(size=(13, 4))
        counts = rng.integers(1, 6, size=sums.shape)
        prefix = lambda x: np.vstack((np.zeros((1,4)), np.cumsum(x, axis=0)))
        for length in (12, 13):
            block, draws, seed = 4, 101, 12
            rng = np.random.default_rng(seed+block)
            means = []
            for _ in range(draws):
                starts = rng.integers(0, length-block+1, size=(length+block-1)//block)
                ix = (starts[:, None]+np.arange(block)).ravel()[:length]
                means.append(sums[ix].sum(axis=0)/counts[ix].sum(axis=0))
            expected = np.quantile(means, .025, axis=0)
            got = _inner_lower(prefix(sums), prefix(counts), length, block, draws, seed)
            np.testing.assert_allclose(got, expected, atol=1e-14)
            shifted = _inner_lower(prefix(sums+.001*counts), prefix(counts),
                                   length, block, draws, seed)
            np.testing.assert_allclose(shifted, expected+.001, atol=1e-14)

    def test_plans_only_first_common_passing_length(self):
        result = plan_power(sample(), **SMALL)
        self.assertEqual(result, plan_power(reversed(sample()), **SMALL))
        self.assertEqual(result["status"], "planned")
        eligible = None
        for block in result["by_block"].values():
            passing = []
            for c in block["curve"]:
                expected = (c["false_positive_rate"] <= .05 and c["power"] >= .80
                            and c["expected_nonoverlapping_events"] >= SMALL["min_events"])
                self.assertEqual(c["passes"], expected)
                if c["passes"]:
                    passing.append(c["days"])
                self.assertLessEqual(c["probability_ci_and_point_under_delta"],
                                     c["probability_point_ge_delta_under_delta"])
            self.assertEqual(block["first_passing_days"], min(passing))
            eligible = set(passing) if eligible is None else eligible.intersection(passing)
        self.assertEqual(result["a_days"], min(eligible))
        self.assertEqual(result["a_days"], result["b_days"])
        json.dumps(result, allow_nan=False)

    def test_cap_is_binding(self):
        result = plan_power(sample(), **{**SMALL, "min_events": 1000})
        self.assertEqual(result["status"], "no_common_length_within_cap")
        self.assertIsNone(result["a_days"])
        self.assertIsNone(result["b_days"])
        self.assertTrue(all(b["first_passing_days"] is None for b in result["by_block"].values()))

    def test_invalid_simulation_design(self):
        for patch in (dict(draws=0), dict(max_days=12), dict(delta=0),
                      dict(blocks=(20, 20)), dict(blocks=()), dict(paths=-10)):
            with self.assertRaises(ValueError):
                plan_power([], **patch)
