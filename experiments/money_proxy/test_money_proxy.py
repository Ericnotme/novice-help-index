"""Offline unit tests. No archive, external requests or text storage required."""
import unittest
from datetime import date, timedelta
from pathlib import Path
import tempfile

import numpy as np

if __package__:
    from . import run
else:
    import run


class ProxyTest(unittest.TestCase):
    def test_original_revision_only(self):
        rows = ['<row PostHistoryTypeId="{}" PostId="1" RevisionGUID="a" '
                'CreationDate="2020-01-01" UserId="42" Text="{}" />'.format(k, v)
                for k, v in [(1, "Why?"), (2, "question"), (3, "|stocks|"),
                             (4, "I am a beginner"), (6, "|mortgage|")]]
        with tempfile.TemporaryDirectory() as root:
            xml = Path(root)/"mini.xml"
            xml.write_text("<posthistory>"+"".join(rows)+"</posthistory>")
            questions, stats = run.extract(xml)
        self.assertEqual(stats["investment"], 1)
        self.assertEqual(questions[0][4], 0)

    def test_dedupe(self):
        d = date(2020, 1, 1)
        features, size = run.signal([(d, "u", True, 1, 0, 0, 1),
                                     (d, "u", True, 0, 1, 1, 0),
                                     (d, "v", False, 1, 1, 1, 0)])
        self.assertEqual(size, 1)
        self.assertEqual(features[2:], [1., 0., 1., .25, .75])
        with self.assertRaises(ValueError):
            run.signal([])

    def test_boundary_and_pending(self):
        self.assertEqual(run.label(100, [100]*19+[90]), 1)
        self.assertEqual(run.label(100, [90.1]*20), 0)
        with self.assertRaises(ValueError):
            run.label(100, [100]*19)

    def test_timing_and_lag(self):
        d = date(2011, 1, 3)
        dates = [d + timedelta(days=i) for i in range(-21, 20)]
        prices = np.full((len(dates), 4), 100.)
        posts = [(d-timedelta(days=1), "x", True, 1, 0, 0, 1),
                 (d-timedelta(days=1), "y", False, 1, 1, 0, 0),
                 (d, "z", True, 1, 1, 0, 0)]
        # Only the first session is scored, to leave 20 closes available.
        from unittest.mock import patch
        with patch.object(run, "START", d), patch.object(run, "END", d):
            _, x, y, _ = run.build(posts, dates, prices)
            self.assertEqual(x[0, -2], .25)
            prices[21:] = [100., 80., 50., 80.]
            _, other_x, other_y, _ = run.build(posts, dates, prices)
        np.testing.assert_array_equal(x, other_x)
        self.assertNotEqual(y[0], other_y[0])

    def test_gap_and_split(self):
        days = [run.TEST + timedelta(days=i) for i in range(-1500, 63)]
        train, test = next(run.folds(days))
        self.assertEqual(test.start-train.stop, 20)
        self.assertEqual(test.stop - test.start, 31)
        x = np.random.default_rng(12).normal(size=(len(days), 14))
        y = np.arange(len(days))%2
        base = run.forecasts(days, x, y)
        y[train.stop:] = 1 - y[train.stop:]
        x[test.stop:] *= 1e4
        np.testing.assert_allclose(base[:31], run.forecasts(days, x, y)[:31])

    def test_volume_missing(self):
        self.assertEqual(run.mean_volume(np.array([0, 15, 25])), 20.)
        with self.assertRaises(ValueError):
            run.mean_volume(np.array([0, 0, 10]))

    def test_block_and_event_count(self):
        self.assertEqual(run.events([1]*41), 3)
        self.assertEqual(run.events([0]*41), 0)
        self.assertEqual(run.intervals(np.ones(130), 63), [1., 1.])


if __name__ == "__main__":
    unittest.main()
