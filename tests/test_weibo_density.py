import io
import json
import unittest
from experiments.weibo_density.audit import audit, verified_lines


class WeiboDensityTests(unittest.TestCase):
    def test_boundaries_multiple_codes_and_privacy(self):
        sample = io.StringIO(
            "id,user_id,微博正文,发布时间\n"
            "post1,person99,510050 510050 SH510300,2024-01-01 08:00\n"
            "post2,person99,510050,2024-01-01 08:59\n"
            "post3,person22,510050,2024-01-01 09:00\n"
            "post4,person22,5100500 2510300,2024-01-01 20:00\n"
            "post5,person22,159915,2024-01-03 21:00\n"
        )
        result = audit(sample)
        self.assertEqual(result['planned_asset_windows'], 30)
        self.assertEqual(result['days_with_posts'], 2)
        self.assertEqual(result['posts_in_windows'], 3)
        self.assertEqual(result['window_posts_with_any_code'], 2)
        self.assertEqual(result['window_post_code_counts']['510050'], 2)
        self.assertEqual(result['window_post_code_counts']['510300'], 1)
        self.assertEqual(result['max_distinct_authors_before_filters'], 1)
        self.assertEqual(result['asset_windows_meeting_raw_density'], 0)
        self.assertFalse(result['primary_eligible'])
        self.assertIsNone(result['delta_brier'])
        for x in ['person99', 'post1', 'SH510300']:
            self.assertNotIn(x, json.dumps(result))

    def test_duplicate_and_truncation_rejected(self):
        row = "post1,D,沪深300,2024-01-01 08:00\n"
        with self.assertRaises(ValueError):
            audit(io.StringIO("id,user_id,微博正文,发布时间\n" + row * 2))
        with self.assertRaises(ValueError):
            list(verified_lines([b'truncated']))
