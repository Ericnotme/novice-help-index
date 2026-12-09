import unittest

from prepare_panel import prepare


class PreparationTest(unittest.TestCase):
    def setUp(self):
        self.config = {"pools": {"am": .5, "pm": .5}, "assets": {"A": "CN", "B": "CN"},
                       "windows": {"am": ["08:00", "09:00"], "pm": ["20:00", "21:00"]}}
        self.capture = dict(date="2025-03-01", asset="A", pool="am", complete="1", finished_at="2025-03-01T01:08:00Z")
        self.post = dict(asset="A", post_id="id", author_key="opaque", text="怎么开户？",
                         published_at="2025-03-01T00:00:00Z", observed_at="2025-03-01T09:03:00+08:00")

    def test_explicit_timezones_manifest_and_missing_windows(self):
        posts, cov, audit = prepare(self.config, [self.post], [self.capture])
        self.assertEqual(posts[0]["pool"], "am")
        self.assertEqual(posts[0]["available_date"], "2025-03-01")
        self.assertEqual(sum(c["complete"] for c in cov), 1)
        self.assertEqual(audit["capture_reasons"]["missing_cell"], 3)

    def test_late_observation_and_right_open_window(self):
        cases = [(dict(observed_at="2025-03-02T08:00:00+08:00"), "observed_before_publication_or_later_day"),
                 (dict(observed_at="2025-03-01T09:09:00+08:00"), "observed_after_capture_closed"),
                 (dict(published_at="2025-03-01T09:00:00+08:00"), "outside_publication_window"),
                 (dict(observed_at="2025-03-01T08:02:00"), "bad_timestamp"),
                 (dict(published_at="2025-03-01T08:10:00+08:00", observed_at="2025-03-01T08:05:00+08:00"),
                  "observed_before_publication_or_later_day")]
        for fields, reason in cases:
            with self.subTest(fields=fields):
                posts, _, report = prepare(self.config, [self.post | fields], [self.capture])
                self.assertFalse(posts)
                self.assertEqual(report["excluded_export_rows"][reason], 1)

    def test_false_completion_flag_does_not_create_coverage(self):
        cases = [("2025-03-01T08:59:59+08:00", "finished_before_window_closed"),
                 ("2025-03-02T09:00:00+08:00", "finished_on_other_shanghai_date"),
                 ("2025-03-01T09:00:00", "bad_finish_timestamp")]
        for finish, reason in cases:
            with self.subTest(finish=finish):
                posts, cov, report = prepare(self.config, [self.post], [self.capture | {"finished_at": finish}])
                self.assertFalse(posts)
                self.assertFalse(any(c["complete"] for c in cov))
                self.assertEqual(report["capture_reasons"][reason], 1)

    def test_empty_complete_capture_is_distinguishable_from_absence(self):
        _, cov, report = prepare(self.config, [], [self.capture])
        self.assertEqual(report["complete_cells"], 1)
        self.assertEqual(len(cov), 4)
        _, cov, report = prepare(self.config, [], [self.capture | {"complete": "0"}])
        self.assertEqual(report["complete_cells"], 0)
        self.assertEqual(report["capture_reasons"]["reported_incomplete"], 1)

    def test_earliest_seen_text_wins_even_if_input_is_reversed(self):
        edit = self.post | dict(text="修订文案", observed_at="2025-03-01T09:05:00+08:00")
        output, _, report = prepare(self.config, [edit, self.post], [self.capture])
        self.assertEqual(output[0]["text"], "怎么开户？")
        self.assertEqual(report["excluded_export_rows"]["duplicate_or_revision"], 1)

    def test_duplicate_independent_receipt_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate capture cell"):
            prepare(self.config, [], [self.capture, self.capture])

    def test_overlapping_windows_rejected(self):
        self.config["windows"]["pm"] = ["08:05", "09:05"]
        with self.assertRaisesRegex(ValueError, "non-overlapping"):
            prepare(self.config, [], [self.capture])


if __name__ == "__main__":
    unittest.main()
