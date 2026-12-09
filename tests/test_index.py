import json
import unittest
from datetime import date, timedelta

from index_pipeline import classify, compute


BASE = date(2024, 1, 1)
CONFIG = dict(pools={"a": 0.5, "b": 0.5}, assets={"gold": "global"}, min_authors=1,
              slope_days=1, min_baseline=3, baseline_days=6)


def day(offset):
    return (BASE+timedelta(days=offset)).isoformat()


def post(offset, pool, pid, text, author=None, **extra):
    return dict(date=day(offset), pool=pool, asset="gold", post_id=pid, text=text,
                author_key=author or pid, **extra)


def ledger(days):
    return [dict(date=day(i), pool=pool, asset="gold", complete="1")
            for i in range(days) for pool in CONFIG["pools"]]


class TestPurity(unittest.TestCase):
    def test_classifier_measures_content(self):
        for post_text in ("周六为什么不能交易？", "怎么开户买黄金", "在哪里能买纳指ETF？", "卖出后几天到账？"):
            self.assertEqual(classify(post_text), "novice", post_text)
        self.assertEqual(classify("宝妈记录今日基金净值"), "ordinary")
        self.assertEqual(classify("宝爸买了黄金，现在还能不能追高？"), "ambiguous")
        self.assertEqual(classify("怎么开户？私信我领资料"), "promotion")
        self.assertEqual(classify("新手怎么买基金？手把手教程"), "tutorial")
        self.assertEqual(classify("研究期现基差怎么套利？"), "professional")
        self.assertEqual(classify("今天周六吃了什么？"), "off_topic")

    def test_fixed_weights_and_author_cap(self):
        posts = [post(0,"a","a1","股票怎么开户？","u"), post(0,"a","a2","基金怎么买？","u")]
        posts.extend(post(0,"b",f"b{i}","今日基金净值") for i in range(5))
        result, = compute(CONFIG, posts, ledger(1))
        self.assertEqual(result["eligible"], 6)
        self.assertEqual(result["novice"], 1)
        self.assertAlmostEqual(result["purity"], 0.5)
        self.assertEqual(json.loads(result["pool_audit"])["a"]["author_cap"], 1)
        self.assertIsNone(result["spike"])

    def test_duplicate_ids_copies_and_independent_short_questions(self):
        original = "首次投资黄金ETF，想请问大家通过证券公司购买的时候具体怎么开户比较方便呢"
        rows = [post(0,"a","1",original),post(0,"a","2",original+"呀"),post(0,"a","3",original),
                post(0,"a","4","基金怎么买？"),post(0,"a","5","基金怎么买？"),
                post(0,"b","1",original),post(0,"b","7","今日基金净值"),post(1,"a","4","基金怎么买？")]
        results = list(compute(CONFIG, reversed(rows), ledger(2)))
        a, b = (json.loads(results[0]["pool_audit"])[k] for k in ("a","b"))
        self.assertEqual((a["duplicate"],a["eligible"],b["duplicate"],b["eligible"]), (2,3,1,1))
        self.assertEqual(json.loads(results[1]["pool_audit"])["a"]["duplicate"], 1)

    def test_late_or_uncovered_is_not_zero(self):
        coverage = ledger(3)
        coverage.remove(next(r for r in coverage if r["date"] == day(1) and r["pool"] == "b"))
        posts = [post(0,"a","late","基金怎么买？",available_date=day(2)),post(0,"b","0","今日基金净值")]
        posts.extend(post(i,p,f"{i}-{p}","今日基金净值") for i in [1,2] for p in "ab")
        rows = list(compute(CONFIG, posts, coverage))
        self.assertIsNone(rows[0]["purity"])
        self.assertIsNone(rows[1]["purity"])
        self.assertEqual(rows[2]["purity"], 0)
        self.assertIsNone(rows[2]["spike"])
        self.assertEqual(json.loads(rows[0]["pool_audit"])["a"]["late"], 1)

    def test_first_crossing_only_and_no_future_leakage(self):
        posts = []
        for i in range(12):
            for p in "ab":
                count = {7: 2, 8: 4}.get(i, 0)
                posts.extend(post(i,p,f"{i}{p}{j}","基金怎么买？" if j < count else "今日基金净值") for j in range(5))
        early = list(compute(CONFIG, [r for r in posts if r["date"] <= day(8)], ledger(9)))
        full = list(compute(CONFIG, reversed(posts), ledger(12)))
        self.assertEqual(full[:9], early)
        self.assertEqual(full[6]["signal_state"], "quiet")
        self.assertEqual((full[7]["spike"],full[8]["signal_state"],full[8]["spike"]), (1,"elevated",0))
        self.assertEqual(full[7]["baseline_median"], 0)
        self.assertEqual(full[7]["robust_z"], 40)
        self.assertEqual(day(6), "2024-01-07")  # Sunday has a sample.

    def test_first_observable_high_is_unconfirmed(self):
        posts = [post(i,p,f"{p}{i}","股票怎么开户？" if i == 4 else "今日基金净值") for i in range(5) for p in "ab"]
        row = list(compute(CONFIG, posts, ledger(5)))[4]
        self.assertEqual(row["signal_state"], "unconfirmed_high")
        self.assertIsNone(row["spike"])

    def test_duplicate_coverage_and_unregistered_pool_fail(self):
        coverage = ledger(1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            list(compute(CONFIG, [], coverage + [coverage[0]]))
        with self.assertRaisesRegex(ValueError, "Unknown"):
            list(compute(CONFIG, [post(0, "x", "1", "基金怎么买？")], coverage))


if __name__ == "__main__":
    unittest.main()
