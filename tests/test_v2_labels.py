import unittest
from datetime import date, timedelta
from v2_labels import *
import v2_index

class LabelTests(unittest.TestCase):
    def test_examples_and_unbiased_identity(self):
        for text,wanted in [
            ("周六为什么不能交易？","novice"),("卖出基金后几天到账？","novice"),
            ("现在还能追高吗？","ambiguous"),("今天记录基金净值","ordinary"),
            ("新手如何买基金？手把手教程","tutorial"),("私信我领开户返佣","promotion"),
            ("举报开户链接骗局","uncertain"),("难道周六不能交易吗？","uncertain"),
            ("因子回测和风险平价","professional"),("今天吃蛋糕","off_topic"),
            ("510300 今日记录","ordinary")]:
            self.assertEqual(classify(text,"510300.SH").label,wanted,text)
        self.assertEqual(classify("宝妈：周六为什么不能交易？").label,"novice")
        self.assertEqual(classify("宝爸：周六为什么不能交易？").label,"novice")
        self.assertEqual(classify("基金追高怕踏空").direction,"fomo")
        self.assertEqual(classify("基金割肉但又怕踏空").direction,"mixed")
        self.assertFalse(classify("私信我领返佣").eligible)
        self.assertTrue(classify("举报开户链接").needs_review)

    def frame(self,n=500,kind="synthetic"):
        posts=[dict(asset="510300.SH",pool="early" if i%2 else "late",
                   date="2025-01-01",post_id=str(i),
                   text=("基金周六为什么不能交易？" if i%4==0 else "私信我领开户返佣" if i%4==1 else "基金持仓记录")) for i in range(n)]
        blind,key,m=prepare_blind_sample(posts,start="2025-01-01",end="2025-01-01",sample_size=n,dataset_kind=kind)
        a=[dict(sample_id=r["sample_id"],label=r["prediction"],annotator_code="A") for r in key]
        b=[dict(x,annotator_code="B") for x in a]
        flags={f:True for f in ("holdout_frozen_before_results","reviewers_blind_to_predictions_and_outcomes","classifier_frozen_before_review","source_authorized_and_frame_deduplicated","dataset_kind_attested")}
        return blind,key,m,a,b,flags

    def test_blind_and_real_gate(self):
        blind,key,m,a,b,flags=self.frame()
        self.assertNotIn("prediction",blind[0]);self.assertNotIn("weight",blind[0]);self.assertNotIn("post_id",blind[0])
        r=audit_annotations(key,a,b,[],m,flags,review_date="2025-01-02",dataset_kind="synthetic")
        self.assertTrue(r["statistical_pass"]);self.assertFalse(r["eligible_for_real_gate"])
        # A fixture can test declared real workflow semantics, but is never a real audit result.
        _,key,m,a,b,flags=self.frame(kind="real")
        r=audit_annotations(key,a,b,[],m,{},review_date="2025-01-02",dataset_kind="real")
        self.assertFalse(r["eligible_for_real_gate"])
        r=audit_annotations(key,a,b,[],m,flags,review_date="2025-01-02",dataset_kind="real")
        self.assertTrue(r["eligible_for_real_gate"]);self.assertEqual(r["weighted_kappa"],1.0)

    def test_frozen_key_and_review_disagreement(self):
        _,key,m,a,b,flags=self.frame()
        bad=[dict(r) for r in key];bad[0]["prediction"]="uncertain"
        with self.assertRaisesRegex(ValueError,"SHA"):
            audit_annotations(bad,a,b,[],m,flags,review_date="2025-01-02",dataset_kind="synthetic")
        with self.assertRaisesRegex(ValueError,"distinct"):
            audit_annotations(key,a,a,[],m,flags,review_date="2025-01-02",dataset_kind="synthetic")
        b[0]["label"]="uncertain"
        with self.assertRaisesRegex(ValueError,"disagreements"):
            audit_annotations(key,a,b,[],m,flags,review_date="2025-01-02",dataset_kind="synthetic")
        adj=[dict(sample_id=a[0]["sample_id"],label=a[0]["label"],annotator_code="C")]
        r=audit_annotations(key,a,b,adj,m,flags,review_date="2025-01-02",dataset_kind="synthetic")
        self.assertEqual(r["disagreement_n"],1)

    def test_absent_promotion_support_fails(self):
        _,key,m,a,b,flags=self.frame(n=40)
        r=audit_annotations(key,a,b,[],m,flags,review_date="2025-01-02",dataset_kind="synthetic")
        self.assertFalse(r["statistical_pass"])
        self.assertIn("PROMOTION_INSUFFICIENT_CLASS_SUPPORT",r["reasons"])

    def test_drift_group(self):
        def rows(l,n):
            return [dict(asset="A",pool="P",label=l,classifier_version=CLASSIFIER_VERSION)]*n
        self.assertTrue(drift_report(rows("ordinary",100),rows("novice",100))["requires_reaudit"])
        self.assertFalse(drift_report(rows("ordinary",100),rows("ordinary",100))["requires_reaudit"])
        self.assertTrue(drift_report(rows("ordinary",100),[])["requires_reaudit"])

class IndexAdapterTests(unittest.TestCase):
    def fixture(self,broken=False):
        config=dict(pools={"early":.5,"late":.5},assets={"A":"test"},min_authors=1)
        posts=[];cover=[]
        for i in range(92):
            d=(date(2025,1,1)+timedelta(days=i)).isoformat()
            for pool in ("early","late"):
                cover.append(dict(date=d,pool=pool,asset="A",complete=str(int(not (broken and i==50 and pool=="early")))))
                posts.append(dict(date=d,asset="A",pool=pool,post_id=f"{i}-{pool}",
                             author_key=("new" if i==91 and pool=="early" else "old"),
                             text="基金周六为什么不能交易？" if pool=="early" else "基金赶紧上车"))
        return config,posts,cover
    def test_first_seen_and_no_author_output(self):
        r=list(v2_index.compute(*self.fixture()))
        self.assertIsNone(r[89]["first_seen_share"])
        self.assertEqual(r[90]["first_seen_share"],0)
        self.assertEqual(r[-1]["first_seen_share"],.5)
        self.assertEqual(r[-1]["fomo_share"],.5)
        self.assertNotIn("author_key",r[-1])
        self.assertEqual(r[-1]["classifier_version"],CLASSIFIER_VERSION)
    def test_missing_history_is_na(self):
        self.assertIsNone(list(v2_index.compute(*self.fixture(True)))[-1]["first_seen_share"])

if __name__=="__main__": unittest.main()
