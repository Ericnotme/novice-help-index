import datetime as dt
import asyncio
import unittest
import json
from collect_jetstream_proxy import Capture,bounds,iso,ASSETS,UTC,capture

def ev(seq, t, text="nothing",did="did:plc:example",op="create"):
    return {"$type":"message","payload":{"$type":"network.bsky.jetstream.subscribeEvents#commit",
        "collection":"app.bsky.feed.post","operation":op,"seq":seq,"time":iso(t),
        "did":did,"rkey":"fake","record":{"text":text}}}

class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.start,self.end=bounds('2026-12-10','early')
        self.c=Capture(self.start,self.end,max_gap=3700)
    def base(self):
        self.c.feed(ev(1,self.start-dt.timedelta(seconds=5)))
    def result(self):
        return self.c.result('2026-12-10','early',True,2,100)
    def test_bounds(self):
        self.assertEqual(iso(self.start),"2026-12-10T00:00:00Z")
        self.assertEqual(iso(bounds('2026-12-10','late')[0]),"2026-12-10T12:00:00Z")
    def test_distinct_short_protocol(self):
        start,end=bounds('2026-12-10','early',5)
        self.assertEqual(iso(end),"2026-12-10T00:05:00Z")
        c=Capture(start,end)
        r=c.result('2026-12-10','early',True,1,1)
        self.assertEqual(r['sampling_protocol'],'jetstream_density_subwindow_5m_v1')
        self.assertEqual(r['requested_span_minutes'],5)
        self.assertFalse(r['main_h2_eligible'])
    def test_full_hour_not_formally_active(self):
        r=asyncio.run(capture('2026-12-10','late',False,span_minutes=60))
        self.assertEqual(r['failure_reason'],'full_hour_not_active_prospective_protocol')
        self.assertIsNotNone(r['capture_started_at_utc'])
    def test_formal_before_registered_start(self):
        r=asyncio.run(capture('2026-12-10','early',False,span_minutes=5))
        self.assertEqual(r['failure_reason'],'before_prospective_preregistration')
    def test_brackets(self):
        self.base()
        self.c.feed(ev(3,self.start+dt.timedelta(seconds=3)))
        self.assertTrue(self.c.feed(ev(100,self.end)))
        self.assertTrue(self.result()['complete_proxy_window'])
    def test_missing_start(self):
        with self.assertRaisesRegex(ValueError,'missing start'):
            self.c.feed(ev(1,self.start+dt.timedelta(seconds=1)))
        self.assertFalse(self.result()['complete_proxy_window'])
    def test_incomplete_not_zero_score(self):
        self.base();self.c.feed(ev(2,self.start+dt.timedelta(seconds=1),"510300 怎么买？"))
        self.assertFalse(self.result()['complete_proxy_window'])
        self.assertIsNone(self.result()['exact_code_han_sample']['510300.SH']['descriptive_purity'])
    def test_seq_nonmonotonic(self):
        self.base()
        with self.assertRaisesRegex(ValueError,'nonmonotonic'):
            self.c.feed(ev(1,self.start+dt.timedelta(seconds=1)))
    def test_excessive_gap(self):
        self.c=Capture(self.start,self.end,max_gap=120);self.base()
        with self.assertRaisesRegex(ValueError,'temporal'):
            self.c.feed(ev(2,self.start+dt.timedelta(seconds=121)))
    def test_code_author_and_privacy(self):
        self.base()
        for i in range(35):
            self.c.feed(ev(i+2,self.start+dt.timedelta(seconds=i+1),"510300 怎么买？",f"did:plc:secret{i}"))
        self.c.feed(ev(40,self.start+dt.timedelta(seconds=40),"510300 怎么买？","did:plc:secret0"))
        self.c.feed(ev(41,self.start+dt.timedelta(seconds=41),"沪深300 怎么买？","did:plc:secret0"))
        self.c.feed(ev(42,self.start+dt.timedelta(seconds=42),"15103000 是假的","did:plc:secretx"))
        self.c.feed(ev(100,self.end))
        row=self.result()['exact_code_han_sample']['510300.SH']
        self.assertEqual(row['matched_posts'],36)
        self.assertTrue(row['denominator_gate'])
        self.assertTrue(row['privacy_suppression'])
        self.assertIsNone(row['descriptive_purity'])
        result=json.dumps(self.result())
        self.assertNotIn('did:plc',result);self.assertNotIn('secret0',result)
        self.assertFalse(self.result()['main_h2_eligible'])
        self.assertEqual(self.result()['alias_only_exploratory_sample']['510300.SH']['matched_count_band'],'lt5_suppressed')
    def test_valid_purity(self):
        self.base()
        for i in range(35):
            txt="510300 怎么买？" if i<15 else "510300 今天涨了"
            self.c.feed(ev(i+2,self.start+dt.timedelta(seconds=i+1),txt,f"did:plc:a{i}"))
        self.c.feed(ev(100,self.end))
        row=self.result()['exact_code_han_sample']['510300.SH']
        self.assertAlmostEqual(row['descriptive_purity'],15/35)
if __name__=='__main__':unittest.main()
