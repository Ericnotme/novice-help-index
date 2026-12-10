"""Synthetic unit tests for provenance, quality and dated joins; no real prediction claim."""
import hashlib
import json
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

from v2_dataset import build_dataset, get_control, prepare_controls, stamp, validate_inputs, verified_pool_counts, write_result

ASSET="DEMO_A"
MARKET="DEMO_MARKET"
VERSION="novice-help-v2-rules.1"
TZ="+08:00"
D0=date(2024,1,1)

def ds(n):
    return (D0+timedelta(days=n)).isoformat()

def t(n,hh="22:00:00"):
    return ds(n)+"T"+hh+TZ

def cfg():
    return {"assets":{ASSET:MARKET},"pools":["early","late"],
            "windows":{"early":["08:00","09:00"],"late":["20:00","21:00"]},
            "classifier_version":VERSION,"min_authors":2,"coverage_days":1,"min_coverage_rate":1,
            "marketing_baseline_min":1,"marketing_baseline_days":28,
            "label_horizon":20,"label_loss_threshold":.10,
            "controls":{"news_attention":2,"weekday":0,"discussion_count":0,
                        "marketing_share":0,"coverage_rate28":0}}

def indexrow(i,h=1,n=2,ads=0,dupes=0):
    cell={"complete":1,"novice":h,"ordinary":n-h,"eligible":n,
          "received":n+ads+dupes,"promotion":ads,"duplicate":dupes}
    return {"asset":ASSET,"market":MARKET,"date":ds(i),
            "purity":str(h/n),"eligible":str(n*2),"received":str((n+ads+dupes)*2),
            "novice":str(h*2),"pool_audit":json.dumps({"early":cell,"late":cell}),
            "classifier_version":VERSION,"first_seen_history_complete":"0","first_seen_share":""}

def capturerow(i,p):
    return {"asset":ASSET,"date":ds(i),"pool":p,"complete":"1",
            "finished_at":t(i,"09:05:00" if p=="early" else "21:05:00")}

def calendarrow(i):
    return {"market":MARKET,"date":ds(i),"open_at":t(i,"09:30:00"),"close_at":t(i,"15:00:00")}

def controlrow(i,value="1",available_at=None):
    return {"asset":ASSET,"feature":"news_attention","date":ds(i),"value":value,
            "available_at":available_at or t(i,"16:00:00"),"source":"SYNTHETIC"}

def pricesrow(i,close="100"):
    return {"asset":ASSET,"date":ds(i),"open":"100","close":close,"volume":"100",
            "turnover":"10000","available_at":t(i,"15:05:00")}

def fixtures():
    return (cfg(),
            [indexrow(i) for i in range(4)],
            [capturerow(i,p) for i in range(4) for p in ("early","late")],
            [controlrow(i) for i in range(4)],
            [pricesrow(i,"90" if i==3 else "100") for i in range(25)],
            [calendarrow(i) for i in range(26)],
            {"dataset_type":"synthetic","classifier_version":VERSION,"as_of":t(25,"23:59:59")})

class DatasetTest(unittest.TestCase):
    def test_synthetic_panel_and_20session_loss(self):
        args=fixtures()
        rows,audit=build_dataset(*args)
        self.assertEqual(audit["dataset_type"],"synthetic")
        self.assertEqual(audit["status"],"prepared")
        self.assertEqual(len(rows),3)
        self.assertEqual(audit["skipped_by_reason"]["insufficient_marketing_baseline"],1)
        self.assertEqual([r["y"] for r in rows],[1,1,0])
        self.assertEqual(rows[0]["earliest_trade_at"],t(2,"09:30:00"))
        self.assertEqual(rows[0]["label_due_at"],t(21,"15:05:00"))
        self.assertLessEqual(stamp(rows[0]["features_available_at"]),stamp(rows[0]["decision_at"]))

    def test_late_capture_and_index_mismatch(self):
        args=list(fixtures())
        args[2][3]["finished_at"]=t(2,"21:06:00")  # late next day
        rows,audit=build_dataset(*args)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["skipped_by_reason"]["incomplete_capture"],1)
        self.assertEqual(audit["skipped_by_reason"]["capture_index_disagreement"],1)

    def test_missing_latest_control_does_not_impute(self):
        args=list(fixtures())
        args[3][1]["value"]=""
        rows,audit=build_dataset(*args)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["skipped_by_reason"]["missing_or_stale_control:news_attention"],1)

    def test_asof_revision_not_future(self):
        args=list(fixtures())
        args[3].append(controlrow(1,"999",t(5)))
        rows,_=build_dataset(*args)
        self.assertEqual(rows[0]["news_attention"],1)
        self.assertLessEqual(stamp(rows[0]["features_available_at"]),stamp(rows[0]["decision_at"]))

    def test_zero_valid_novices_not_missing(self):
        args=list(fixtures())
        args[1][1]=indexrow(1,h=0)
        rows,_=build_dataset(*args)
        self.assertEqual(rows[0]["purity"],0)
        self.assertEqual(rows[0]["h_early"],0)

    def test_pollution_gate_excludes_ad_shock(self):
        args=list(fixtures())
        args[1][1]=indexrow(1,ads=5)
        rows,audit=build_dataset(*args)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["skipped_by_reason"]["marketing_or_tutorial_pollution"],1)

    def test_duplication_upper_bound_gate(self):
        args=list(fixtures())
        args[1][1]=indexrow(1,dupes=3)
        rows,audit=build_dataset(*args)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["skipped_by_reason"]["duplicate_pollution_upper_bound"],1)

    def test_pending_labels_not_zero(self):
        args=list(fixtures())
        args[6]["as_of"]=t(3,"23:59:59")
        rows,audit=build_dataset(*args)
        self.assertEqual(audit["status"],"blocked")
        self.assertTrue(all(r["y"]=="" for r in rows))
        self.assertIn("no_mature_observed_labels",audit["blockers"])

    def test_price_stale_or_missing_bar_prevents_label(self):
        args=list(fixtures())
        args[4].pop(20)
        rows,audit=build_dataset(*args)
        self.assertTrue(all(r["y"]=="" for r in rows))
        self.assertEqual(audit["passing_labels"]["missing_or_unconfirmed_bar"],3)

    def test_calendar_same_entry_dedup(self):
        args=list(fixtures())
        args[5].pop(2)
        args[4].pop(2)
        rows,audit=build_dataset(*args)
        self.assertEqual(len(rows),2)
        self.assertEqual(audit["skipped_by_reason"]["same_entry_superseded"],1)
        self.assertEqual(rows[0]["date"],ds(2))

    def test_inconsistent_pool_count_fails(self):
        r=indexrow(0)
        r["purity"]="0.999"
        with self.assertRaises(ValueError):
            verified_pool_counts(r,["early","late"])

    def test_real_may_not_relax_protocol(self):
        args=list(fixtures())
        args[6]["dataset_type"]="real"
        with self.assertRaisesRegex(ValueError,"may not relax"):
            build_dataset(*args)

    def test_real_without_label_audit_blocks(self):
        from v2_dataset import REAL_REQUIRED_CONTROLS
        args=list(fixtures())
        args[0].update(min_authors=30,coverage_days=28,min_coverage_rate=.9,
                       marketing_baseline_min=28,controls={k:0 for k in sorted(REAL_REQUIRED_CONTROLS)})
        args[6]["dataset_type"]="real"
        rows,audit=build_dataset(*args)
        self.assertEqual(rows,[])
        self.assertIn("no_independent_label_audit",audit["blockers"])
        self.assertEqual(audit["status"],"blocked")

    def test_future_duplicate_price_rejected(self):
        args=list(fixtures())
        row=pricesrow(1)
        row["available_at"]=t(35)
        args[4].insert(1,row)
        with self.assertRaisesRegex(ValueError,"duplicate"):
            build_dataset(*args)

    def test_real_aggregate_requires_matching_classifier(self):
        from v2_dataset import REAL_REQUIRED_CONTROLS
        args=list(fixtures())
        args[0].update(min_authors=30,coverage_days=28,min_coverage_rate=.9,
                       marketing_baseline_min=28,controls={k:0 for k in sorted(REAL_REQUIRED_CONTROLS)})
        args[6]["dataset_type"]="real"
        args[1][1]["classifier_version"]="v1"
        with self.assertRaisesRegex(ValueError,"classifier_version"):
            build_dataset(*args)

    def test_first_seen_only_from_verified_v2_aggregate(self):
        args=list(fixtures())
        args[0]["controls"]["first_seen_share"]=0
        args[2].extend(capturerow(i,p) for i in range(-90,0) for p in ("early","late"))
        for row in args[1]:
            row.update(first_seen_history_complete="1",first_seen_share="0.3333333333333333",
                       first_seen_authors="1",unique_authors="3",
                       fomo_share="0.25",panic_share="0.0",mixed_share="0.0")
        rows,audit=build_dataset(*args)
        self.assertEqual(len(rows),3)
        self.assertAlmostEqual(rows[0]["first_seen_share"],1/3)
        self.assertEqual(rows[0]["fomo_share"],.25)
        self.assertEqual(rows[0]["panic_share"],0.0)

    def test_first_seen_history_conflict_rejected(self):
        args=list(fixtures())
        args[0]["controls"]["first_seen_share"]=0
        args[1][1].update(first_seen_history_complete="1",first_seen_share="0.5")
        with self.assertRaisesRegex(ValueError,"90-day history|capture ledger"):
            build_dataset(*args)

    def test_first_seen_external_override_rejected(self):
        args=list(fixtures())
        args[0]["controls"]["first_seen_share"]=0
        args[3].append(dict(controlrow(1),feature="first_seen_share"))
        with self.assertRaisesRegex(ValueError,"built-in control"):
            build_dataset(*args)

    def test_first_seen_missing_is_not_zero(self):
        args=list(fixtures())
        args[0]["controls"]["first_seen_share"]=0
        rows,audit=build_dataset(*args)
        self.assertEqual(rows,[])
        self.assertEqual(audit["skipped_by_reason"]["missing_or_stale_control:first_seen_share"],3)

    def test_direction_share_cannot_be_greater_than_one(self):
        args=list(fixtures())
        args[1][1].update(fomo_share="0.7",panic_share="0.7")
        with self.assertRaisesRegex(ValueError,"sum above 1"):
            build_dataset(*args)

    def test_source_hash_requires_matching_file(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/"i.csv";p.write_text("a\n")
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            manifest={"dataset_type":"synthetic","as_of":t(0),
                      "classifier_version":VERSION,"files":{"index":{"source":"synthetic","sha256":digest}}}
            self.assertEqual(validate_inputs(manifest,{"index":p},cfg())[0],"synthetic")
            p.write_text("changed")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                validate_inputs(manifest,{"index":p},cfg())

    def test_panel_hash_binds_audit(self):
        rows,audit=build_dataset(*fixtures())
        with tempfile.TemporaryDirectory() as td:
            d=Path(td);write_result(d,cfg(),rows,audit)
            saved=json.loads((d/"audit.json").read_text())
            self.assertEqual(saved["panel_sha256"],hashlib.sha256((d/"panel.csv").read_bytes()).hexdigest())

    def test_revision_order_and_staleness(self):
        from zoneinfo import ZoneInfo
        c=[controlrow(3,"1"),controlrow(3,"2",t(5))]
        h=prepare_controls(c,{ASSET:MARKET},{"news_attention":10},stamp(t(10)),ZoneInfo("Asia/Shanghai"))
        self.assertEqual(get_control(h,ASSET,"news_attention",date.fromisoformat(ds(3)),stamp(t(3)),2)[0],1)
        self.assertEqual(get_control(h,ASSET,"news_attention",date.fromisoformat(ds(5)),stamp(t(5)),2)[0],2)
        self.assertEqual(get_control(h,ASSET,"news_attention",date.fromisoformat(ds(6)),stamp(t(6)),2),(None,None))

if __name__=="__main__":
    unittest.main()
