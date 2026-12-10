"""Deterministic research-state tests; no claims of real model validation."""
from datetime import date, datetime, timedelta, timezone
import unittest

from v2_alerts import classify_alerts


def fixture(n=125, kind="synthetic"):
    d0 = date(2024,1,1)
    def stamp(d,h):
        return datetime(d.year,d.month,d.day,h,tzinfo=timezone.utc).isoformat()
    predictions,index,calendar,ci,confirm=[],[],[],[],[]
    # A full artificial session calendar. Every prediction uses the next session.
    for i in range(n+1):
        d=d0+timedelta(days=i)
        calendar.append(dict(market="M",date=d.isoformat(),open_at=stamp(d,9),close_at=stamp(d,15)))
    for i in range(n):
        d=d0+timedelta(days=i)
        entry=d+timedelta(days=1)
        p=dict(market="M",asset="A",date=d.isoformat(),trade_date=entry.isoformat(),
            decision_at=stamp(d,16),earliest_trade_at=stamp(entry,9),fit_cutoff=stamp(d,0),
            train_latest_label_due_at=stamp(d-timedelta(days=1),15),purity=.2,residual=.15,
            score_percentile=99 if i>=90 else 50,dataset_type=kind)
        predictions.append(p)
        id_fields={k:p[k] for k in ("market","asset","date")}
        index.append(dict(**id_fields,classifier_version="v2-test",purity=.2,
            fomo_share=.5 if i>=90 else .1,panic_share=.02,mixed_share=.01))
        ci.append(dict(**id_fields,fit_cutoff=p["fit_cutoff"],residual_lower_95=.05,residual_upper_95=.25,
            method="demo",validation_ref="synthetic-demo",validated_at=stamp(d,1),available_at=stamp(d,14),
            validated=True,dataset_type=kind))
        confirm.append(dict(**id_fields,kind="price",direction="fomo",observation_at=stamp(d,15),
            available_at=stamp(d,15),source="demo-price",evidence_ref="demo",rule="prior-frozen",
            independent_verified=True,dataset_type=kind))
    return predictions,index,calendar,ci,confirm


def run(data, kind="synthetic", trusted=True):
    return classify_alerts(*data,dataset_type=kind,trusted_inputs=trusted,classifier_version="v2-test")


class Alerts(unittest.TestCase):
    def test_past_only_direction_and_synthetic_isolation(self):
        rows=run(fixture())
        self.assertEqual(rows[90]["shadow_state"],"anomaly_watch")
        self.assertEqual(rows[91]["shadow_state"],"research_extreme_fomo")
        self.assertEqual(rows[91]["history_n"],91)
        self.assertAlmostEqual(rows[91]["fomo_q90"],.1)
        self.assertEqual(rows[92]["shadow_state"],"cooldown")
        self.assertTrue(all(r["state"]=="synthetic_demo" and r["research_alert"]==0 for r in rows))
        # Future direction threshold never affects a previous row.
        data=fixture()
        data[1][110]["fomo_share"]=.9
        self.assertEqual(run(data)[:110],rows[:110])

    def test_missing_ci_breaks_persistence_and_never_forecasts(self):
        data=fixture()
        del data[3][90]
        rows=run(data)
        self.assertEqual(rows[90]["reason"],"missing_residual_ci")
        self.assertEqual(rows[91]["streak"],1)
        self.assertEqual(rows[92]["shadow_state"],"research_extreme_fomo")
        self.assertNotIn("pred_p2", rows[90])

    def test_gap_resets_using_market_not_available_row_rank(self):
        data=fixture()
        del data[0][91]
        rows=run(data)
        self.assertEqual(rows[91]["streak"],1)
        self.assertEqual(rows[92]["shadow_state"],"research_extreme_fomo")

    def test_future_or_invalid_evidence_fails_closed(self):
        data=fixture()
        data[3][90]["available_at"]=data[0][90]["earliest_trade_at"]
        data[3][91]["residual_lower_95"]=-.01
        rows=run(data)
        self.assertEqual(rows[90]["reason"],"unverified_or_future_residual_ci")
        self.assertEqual(rows[91]["reason"],"residual_ci_lower_not_positive")
        self.assertEqual(rows[92]["streak"],1)
        self.assertEqual(rows[93]["shadow_state"],"research_extreme_fomo")

    def test_conflicting_missing_future_confirmation(self):
        data=fixture()
        del data[4][91]
        data[4][91]["direction"]="panic"
        data[4][92]["available_at"]=data[0][93]["earliest_trade_at"]
        rows=run(data)
        self.assertEqual(rows[91]["reason"],"missing_independent_confirmation")
        self.assertEqual(rows[92]["reason"],"unverified_stale_future_or_opposite_confirmation")
        self.assertEqual(rows[93]["reason"],"unverified_stale_future_or_opposite_confirmation")
        self.assertEqual(rows[94]["shadow_state"],"research_extreme_fomo")

    def test_no_direction_on_tie_and_mixed(self):
        data=fixture()
        data[1][91]["panic_share"]=.3
        data[1][91]["fomo_share"]=.4
        rows=run(data)
        self.assertEqual(rows[91]["direction"],"mixed_or_ambiguous")
        self.assertEqual(rows[91]["shadow_state"],"anomaly_watch")
        data=fixture()
        data[1][91]["mixed_share"]=.48
        data[1][91]["fomo_share"]=.4
        self.assertEqual(run(data)[91]["direction"],"mixed_or_ambiguous")

    def test_source_blocker_and_kind(self):
        data=fixture(kind="real")
        rows=run(data,kind="real",trusted=False)
        self.assertTrue(all(r["state"]=="descriptive_only" and r["research_alert"]==0 for r in rows))
        # Even a matching price row cannot be used with synthetic provenance in real run.
        data[4][91]["dataset_type"]="synthetic"
        rows=run(data,kind="real")
        self.assertEqual(rows[91]["reason"],"unverified_stale_future_or_opposite_confirmation")
        self.assertEqual(rows[92]["research_alert"],1)
        with self.assertRaises(ValueError):
            run(data,kind="synthetic")

    def test_bad_calendar_open_and_duplicates_raise(self):
        data=fixture()
        data[0][90]["earliest_trade_at"]=data[0][91]["earliest_trade_at"]
        with self.assertRaises(ValueError):
            run(data)
        data=fixture()
        data[0].append(data[0][-1].copy())
        with self.assertRaises(ValueError):
            run(data)

    def test_cooldown_full_20_sessions_even_with_missing_prediction_days(self):
        data=fixture(n=150)
        # Escalating fomo shares ensure q90 is exceeded repeatedly, allowing
        # exact cooldown testing without allowing future information.
        for i in range(90,len(data[1])):
            data[1][i]["fomo_share"]=.1+(i-89)*.01
        del data[0][100:105]
        rows={r["date"]:r for r in run(data)}
        def row(i): return rows[data[1][i]["date"]]
        self.assertEqual(row(91)["shadow_state"],"research_extreme_fomo")
        self.assertEqual(row(111)["shadow_state"],"cooldown")
        self.assertEqual(row(112)["shadow_state"],"research_extreme_fomo")


if __name__=="__main__":
    unittest.main()
