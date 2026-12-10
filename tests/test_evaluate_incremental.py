"""Deterministic synthetic tests; no market or return claims."""
import csv
import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np

from evaluate_incremental import (Config, _bootstrap_delta, evaluate, main,
                                  prepare_rows)

TZ = timezone(timedelta(hours=8))
AS_OF = datetime(2026, 12, 1, tzinfo=TZ)
CFG = Config(horizon=3, embargo_days=3, min_train_days=24, test_days=20,
             min_score_history=20, min_train_rows=45, min_train_class=4,
             block_days=3, bootstrap_draws=80, min_independent_events=4,
             min_independent_alerts=4)
CONTROLS = ("returns", "attention")


def sessions(n):
    d = date(2025, 1, 1)
    out = []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def timestamp(d, hour):
    return datetime.combine(d, time(hour), tzinfo=TZ).isoformat()


def fixture(n=130, latent_help=True):
    """Synthetic panel: explicit independent helpful latent factor."""
    rng = np.random.default_rng(73)
    days = sessions(n+4)
    rows = []
    for t in range(n):
        for asset in ("A", "B", "C"):
            # Both controls and help can affect probability, but residual help
            # adds a deliberately constructed signal in the positive fixture.
            ret = rng.normal()
            attn = rng.normal()
            help_latent = rng.uniform(-1, 1)
            p = float(np.clip(0.4+0.05*ret+0.30*help_latent, 0.02, 0.94))
            n0, n1 = 60, 80
            h0, h1 = int(rng.binomial(n0, p)), int(rng.binomial(n1, p))
            purity = (h0/n0+h1/n1)/2
            logits = 0.3*ret + 0.15*attn + (5*help_latent if latent_help else 0)
            prob = 1/(1+np.exp(-logits))
            y = int(rng.random() < prob)
            # Decision at 21:00 before next scheduled session, including weekends.
            screen_day = days[t+1]-timedelta(days=1)
            rows.append({
                "asset": asset, "market": "SYNTHETIC", "date": screen_day.isoformat(),
                "decision_at": timestamp(screen_day, 21),
                "features_available_at": timestamp(screen_day, 20),
                "earliest_trade_at": timestamp(days[t+1], 9),
                "label_due_at": timestamp(days[t+3], 15),
                "label_reason": "observed", "quality_state": "pass", "y": y,
                "purity": purity, "n_early": n0, "n_late": n1,
                "h_early": h0, "h_late": h1, "returns": ret, "attention": attn,
            })
    return rows


class IncrementalTests(unittest.TestCase):
    def ev(self, rows, **kwargs):
        return evaluate(rows, CONTROLS, cfg=CFG, as_of=AS_OF,
                        dataset_type=kwargs.pop("dataset_type", "synthetic"), **kwargs)

    def test_constructed_signal_pipeline_and_no_real_claim(self):
        report, predictions = self.ev(fixture())
        self.assertEqual(report["status"], "synthetic_only")
        self.assertGreater(report["matured_n"], 200)
        # Constructed signal—software check, not an empirical result.
        self.assertGreater(report["primary_delta_brier_m0_minus_m2"], 0.04)
        self.assertGreater(report["paired_block_bootstrap"]["lower_95"], 0)
        self.assertEqual(report["metrics"]["p0"]["n"], report["metrics"]["p2"]["n"])
        self.assertEqual(report["metrics"]["p1"]["n"], len(predictions))
        self.assertTrue(all(p["dataset_type"] == "synthetic" for p in predictions))
        self.assertTrue(all(datetime.fromisoformat(p["train_latest_label_due_at"]) <
                            datetime.fromisoformat(p["fit_cutoff"]) <=
                            datetime.fromisoformat(p["decision_at"]) for p in predictions))

    def test_no_signal_fixture_does_not_manufacture_large_effect(self):
        report, _ = self.ev(fixture(latent_help=False))
        self.assertLess(report["primary_delta_brier_m0_minus_m2"], 0.03)
        self.assertEqual(report["status"], "synthetic_only")

    def test_changing_future_data_cannot_change_earlier_fold(self):
        rows = fixture()
        _, original = self.ev(rows)
        for r in rows[-60:]:
            r["y"] = 1-r["y"]
            r["attention"] *= 100000
        _, changed = self.ev(rows)
        self.assertEqual([p for p in original if p["fold_id"] == 0],
                         [p for p in changed if p["fold_id"] == 0])

    def test_future_feature_rejected(self):
        rows = fixture(10)
        rows[0]["features_available_at"] = timestamp(date(2026, 1, 1), 22)
        with self.assertRaisesRegex(ValueError, "future feature"):
            self.ev(rows)

    def test_future_observed_label_rejected(self):
        rows = fixture(10)
        rows[0]["label_due_at"] = timestamp(date(2027, 1, 1), 15)
        with self.assertRaisesRegex(ValueError, "label must be fully due"):
            self.ev(rows)

    def test_pending_not_scored_but_prediction_saved(self):
        rows = fixture()
        for r in rows[-3:]:
            r["y"] = ""
            r["label_reason"] = "pending_horizon"
            r["label_due_at"] = timestamp(date(2027, 1, 1), 15)
        report, predictions = self.ev(rows)
        self.assertEqual(report["unmatured_or_censored_n"], 3)
        self.assertEqual(report["matured_n"], len(predictions)-3)
        self.assertTrue(all(p["y"] is None for p in predictions[-3:]))

    def test_missing_is_not_zero(self):
        rows = fixture()
        rows[-1]["attention"] = ""
        report, _ = self.ev(rows)
        self.assertEqual(report["row_audit"]["excluded_missing_or_nonfinite_controls"], 1)

    def test_insufficient_and_source_blocked(self):
        report, predictions = self.ev(fixture(10), dataset_type="real")
        self.assertEqual(report["status"], "not_evaluable_insufficient_data")
        self.assertIsNone(report["primary_delta_brier_m0_minus_m2"])
        self.assertEqual(predictions, [])
        report, _ = self.ev(fixture(10), dataset_type="real", blockers=["coverage unavailable"])
        self.assertEqual(report["status"], "source_blocked")

    def test_blocked_real_input_produces_no_predictions(self):
        report, pred = self.ev(fixture(), dataset_type="real", blockers=["no_verified_source"])
        self.assertEqual(report["status"], "source_blocked")
        self.assertEqual(report["prediction_n"], 0)
        self.assertEqual(pred, [])
        self.assertGreater(report["row_audit"]["source_blocked_rows"], 0)

    def test_unavailable_source_requires_empty_rows_and_blocker(self):
        report, pred = self.ev([], dataset_type="unavailable", blockers=["fixed_window_archive_missing"])
        self.assertEqual(report["status"], "source_blocked")
        self.assertIsNone(report["primary_delta_brier_m0_minus_m2"])
        self.assertEqual(pred, [])
        with self.assertRaisesRegex(ValueError, "unavailable data"):
            self.ev([], dataset_type="unavailable")

    def test_purity_check_and_small_pool(self):
        rows = fixture(10)
        rows[0]["purity"] = 0.94
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.ev(rows)
        r = fixture(1)[0]
        r.update(n_early=5, h_early=2, n_late=5, h_late=1, purity=0.3)
        parsed, audit = prepare_rows([r], CONTROLS, CFG, AS_OF)
        self.assertEqual(parsed, [])
        self.assertEqual(audit["excluded_small_pool"], 1)

    def test_multi_market_rejected_and_controls_forbidden(self):
        rows = fixture(10)
        rows[-1]["market"] = "OTHER"
        with self.assertRaisesRegex(ValueError, "single market"):
            self.ev(rows)
        with self.assertRaisesRegex(ValueError, "forbidden"):
            evaluate(fixture(10), ["y"], cfg=CFG, as_of=AS_OF, dataset_type="synthetic")

    def test_cluster_bootstrap_constant_delta(self):
        preds = [{"trade_date": d.isoformat(), "y": 1,
                  "pred_p0": 0.5, "pred_p2": 0.9}
                 for d in sessions(30) for _ in range(3)]
        ci = _bootstrap_delta(preds, CFG)
        self.assertAlmostEqual(ci["lower_95"], 0.24)
        self.assertAlmostEqual(ci["upper_95"], 0.24)
        self.assertIsNone(_bootstrap_delta(preds[:3], CFG)["lower_95"])

    def test_cli_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            panel = d/"panel.csv"
            rows = fixture(2)
            with panel.open("w", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            audit = d/"audit.json"
            digest = hashlib.sha256(panel.read_bytes()).hexdigest()
            audit.write_text(json.dumps({"dataset_type": "synthetic", "panel_sha256": digest,
                                         "controls": list(CONTROLS),
                                         "as_of": AS_OF.isoformat(), "horizon": 20}))
            args = ["--panel", str(panel), "--audit", str(audit), "--out-dir", str(d/"results")]
            self.assertEqual(main(args), 0)
            report = json.loads((d/"results"/"evaluation.json").read_text())
            self.assertEqual(report["status"], "synthetic_only")
            panel.write_bytes(panel.read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError, "panel_sha256"):
                main(args)


if __name__ == "__main__":
    unittest.main()
