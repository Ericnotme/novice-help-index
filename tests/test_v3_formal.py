"""Synthetic calendar tests and an actual empty-source gate; no fabricated audit."""
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import run_v2
import v2_dataset as v2
from v3_formal import HORIZONS, PROTOCOL, _adapt, load_formal

CFG = run_v2.read_json(PROTOCOL)
ASSET, MARKET = next(iter(CFG["assets"].items()))


def _fixture(n=275):
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(2 * n)]
    days = [d for d in days if d.weekday() < 5][:n]
    sessions = [(d, v2.stamp(f"{d}T09:30:00+08:00"), v2.stamp(f"{d}T15:00:00+08:00")) for d in days]
    bars = {d: (100., 100., 100., 10000., end + timedelta(minutes=5)) for d, _, end in sessions}
    return sessions, bars


def _evaluate(sessions, bars, entries=(22,), as_of=None):
    as_of = as_of or sessions[-1][2] + timedelta(days=1)
    panel = []
    for i in entries:
        decision = sessions[i - 1][2] + timedelta(hours=8)
        entry, due, y, reason = v2.outcome(ASSET, decision, sessions, {ASSET: bars}, as_of, 20, .1)
        row = dict(asset=ASSET, market=MARKET, quality_state="pass", decision_at=decision.isoformat(),
                   features_available_at=decision.isoformat(), earliest_trade_at=entry,
                   label_due_at=due, label_reason=reason, y=y, purity="0.15", h_early="3", h_late="6")
        row.update(dict.fromkeys(CFG["controls"], "1.5"))
        panel.append(row)
    return _adapt(panel, {MARKET: sessions}, {ASSET: bars}, CFG, as_of)


class FormalTest(unittest.TestCase):
    def test_does_not_unseal_confirmation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            import run_incremental_v3 as dev
            for f in dev.FILES:
                (root/f).touch()
            (root/"manifest-v2.json").write_text('{"study_phase":"confirmation"}')
            with self.assertRaisesRegex(ValueError, "development"):
                load_formal(root, root.parent / (root.name+"-blocked"))

    def test_immutable_work_and_missing_source(self):
        with tempfile.TemporaryDirectory() as td:
            inp, work = Path(td) / "input", Path(td) / "work"
            rows, audit = load_formal(inp, work)
            self.assertEqual(rows, [])
            self.assertEqual(audit["status"], "source_blocked")
            self.assertIsNone(audit["primary_delta_brier"])
            self.assertIn("export", audit["missing_inputs"])
            self.assertFalse((work / "evaluation/predictions.csv").exists())
            with self.assertRaises(FileExistsError):
                load_formal(inp, work)

    def test_inclusive_horizons_and_original_session_indices(self):
        sessions, bars = _fixture()
        for i, close in [(22, 90.), (26, 110.), (27, 80.)]:
            d = sessions[i][0]
            bars[d] = (100., close, 100., 10000., bars[d][-1])
        rows, skips = _evaluate(sessions, bars, (22, 24))
        self.assertEqual(skips, {})
        self.assertEqual([r["i"] for r in rows], [22, 24])
        first = rows[0]
        self.assertEqual(first["date"], sessions[22][0].isoformat())
        self.assertEqual(first["closes"], [100.] * 22)
        self.assertEqual(first["count"], 9)
        self.assertEqual(first["ratio"], .15)
        self.assertEqual(set(first["controls"]), v2.REAL_REQUIRED_CONTROLS)
        self.assertEqual(tuple(first["outcomes"]), HORIZONS)
        self.assertAlmostEqual(first["outcomes"][5]["ret"], .1)
        self.assertAlmostEqual(first["outcomes"][5]["adverse"], -.1)
        self.assertAlmostEqual(first["outcomes"][20]["adverse"], -.2)
        self.assertEqual(first["outcomes"][250]["due"], bars[sessions[271][0]][-1].isoformat())

    def test_missing_halted_or_late_lookback_is_never_skipped_over(self):
        for mode in ("missing", "halted", "late"):
            with self.subTest(mode=mode):
                sessions, bars = _fixture()
                d = sessions[0][0]
                if mode == "missing":
                    del bars[d]
                elif mode == "halted":
                    bars[d] = (100., 100., 0., 0., bars[d][-1])
                else:
                    bars[d] = (*bars[d][:-1], sessions[22][1])
                rows, skips = _evaluate(sessions, bars, (22, 23))
                self.assertEqual([r["i"] for r in rows], [23])
                self.assertEqual(skips["incomplete_or_late_price_history"], 1)

    def test_missing_halted_or_pending_labels_not_negative_cases(self):
        sessions, bars = _fixture()
        d = sessions[27][0]
        bars[d] = (100., 100., 0., 0., bars[d][-1])
        self.assertEqual(list(_evaluate(sessions, bars)[0][0]["outcomes"]), [5])
        del bars[d]
        self.assertEqual(list(_evaluate(sessions, bars)[0][0]["outcomes"]), [5])
        # Entry remains available as a feature row even with zero mature labels.
        self.assertEqual(_evaluate(sessions, bars, as_of=sessions[26][2])[0][0]["outcomes"], {})
        del bars[sessions[22][0]]
        self.assertEqual(_evaluate(sessions, bars)[0][0]["outcomes"], {})

    def test_late_intermediate_bar_controls_label_availability(self):
        sessions, bars = _fixture()
        d = sessions[23][0]
        late = sessions[43][2]
        bars[d] = (*bars[d][:-1], late)
        row = _evaluate(sessions, bars)[0][0]
        self.assertEqual(row["outcomes"][5]["due"], late.isoformat())
        self.assertEqual(row["outcomes"][20]["due"], late.isoformat())
        self.assertEqual(_evaluate(sessions, bars, as_of=sessions[42][2])[0][0]["outcomes"], {})
