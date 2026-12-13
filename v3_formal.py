"""Formal v3 input. Only audited, fixed-window private v2 sources may enter here."""
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from zoneinfo import ZoneInfo

import run_v2
import run_incremental_v3 as dev
import v2_dataset as v2

PROTOCOL = run_v2.ROOT / "config/protocol-v2.json"
HORIZONS = (5, 20, 60, 120, 250)
LOOKBACK = 22


def _outcomes(sessions, i, bars, as_of):
    """A missing or suspended session censors its horizon and all longer ones."""
    results = {}
    entry = bars.get(sessions[i][0])
    if entry is None or not entry[0]:
        return results
    lowest = float("inf")
    due = sessions[i][2]
    for h, (d, _, close_at) in enumerate(sessions[i:i + HORIZONS[-1]], start=1):
        bar = bars.get(d)
        if not bar or not bar[1] or not bar[2]:
            break
        due = max(due, close_at, bar[-1])
        if due > as_of:
            break
        lowest = min(lowest, bar[1])
        if h in HORIZONS:
            results[h] = dict(ret=bar[1] / entry[0] - 1,
                              adverse=lowest / entry[0] - 1, due=due.isoformat())
    return results


def _adapt(panel, sessions, quotes, cfg, as_of):
    # Use the full calendar, not the (possibly filtered) row index.
    opens = {m: [s[1] for s in seq] for m, seq in sessions.items()}
    tz = ZoneInfo(cfg["timezone"])
    for seq in sessions.values():
        if any(op.astimezone(tz).date() != d or cl.astimezone(tz).date() != d
               for d, op, cl in seq):
            raise ValueError("Calendar day does not match local market hours")
    rows, skipped, seen = [], Counter(), set()
    for r in panel:
        asset, market = r["asset"], r["market"]
        decision = v2.stamp(r["decision_at"])
        if (cfg["assets"][asset] != market or r["quality_state"] != "pass"
                or not v2.stamp(r["features_available_at"]) <= decision <= as_of):
            raise ValueError("Invalid or late v2 feature row")
        seq = sessions[market]
        i = bisect_right(opens[market], decision)
        if i == len(seq):
            skipped["no_scheduled_entry"] += 1
            continue
        if v2.stamp(r["earliest_trade_at"]) != seq[i][1] or (asset, i) in seen:
            raise ValueError("Mismatched or duplicate entry")
        seen.add((asset, i))
        bars = quotes.get(asset, {})
        past = [bars.get(s[0]) for s in seq[max(0, i - LOOKBACK):i]]
        if len(past) < LOOKBACK or any(not b or not b[1] or not b[2] or b[-1] > decision
                                      for b in past):
            skipped["incomplete_or_late_price_history"] += 1
            continue
        outcomes = _outcomes(seq, i, bars, as_of)
        # Retain a usable feature row even if some or all outcomes are pending.
        if (20 in outcomes) != (r["label_reason"] == "observed"):
            raise ValueError("v3 maturity disagrees with frozen v2")
        if 20 in outcomes:
            label = int(outcomes[20]["adverse"] <= -cfg["label_loss_threshold"] + 1e-12)
            if label != int(r["y"]) or v2.stamp(r["label_due_at"]) != v2.stamp(outcomes[20]["due"]):
                raise ValueError("v3 outcome disagrees with frozen v2")
        rows.append(dict(asset=asset, i=i, date=seq[i][0].isoformat(),
                         decision=decision.isoformat(), ratio=v2.finite(r["purity"]),
                         count=int(r["h_early"]) + int(r["h_late"]),
                         controls={k: v2.finite(r[k]) for k in cfg["controls"]},
                         closes=[b[1] for b in past], outcomes=outcomes))
    return sorted(rows, key=lambda r: (r["i"], r["asset"])), dict(skipped)


def load_formal(inputs: Path, work: Path):
    """Build v2 in a fresh private directory, then attach calendar-aligned outcomes.

    Missing sources and v2 quality blockers produce no observations. A corrupted
    source or altered intermediate is a hard error. No provider text is returned.
    """
    inputs, work = Path(inputs).resolve(), Path(work).resolve()
    if work.exists():
        raise FileExistsError("Use a fresh work directory for every v3 formal run")
    # Use the same admissible development inputs as the v3 level study. Never
    # unseal its future confirmation periods. The frozen main design uses the
    # original 19 controls on the common, audited input rows.
    full_cfg = run_v2.read_json(dev.CONFIG)
    cfg = run_v2.read_json(PROTOCOL)
    cutoff = None
    if all((inputs / f).is_file() for f in dev.FILES):
        cutoff = dev.check_input(inputs, full_cfg)
    rc = run_v2.main(["--inputs", str(inputs), "--out", str(work),
                      "--config", str(dev.CONFIG)], prepare_only=True)
    if rc:
        status = run_v2.read_json(work / "source-status.json")
        return [], status

    panel_file = work / "prepared/panel.csv"
    meta = run_v2.read_json(work / "prepared/audit.json")
    if (meta["dataset_type"] != "real" or meta["controls"] != list(full_cfg["controls"])
            or set(meta["controls"]) != v2.REAL_REQUIRED_CONTROLS | {dev.NET}
            or set(cfg["controls"]) != v2.REAL_REQUIRED_CONTROLS
            or any(cfg[k] != full_cfg[k] for k in ("assets", "windows", "pools", "label_horizon",
                                                    "label_loss_threshold", "classifier_version"))
            or v2.stamp(meta["as_of"]) != cutoff
            or meta["config_sha256"] != v2.sha(dev.CONFIG)
            or meta["panel_sha256"] != v2.sha(panel_file)
            or meta["manifest_sha256"] != v2.sha(work / "derived-manifest.json")):
        raise ValueError("Invalid v2 protocol, provenance or panel")
    audit = {k: meta[k] for k in ("as_of", "panel_sha256", "config_sha256", "input_sha256",
                                  "passing_rows", "skipped_by_reason", "blockers")}
    if meta["status"] != "prepared" or meta["blockers"]:
        return [], dict(audit, status="source_blocked", matured_predictions=0,
                        primary_delta_brier=None)

    as_of = v2.stamp(meta["as_of"])
    calendar, prices = inputs / "calendar-v2.csv", inputs / "prices-v2.csv"
    sessions = v2.make_calendar(v2.read_csv(calendar, ("market", "date", "open_at", "close_at")),
                                cfg["assets"])
    bars = v2.prepare_prices(v2.read_csv(prices, ("date", "asset", "open", "close", "volume",
                                                "turnover", "available_at")),
                             sessions, cfg["assets"], as_of)
    if any(v2.sha(p) != meta["input_sha256"][k] for k, p in (("prices", prices), ("calendar", calendar))):
        raise ValueError("Price or calendar digest changed after v2 verification")
    panel = v2.read_csv(panel_file, (*v2.BASE, *cfg["controls"]))
    rows, skipped = _adapt(panel, sessions, bars, cfg, as_of)
    audit.update(status="prepared" if rows else "insufficient_history",
                 rows=len(rows), v3_skipped=skipped,
                 observed_by_horizon={str(h): sum(h in r["outcomes"] for r in rows)
                                      for h in HORIZONS})
    return rows, audit
