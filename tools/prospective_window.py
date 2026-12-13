#!/usr/bin/env python3
"""Reconcile immutable window receipts without backdating a capture."""
import argparse
import json
from datetime import date, datetime, time, timedelta
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
TZ = ZoneInfo("Asia/Shanghai")
START = date(2026, 12, 10)
ASSETS = ("510050.SH", "510300.SH", "510500.SH", "512100.SH", "159915.SZ")
WINDOWS = {"early": (8, 9), "late": (20, 21)}
DENSITY_START = (START, "late")
DENSITY_END = (date(2026, 12, 17), "early")
PROTOCOL = "jetstream_density_subwindow_5m_v1"


def scheduled(day, pool):
    return datetime.combine(day, time(WINDOWS[pool][1], 10), TZ)


def due_windows(now):
    """Both ledgers start on launch evening; pre-launch calibration is separate."""
    if now.utcoffset() is None:
        raise ValueError("timezone offset required")
    day = START
    while day <= now.astimezone(TZ).date():
        for pool in WINDOWS:
            if (day, pool) >= DENSITY_START and scheduled(day, pool) <= now:
                yield day, pool
        day += timedelta(days=1)


def write_once(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def record_status(root, day, pool, reason, now):
    path = root / "xhs-status" / day.isoformat() / (pool + ".json")
    if not path.exists():
        start, end = WINDOWS[pool]
        write_once(path, {
            "schema": "xhs_primary_status_v1", "date_beijing": day.isoformat(), "pool": pool,
            "window_start": datetime.combine(day, time(start), TZ).isoformat(),
            "window_end": datetime.combine(day, time(end), TZ).isoformat(),
            "scheduled_at": scheduled(day, pool).isoformat(), "recorded_at": now.isoformat(),
            "recorded_after_beijing_day": now.astimezone(TZ).date() > day,
            "data_kind": "primary_xhs_status_only", "complete": False,
            "failure_reason": reason,
            "assets": {a: {"eligible_authors": None, "novice_authors": None, "purity": None}
                       for a in ASSETS},
            "main_h2_eligible": False})
    return path


def missing_proxy(path, day, pool, now, attempted, calibration=False):
    write_once(path, {
        "schema": "jetstream_proxy_status_v1", "data_kind": "third_party_prospective_proxy",
        "run_kind": "calibration" if calibration else "prospective_proxy",
        "main_h2_eligible": False, "date_beijing": day.isoformat(), "pool": pool,
        "requested_span_minutes": 5, "sampling_protocol": PROTOCOL,
        "scheduled_at": scheduled(day, pool).isoformat(), "recorded_at": now.isoformat(),
        "capture_attempted": attempted, "coverage": "incomplete" if attempted else "not_attempted",
        "complete_proxy_window": False,
        "failure_reason": ("collector_failed_before_evidence" if attempted
                           else "missed_same_beijing_day_deadline"),
        "event_n": None, "exact_code_han_sample": None})


def process(root, day, pool, now, status_only=False, calibration=False):
    reason = ("missed_before_protocol_launch" if (day, pool) < DENSITY_START
              else "no_authorized_fixed_window_source")
    record_status(root, day, pool, reason, now)
    if not calibration and not (DENSITY_START <= (day, pool) <= DENSITY_END):
        return
    suffix = pool + ("-calibration" if calibration else "") + ".json"
    path = root / "jetstream" / day.isoformat() / suffix
    if path.exists():
        return
    # The registered same-day deadline is stricter than the public relay's lookback.
    if not calibration and day < now.astimezone(TZ).date():
        missing_proxy(path, day, pool, now, attempted=False)
        return
    if status_only:
        return
    args = [sys.executable, str(ROOT / "collect_jetstream_proxy.py"), "--date",
            day.isoformat(), "--pool", pool, "--out", str(path.resolve()),
            "--max-seconds", "60", "--span-minutes", "5"]
    if calibration:
        args.append("--calibration")
    try:
        subprocess.run(args, cwd=ROOT, timeout=120, check=False)
    except subprocess.TimeoutExpired:
        pass
    if not path.exists():
        missing_proxy(path, day, pool, datetime.now(TZ), attempted=True, calibration=calibration)


def reconcile(root, now, status_only=False):
    for day, pool in due_windows(now):
        process(root, day, pool, now, status_only=status_only)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", type=date.fromisoformat)
    p.add_argument("--pool", choices=WINDOWS)
    p.add_argument("--root", type=Path, default=ROOT / "data/prospective")
    p.add_argument("--calibration", action="store_true")
    p.add_argument("--status-only", action="store_true",
                   help="record missing primary and expired proxy receipts without connecting")
    p.add_argument("--reconcile", action="store_true", help="process every scheduled window due")
    a = p.parse_args(argv)
    now = datetime.now(TZ)
    if a.reconcile:
        if a.date or a.pool or a.calibration:
            p.error("do not combine reconciliation with a specific window")
        reconcile(a.root, now, a.status_only)
        return 0
    if a.date is None or a.pool is None:
        p.error("specify --reconcile or both --date and --pool")
    if not START <= a.date <= now.date():
        p.error("date outside registered prospective period")
    if a.calibration and (a.date, a.pool) != (START, "early"):
        p.error("only the launch morning was registered for calibration")
    if (a.date, a.pool) < DENSITY_START and not (a.calibration or a.status_only):
        p.error("first day morning is calibration only")
    if now < datetime.combine(a.date, time(WINDOWS[a.pool][1]), TZ):
        p.error("window not closed")
    process(a.root, a.date, a.pool, now, a.status_only, a.calibration)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
