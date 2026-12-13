"""Count due slots, not just successful receipts. No proxy enters H2."""
import argparse
from collections import Counter
from datetime import datetime, time, timedelta
import json
from pathlib import Path

if __package__:
    from .prospective_window import ASSETS, DENSITY_END, PROTOCOL, START, TZ, WINDOWS, due_windows, scheduled
else:
    from prospective_window import ASSETS, DENSITY_END, PROTOCOL, START, TZ, WINDOWS, due_windows, scheduled


def stamp(value):
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.utcoffset() is None:
        raise ValueError("receipt requires a timezone offset")
    return dt.astimezone(TZ)


def read_slot(root, ledger, day, pool, now):
    """Only read the canonical filename, and only after its actual receipt time."""
    path = root / ledger / day.isoformat() / (pool + ".json")
    if not path.exists():
        return None
    row = json.loads(path.read_text(encoding="utf-8"))
    if (row.get("date_beijing"), row.get("pool")) != (day.isoformat(), pool):
        raise ValueError(f"receipt does not match scheduled slot: {path}")
    received = (row.get("capture_finished_at_utc") or row.get("capture_finished_at")
                or row.get("recorded_at"))
    if not received:
        raise ValueError(f"missing receipt time: {path}")
    if stamp(received) > now:
        return None
    if ledger == "xhs-status":
        if row.get("data_kind") != "primary_xhs_status_only":
            raise ValueError(f"wrong primary receipt type: {path}")
    elif (row.get("data_kind") != "third_party_prospective_proxy"
          or row.get("run_kind") != "prospective_proxy" or row.get("main_h2_eligible") is not False
          or row.get("sampling_protocol") != PROTOCOL or row.get("requested_span_minutes") != 5):
        raise ValueError(f"wrong proxy protocol: {path}")
    return row


def check_complete(row, day, pool):
    start = datetime.combine(day, time(WINDOWS[pool][0]), TZ)
    end = start + timedelta(minutes=5)
    finish = stamp(row["capture_finished_at_utc"])
    if not (row.get("capture_attempted", True) is True
            and row.get("coverage") == "observed_stream_bracketed"
            and not row.get("failure_reason")
            and stamp(row["window_start_utc"]) == start and stamp(row["window_end_utc"]) == end
            and stamp(row["first_event_at"]) <= start and stamp(row["last_event_at"]) >= end
            and end <= stamp(row["capture_started_at_utc"]) <= finish and finish.date() == day
            and set(row["exact_code_han_sample"]) == set(ASSETS)):
        raise ValueError(f"invalid completion evidence for {day} {pool}")


def summarize(root, now=None):
    now = now if now is not None else datetime.now(TZ)
    slots = list(due_windows(now))
    primary = []
    primary_missing = []
    complete, failures, expired, missing = [], Counter(), [], []
    counts, zeros, per_day = Counter(), Counter(), {}
    delays = {}
    for day, pool in slots:
        key = f"{day}/{pool}"
        xhs = read_slot(root, "xhs-status", day, pool, now)
        if xhs is None:
            primary_missing.append(key)
        else:
            primary.append(xhs)
        if (day, pool) > DENSITY_END:
            continue
        row = read_slot(root, "jetstream", day, pool, now)
        if row is None:
            missing.append(key)
            continue
        if row.get("capture_attempted") is False:
            if (row.get("failure_reason") != "missed_same_beijing_day_deadline"
                    or stamp(row["recorded_at"]).date() <= day
                    or row.get("complete_proxy_window") is not False):
                raise ValueError(f"invalid expiry: {key}")
            expired.append(key)
            continue
        if row.get("capture_started_at_utc"):
            delays[key] = int((stamp(row["capture_started_at_utc"]) - scheduled(day, pool)).total_seconds())
        if row.get("complete_proxy_window") is not True:
            failures[row.get("failure_reason") or "unknown"] += 1
            continue
        check_complete(row, day, pool)
        complete.append(row)
        for asset, cell in row["exact_code_han_sample"].items():
            n = cell.get("eligible_authors")
            if n == 0:
                zeros[asset] += 1
            if cell.get("denominator_gate") is True:
                if n is not None and n < 30:
                    raise ValueError(f"invalid author gate: {key}")
                counts[asset] += 1
                per_day.setdefault((day, asset), set()).add(pool)
    both = Counter(a for (_, a), pools in per_day.items() if pools == set(WINDOWS))
    due = sum(slot <= DENSITY_END for slot in slots)
    prelaunch = read_slot(root, "xhs-status", START, "early", now)
    calibrations = undated = 0
    for path in (root / "jetstream" / START.isoformat()).glob("early-calibration*.json"):
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("run_kind") == "calibration":
            if not row.get("capture_finished_at_utc"):
                undated += 1
            elif stamp(row["capture_finished_at_utc"]) <= now:
                calibrations += 1
    return {
        "as_of_beijing": now.astimezone(TZ).isoformat(),
        "primary_status": ("needs_private_source_verification" if any(r.get("main_h2_eligible")
                           for r in primary) else "source_blocked"),
        "prelaunch_primary_status_records": int(prelaunch is not None),
        "primary_windows_due": len(slots),
        "primary_window_status_records": len(primary),
        "primary_missing_receipts": primary_missing,
        "primary_complete_windows": sum(r.get("complete") is True for r in primary),
        "primary_reasons": dict(Counter(r.get("failure_reason", "unknown") for r in primary)),
        "calibration_windows": calibrations + undated,
        "calibrations_without_receipt_time_in_archive": undated,
        "density_pilot_target_windows": 14,
        "proxy_5min_due": due,
        "proxy_5min_missing_receipts": missing,
        "proxy_5min_expired_unattempted": expired,
        "proxy_5min_attempted": len(complete) + sum(failures.values()),
        "proxy_5min_complete": len(complete),
        "proxy_5min_complete_fraction_of_due": len(complete) / due if due else None,
        "proxy_5min_failures": dict(failures),
        "proxy_start_minus_schedule_seconds": delays,
        "complete_proxy_counts": {k: sum(r["window_counts"].get(k, 0) for r in complete)
                                  if complete else None for k in ("create", "han_text_creates")},
        "exact_zero_author_windows_by_asset": {a: zeros[a] for a in ASSETS},
        "eligible_windows_by_asset": {a: counts[a] for a in ASSETS},
        "both_windows_eligible_asset_days": {a: both[a] for a in ASSETS},
        "proxy_status": "density_only_insufficient_for_prediction",
        "primary_prediction_status": "not_evaluable_without_admissible_source_and_mature_labels",
        "primary_delta_brier": None,
        "next_gate": "Authorized fixed windows, independent labels and 19 point-in-time controls; "
                     "then 252 training sessions, embargo and matured outcomes",
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("data/prospective"))
    p.add_argument("--as-of", type=stamp, help="ISO timestamp including timezone offset")
    a = p.parse_args()
    print(json.dumps(summarize(a.root, a.as_of), indent=2, ensure_ascii=False))
