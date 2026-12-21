"""Refresh the public four-sector snapshot from the upstream dashboard."""

import argparse
import fcntl
import http.client
import json
import math
import os
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path


SOURCE = "https://sh.gjol.vip/mom/data/dashboard_data.json"
SECTORS = ("nasdaq", "gold", "cpo", "semiconductor")
HISTORY_LENGTH = 14
MAX_BYTES = 2 * 1024 * 1024
DEFAULT_PATH = Path(__file__).resolve().parent / "novice-help-index" / "snapshot.json"


def utc_text(value):
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def source_time(value):
    if not isinstance(value, str) or "T" not in value:
        raise ValueError("timestamp must be an ISO datetime")
    timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    # The source emits UTC timestamps without an offset.
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    return timestamp.astimezone(timezone.utc)


def source_date(value):
    if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
        raise ValueError("date must use YYYY-MM-DD")
    return value


def percentage(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("expected a finite value between 0 and 100")
    return value


def sector_summary(record):
    details = record["details"]
    valid = details["valid_posts"]
    newbie = details["newbie_posts"]
    if type(valid) is not int or type(newbie) is not int or not 0 <= newbie <= valid:
        raise ValueError("invalid sector post counts")
    return {
        "index": percentage(record["index"]),
        "details": {
            "newbie_posts": newbie,
            "valid_posts": valid,
            "newbie_ratio": percentage(details["newbie_ratio"]),
        },
    }


def recent_history(raw_history, as_of, sectors):
    scores = {}
    for sector in SECTORS:
        for record in raw_history[sector]:
            day = source_date(record["date"])
            if day > as_of:
                raise ValueError("history extends beyond latest source date")
            scores.setdefault(day, {})[sector] = record["index"]
    # Old source days can be incomplete. Publish only complete four-sector rows.
    days = sorted(day for day, values in scores.items() if len(values) == len(SECTORS))
    rows = [
        {"date": day, "scores": {s: percentage(scores[day][s]) for s in SECTORS}}
        for day in days[-HISTORY_LENGTH:]
    ]
    if not rows or rows[-1]["date"] != as_of or rows[-1]["scores"] != {
        s: sectors[s]["index"] for s in SECTORS
    }:
        raise ValueError("latest source scores disagree with sector history")
    return rows


def build_snapshot(payload, fetched_at):
    latest = payload["latest"]
    day = source_date(latest["date"])
    stamp = source_time(latest["timestamp"])
    if stamp > fetched_at + timedelta(minutes=5):
        raise ValueError("source timestamp is in the future")
    if day not in (stamp.date().isoformat(), stamp.astimezone(timezone(timedelta(hours=8))).date().isoformat()):
        raise ValueError("source date disagrees with source timestamp")
    sectors = {sector: sector_summary(latest["sectors"][sector]) for sector in SECTORS}
    return {
        "date": day,
        "timestamp": utc_text(stamp),
        "fetched_at": utc_text(fetched_at),
        "sectors": sectors,
        "history": recent_history(payload["sector_history"], day, sectors),
    }


def fetch_snapshot(*, include_latest=False):
    request = urllib.request.Request(
        SOURCE, headers={"Accept": "application/json", "User-Agent": "novice-help-index/1.0"}
    )
    # Only retry transient gateway failures on the same public GET. Keep
    # validation, first observation time, publication and sealing outside the loop.
    for delay in (5, 20, None):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                body = response.read(MAX_BYTES + 1)
            break
        except urllib.error.HTTPError as exc:
            if (delay is None or exc.code not in (502, 503, 504)
                    or (exc.headers and exc.headers.get("Retry-After") is not None)):
                raise
            exc.close()
            print(f"Dashboard HTTP {exc.code}, retrying in {delay}s", file=sys.stderr)
            time.sleep(delay)
    if len(body) > MAX_BYTES:
        raise ValueError("source exceeds the 2 MiB response limit")
    payload = json.loads(body)
    snapshot = build_snapshot(payload, datetime.now(timezone.utc))
    return (snapshot, payload["latest"]) if include_latest else snapshot


def publish(snapshot, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Take a directory lock around compare-and-replace, including first publication.
    directory = os.open(path.parent, os.O_RDONLY)
    temporary = None
    try:
        fcntl.flock(directory, fcntl.LOCK_EX)
        if path.exists():
            old = json.loads(path.read_bytes())
            old_day = source_date(old["date"])
            if snapshot["date"] < old_day:
                raise ValueError("source date regressed")
            if "timestamp" in old and source_time(snapshot["timestamp"]) < source_time(old["timestamp"]):
                raise ValueError("source timestamp regressed")
            if "fetched_at" in old and source_time(snapshot["fetched_at"]) < source_time(old["fetched_at"]):
                raise ValueError("newer refresh already published")
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(snapshot, handle, indent=2, allow_nan=False)
            handle.write("\n")
            os.fchmod(handle.fileno(), 0o644)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        os.close(directory)
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, default=DEFAULT_PATH, nargs="?")
    parser.add_argument("--seal-dir", type=Path)
    args = parser.parse_args()
    path = args.output
    try:
        snapshot, latest = fetch_snapshot(include_latest=True)
        publish(snapshot, path)
    except (ValueError, KeyError, TypeError, OverflowError, OSError, http.client.HTTPException) as exc:
        print(f"Refresh failed; retained previous snapshot: {exc}", file=sys.stderr)
        return 1
    if args.seal_dir:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from shadow_v3 import seal
        try:
            print("New third-party content receipt:", seal(latest, snapshot, args.seal_dir))
        except (ValueError, KeyError, TypeError, OverflowError, OSError) as exc:
            print(f"::warning::Proxy seal unavailable ({type(exc).__name__}). No new receipt assumed.")
    print(f"Saved {path} for {snapshot['date']} (source timestamp {snapshot['timestamp']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
