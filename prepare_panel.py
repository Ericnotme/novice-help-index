"""Prepare fixed-window index inputs from an authorized export and independent capture ledger."""
import argparse
import csv
import json
from collections import Counter
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from index_pipeline import iso, read_csv

SHANGHAI = ZoneInfo("Asia/Shanghai")
EXPORT_FIELDS = {"post_id", "asset", "author_key", "text", "published_at", "observed_at"}
CAPTURE_FIELDS = {"date", "pool", "asset", "complete", "finished_at"}
POST_COLUMNS = ["post_id", "date", "pool", "asset", "text", "author_key", "available_date"]
COVERAGE_COLUMNS = ["date", "pool", "asset", "complete"]


def instant(value):
    # Explicit offset prevents a UTC export being mistaken for Shanghai time.
    if not isinstance(value, str) or not value.strip():
        raise ValueError("empty timestamp")
    stamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("timestamp must include timezone offset")
    return stamp.astimezone(SHANGHAI)


def windows_from(config):
    specs = config["windows"]
    if set(specs) != set(config["pools"]) or not specs or not config["assets"]:
        raise ValueError("Provide one fixed window per pool and at least one asset")
    windows = {}
    for pool, (start, end) in specs.items():
        start, end = time.fromisoformat(start), time.fromisoformat(end)
        if start.tzinfo or end.tzinfo or start >= end:
            raise ValueError("Pool windows require same-day Shanghai clock times with start < end")
        if any(start < b and a < end for a, b in windows.values()):
            raise ValueError("Unlabeled exports require non-overlapping pool windows")
        windows[pool] = (start, end)
    return windows


def prepare(config, exports, captures):
    windows = windows_from(config)
    assets = config["assets"]
    capture_counts, post_counts = Counter(), Counter()
    cells = {}
    for r in captures:
        day, pool, asset = iso(r["date"]), r["pool"], r["asset"]
        key = (day, pool, asset)
        if pool not in windows or asset not in assets or r["complete"] not in {"0", "1"}:
            raise ValueError(f"Unknown capture key or invalid completion flag at {key}")
        if key in cells:
            raise ValueError(f"Duplicate capture cell {key}; supply its original dated manifest")
        try:
            finish = instant(r["finished_at"])
        except (ValueError, OverflowError):
            reason = "bad_finish_timestamp"
        else:
            if r["complete"] == "0":
                reason = "reported_incomplete"
            elif finish.date() != day:
                reason = "finished_on_other_shanghai_date"
            elif finish.time() < windows[pool][1]:
                reason = "finished_before_window_closed"
            else:
                reason = "complete"
        cells[key] = finish if reason == "complete" else None
        capture_counts[reason] += 1
    if not cells:
        raise ValueError("The independent capture ledger must contain at least one observation day")

    # Retain the first eligible version actually seen. A later edit cannot replace it.
    earliest = {}
    conflicts = set()
    for r in exports:
        asset = r["asset"]
        if asset not in assets:
            post_counts["outside_asset_universe"] += 1
            continue
        if not all((r[k] or "").strip() for k in ("post_id", "author_key", "text")):
            post_counts["missing_key_or_text"] += 1
            continue
        try:
            published, observed = instant(r["published_at"]), instant(r["observed_at"])
        except (ValueError, OverflowError):
            post_counts["bad_timestamp"] += 1
            continue
        day = published.date()
        if observed < published or observed.date() != day:
            post_counts["observed_before_publication_or_later_day"] += 1
            continue
        pool = next((p for p, (a, b) in windows.items() if a <= published.time() < b), None)
        if pool is None:
            post_counts["outside_publication_window"] += 1
            continue
        finish = cells.get((day, pool, asset))
        if finish is None:
            post_counts["absent_or_incomplete_capture"] += 1
            continue
        if observed > finish:
            post_counts["observed_after_capture_closed"] += 1
            continue
        key = (day, pool, asset, r["post_id"])
        previous = earliest.get(key)
        record = {k: r[k] for k in ("post_id", "asset", "text", "author_key")}
        record.update(date=day.isoformat(), pool=pool, available_date=observed.date().isoformat())
        if previous:
            post_counts["duplicate_or_revision"] += 1
            if observed == previous[0] and record != previous[1]:
                conflicts.add(key)
        if previous is None or observed < previous[0]:
            earliest[key] = observed, record
            conflicts.discard(key)
    if conflicts:
        raise ValueError("Conflicting versions at the earliest observation time; reconcile export versions")

    dates = [key[0] for key in cells]
    first, last = min(dates), max(dates)
    coverage = []
    day = first
    while day <= last:
        for pool in windows:
            for asset in sorted(assets):
                key = (day, pool, asset)
                if key not in cells:
                    capture_counts["missing_cell"] += 1
                coverage.append(dict(date=day.isoformat(), pool=pool, asset=asset,
                                     complete=int(cells.get(key) is not None)))
        day += timedelta(days=1)
    posts = [earliest[key][1] for key in sorted(earliest)]
    audit = {"timezone": "Asia/Shanghai", "input_export_rows": len(exports),
             "input_capture_rows": len(captures), "accepted_posts": len(posts),
             "coverage_cells": len(coverage), "complete_cells": capture_counts["complete"],
             "capture_reasons": dict(sorted(capture_counts.items())),
             "excluded_export_rows": dict(sorted(post_counts.items())),
             "dates": [first.isoformat(), last.isoformat()]}
    return posts, coverage, audit


def write_table(path, fields, data):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        writer.writerows(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "export", "captures", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    inputs = {p.resolve() for p in (args.config, args.export, args.captures)}
    if any((args.out / name).resolve() in inputs for name in ("posts.csv", "coverage.csv", "audit.json")):
        parser.error("Use a separate output directory to preserve original inputs")
    config = json.loads(args.config.read_text(encoding="utf-8"))
    posts, coverage, audit = prepare(config, read_csv(args.export, EXPORT_FIELDS),
                                     read_csv(args.captures, CAPTURE_FIELDS))
    args.out.mkdir(parents=True, exist_ok=True)
    write_table(args.out / "posts.csv", POST_COLUMNS, posts)
    write_table(args.out / "coverage.csv", COVERAGE_COLUMNS, coverage)
    (args.out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: audit[k] for k in ("accepted_posts", "coverage_cells", "complete_cells")}))


if __name__ == "__main__":
    main()
