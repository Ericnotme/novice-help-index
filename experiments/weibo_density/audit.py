"""Aggregate-only historical coverage audit. No API keys, user rows or signals."""
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from index_pipeline import Copies
from v2_labels import CLASSIFIER_VERSION, classify

SOURCE = "https://huggingface.co/datasets/Matthewfung/weibo_stock_2024"
REVISION = "09299fc4ae434acbb1a666769c47f66b9aa5dbe1"
FILE = "main_data.csv"
N_BYTES = 120389926
SHA256 = "b62f0b99f94d752dae6a079d1e6c01b33b90bc7a8bca5662815cf0520d7f0b7f"
TICKERS = ("510050", "510300", "510500", "512100", "159915")
MATCH = re.compile(r"(?<![0-9])(" + "|".join(TICKERS) + r")(?![0-9])")
HOURS = (8, 20)
MIN_AUTHORS = 30


def verified_lines(stream):
    digest = hashlib.sha256()
    n = 0
    for line in stream:
        n += len(line)
        if n > N_BYTES:
            raise ValueError("Unexpected source length")
        digest.update(line)
        yield line.decode("utf-8")
    if n != N_BYTES or digest.hexdigest() != SHA256:
        raise ValueError("File incomplete or checksum differs")


def broad_counts(rows, split):
    """Exploratory only. Keep the earliest eligible post per author per pool."""
    counts = Counter()
    for day in sorted(rows):
        copies = Copies()
        seen = set()
        by_pool = Counter()
        for stamp, pid, uid, body in sorted(rows[day]):
            if split and stamp.hour not in HOURS:
                continue
            pool = stamp.hour if split else 0
            if copies.repeated(body):
                continue
            label = classify(body)
            if not label.eligible or (pool, uid) in seen:
                continue
            seen.add((pool, uid))
            by_pool[pool] += 1
            counts["eligible_author_pools"] += 1
            counts["candidate_novice_author_pools"] += int(label.label == "novice")
        passed = all(by_pool[p] >= MIN_AUTHORS for p in (HOURS if split else (0,)))
        counts["days_meeting_density_only"] += int(passed)
    return dict(counts)


def audit(lines):
    reader = csv.DictReader(lines, strict=True)
    required = {"id", "user_id", "微博正文", "发布时间"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("Missing columns")
    post_ids = set()
    all_days = defaultdict(list)
    authors = defaultdict(set)
    hourly = Counter()
    totals = Counter()
    in_window = Counter()
    matched_rows = 0
    for row in reader:
        try:
            stamp = datetime.fromisoformat(row["发布时间"])
        except (TypeError, ValueError):
            raise ValueError("Timestamp unavailable") from None
        if stamp.tzinfo is not None:
            raise ValueError("Expected original offset-naive timestamps")
        pid, uid, body = row["id"], row["user_id"], row["微博正文"]
        if None in row or not pid or not uid or body is None or pid in post_ids:
            raise ValueError("Malformed row, missing identity or duplicate post")
        post_ids.add(pid)
        day = stamp.date()
        all_days[day].append((stamp, pid, uid, body))
        hits = set(MATCH.findall(body))
        totals.update(hits)
        if stamp.hour in HOURS:
            hourly[day, stamp.hour] += 1
            matched_rows += int(bool(hits))
            in_window.update(hits)
            for code in hits:
                authors[day, stamp.hour, code].add(uid)
    if not all_days:
        raise ValueError("No observations")
    n_days = (max(all_days) - min(all_days)).days + 1
    return {
        "scope": "retrospective_weibo_density_only",
        "start": min(all_days).isoformat(), "end": max(all_days).isoformat(),
        "calendar_days": n_days, "days_with_posts": len(all_days),
        "unique_posts": len(post_ids),
        "assumed_hours_china": list(HOURS), "windows_with_any_posts": len(hourly),
        "posts_in_windows": sum(hourly.values()),
        "window_posts_with_any_code": matched_rows,
        "all_hours_post_code_counts": {c: totals[c] for c in TICKERS},
        "window_post_code_counts": {c: in_window[c] for c in TICKERS},
        "planned_asset_windows": n_days * len(HOURS) * len(TICKERS),
        "asset_windows_with_hits": len(authors),
        "max_distinct_authors_before_filters": max(map(len, authors.values()), default=0),
        "min_authors": MIN_AUTHORS,
        "asset_windows_meeting_raw_density": sum(len(v) >= MIN_AUTHORS for v in authors.values()),
        "exploratory_all_topics": {
            "classifier": CLASSIFIER_VERSION,
            "two_windows": broad_counts(all_days, True),
            "all_hours": broad_counts(all_days, False),
        },
        "primary_eligible": False, "purity": None, "delta_brier": None,
    }


def main():
    url = f"{SOURCE}/resolve/{REVISION}/{FILE}"
    with urlopen(url, timeout=120) as stream:
        report = audit(verified_lines(stream))
    report.update(source=SOURCE, revision=REVISION, file=FILE, bytes=N_BYTES, sha256=SHA256)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
