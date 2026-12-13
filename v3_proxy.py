"""Historical public aggregates for v3. Never a replacement for audited v2 sources."""
import argparse
import csv
import json
import math
from bisect import bisect_right
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from statistics import fmean, pstdev
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from experiments.v3_quotes import DAYS
from v2_labels import classify_label, CLASSIFIER_VERSION

ROOT = Path(__file__).resolve().parent
TZ = ZoneInfo("Asia/Shanghai")
SOURCE = "https://sh.gjol.vip/mom/data/history.json"
CONF = json.loads((ROOT / "config/protocol-v3.json").read_text())
CFG = CONF["proxy"]
FIELDS = ("valid_posts", "newbie_posts", "total_posts", "spam_posts",
          "avg_sentiment", "mom_buy_index", "mom_sell_index")
ASSETS = CFG["assets"]


def timestamp(s):
    value = datetime.fromisoformat(s)
    # Deployment timer runs at 15:30 UTC. Naive source timestamps are system time.
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(TZ)


def local(day, hour, minute=0):
    return datetime.fromisoformat(day).replace(tzinfo=TZ, hour=hour, minute=minute)


def numeric_snapshot(raw):
    records = json.loads(raw)["records"]
    seen = set()
    rows, counts = [], Counter()
    for r in records:
        d = date.fromisoformat(r["date"]).isoformat()
        if d > CFG["last_source_day"]:
            continue
        counts["source_records"] += 1
        if d in seen and d >= CFG["first_source_day"]:
            raise ValueError("Duplicate source date")
        seen.add(d)
        if not r.get("timestamp"):
            counts["no_timestamp"] += 1
            continue
        if d < CFG["first_source_day"]:
            counts["before_start_with_timestamp"] += 1
            continue
        obs = timestamp(r["timestamp"])
        if obs.astimezone(timezone.utc).date().isoformat() != d:
            raise ValueError("Source date / UTC mismatch")
        for sector, asset in ASSETS.items():
            data = r["sectors"].get(sector)
            if not data or not data.get("details"):
                counts["absent_asset"] += 1
                continue
            vals = {k: data["details"][k] for k in FIELDS}
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in vals.values()):
                raise ValueError("Bad numeric aggregate")
            if (not all(type(vals[k]) is int for k in FIELDS[:4])
                    or not 0 <= vals["newbie_posts"] <= vals["valid_posts"] <= vals["total_posts"]
                    or vals["valid_posts"] + vals["spam_posts"] != vals["total_posts"]
                    or not all(0 <= vals[k] <= 100 for k in FIELDS[4:])):
                raise ValueError("Inconsistent source counts or scores")
            # A title slot is not an independently sampled author. No text or URL leaves memory.
            titles = data.get("top_newbie_posts", [])
            if len(titles) > 5:
                raise ValueError("Upstream selection rule changed")
            help_n = 0
            for t in titles:
                pd = (t.get("date") or "")[:10]
                if pd and pd > obs.date().isoformat():
                    raise ValueError("Post dated after record")
                counts["title_slots"] += 1
                counts["old_or_undated_titles"] += int(not pd or pd < d)
                if classify_label(t["title"], asset) == "novice":
                    help_n += 1
                    counts["help_titles"] += 1
            rows.append(dict(source_date=d, observed=obs.isoformat(), asset=asset,
                             slots=len(titles), help_n=help_n, **vals))
    rows.sort(key=lambda r: (r["observed"], r["asset"]))
    if not rows or rows[-1]["source_date"] != CFG["last_source_day"]:
        raise ValueError("Incomplete historical archive")
    return rows, dict(counts)


def collect(raw, out, expected=None):
    out = out.resolve()
    if out == ROOT or (ROOT in out.parents and ROOT / "private" not in out.parents):
        raise ValueError("Use a fresh subdirectory under private/")
    rows, counts = numeric_snapshot(raw)
    body = (json.dumps(rows, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n").encode()
    identity = sha256(body).hexdigest()
    if expected is not None and expected != identity:
        raise ValueError(f"Historical aggregates changed: {identity}")
    meta = dict(url=SOURCE, as_retrieved_utc=datetime.now(timezone.utc).isoformat(),
                raw_sha256=sha256(raw).hexdigest(), numeric_sha256=identity,
                counts=counts, rows=len(rows), classifier=CLASSIFIER_VERSION,
                timestamp_assumption="Naive timestamp is UTC", point_in_time_verified=False)
    out.mkdir(parents=True, exist_ok=False)
    (out / "aggregates.json").write_bytes(body)
    (out / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


def load_quotes(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    path = folder / "prices.csv"
    if sha256(path.read_bytes()).hexdigest() != meta["prices_sha256"]:
        raise ValueError("Quote fingerprint mismatch")
    bars = {a: [] for a in [*ASSETS.values(), CFG["market"]]}
    with path.open() as fp:
        for r in csv.DictReader(fp):
            series = bars[r["asset"]]
            if r["date"] != DAYS[len(series)]:
                raise ValueError("Quote calendar mismatch")
            bar = tuple(float(r[k]) for k in ("open", "close", "volume"))
            if not all(math.isfinite(x) and x > 0 for x in bar):
                raise ValueError("Invalid or untradable daily bar")
            series.append(bar)
    if DAYS[-1] != CFG["last_session"] or not all(len(s) == len(DAYS) for s in bars.values()):
        raise ValueError("Incomplete quote frame")
    return bars, meta


def select(series, days=DAYS):
    """One latest snapshot at the next open. Repeated holiday observations never stack."""
    opens = [local(d, 9, 30) for d in days]
    kept, skipped = {}, Counter()
    for r in series:
        t = timestamp(r["observed"])
        i = bisect_right(opens, t)
        if i == len(days):
            skipped["beyond_last_open"] += 1
            continue
        if i < 22 or t < local(days[i - 1], 15):
            skipped["before_latest_close_or_short_history"] += 1
            continue
        if opens[i] - t > timedelta(hours=CFG["max_age_hours"]):
            skipped["older_than_limit"] += 1
            continue
        key = r["asset"], i
        if key in kept:
            skipped["superseded"] += 1
            if timestamp(kept[key]["observed"]) >= t:
                continue
        kept[key] = r
    return kept, skipped


def vol(closes):
    return pstdev(math.log(x / y) for x, y in zip(closes[1:], closes))


def load_proxy(inputs, variant):
    if variant not in CFG["variants"]:
        raise ValueError("Unregistered proxy")
    source = inputs / "social"
    meta = json.loads((source / "manifest.json").read_text())
    raw = (source / "aggregates.json").read_bytes()
    if sha256(raw).hexdigest() != meta["numeric_sha256"] or meta["classifier"] != CLASSIFIER_VERSION:
        raise ValueError("Changed snapshot or classifier")
    bars, prices = load_quotes(inputs / "quotes")
    kept, skipped = select(json.loads(raw))
    rows = []
    for (a, i), r in sorted(kept.items()):
        if r["valid_posts"] < CFG["min_valid"]:
            skipped["low_valid_posts"] += 1
            continue
        if variant == "titles" and r["slots"] != 5:
            skipped["fewer_than_five_titles"] += 1
            continue
        if variant == "titles":
            n, total = r["help_n"], r["slots"]
        else:
            n, total = r["newbie_posts"], r["valid_posts"]
        past = bars[a][i-22:i]
        c = [b[1] for b in past]
        v = [b[2] for b in past[-20:]]
        m = [b[1] for b in bars[CFG["market"]][i-21:i]]
        controls = {f"ret{j}": c[-1] / c[-1-j] - 1 for j in (1, 5, 20)}
        controls.update(vol20=vol(c[-21:]), volume_ratio=fmean(v[-5:])/fmean(v[:-5]),
                        market_ret20=m[-1]/m[0]-1, market_vol20=vol(m),
                        discussion=math.log1p(r["valid_posts"]), sentiment=r["avg_sentiment"],
                        buy_index=r["mom_buy_index"], sell_index=r["mom_sell_index"])
        outcomes = {}
        for h in CONF["horizons"]:
            future = bars[a][i:i+h]
            if len(future) != h:
                continue
            entry = future[0][0]
            outcomes[h] = dict(ret=future[-1][1]/entry-1,
                               adverse=min(b[1] for b in future)/entry-1,
                               due=local(DAYS[i+h-1], 15).isoformat())
        rows.append(dict(asset=a, i=i, date=DAYS[i], decision=r["observed"],
                         controls=controls, ratio=n/total, count=n, closes=c, outcomes=outcomes))
    audit = dict(status="third_party_exploratory_only", variant=variant,
                 before_signal=len(rows), excluded=dict(skipped), social=meta,
                 quotes={k: prices[k] for k in ("prices_sha256", "first", "last", "rows", "cold_check")})
    return sorted(rows, key=lambda r: (r["i"], r["asset"])), audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    with urlopen(Request(SOURCE, headers={"User-Agent": "financial-research/1.0"}), timeout=70) as f:
        collect(f.read(), args.out, args.expected_sha256)
