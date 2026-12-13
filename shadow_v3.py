"""Freeze only the content component of two pre-specified exploratory logits.

No raw dashboard text, quotes, or author IDs. Price inputs must be supplied
separately, with timestamps. This never feeds the five-ETF experiment.
"""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import math
import statistics

SH = timezone(timedelta(hours=8))
MODEL = Path(__file__).resolve().parent / "experiments/third_party_proxy/frozen-v3.json"
ARMS = ("strong", "plus_residual")
SECTORS = ("nasdaq", "gold", "cpo", "semiconductor")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dot(model, arm, entries):
    return math.fsum(model[arm][i]*v for i, v in entries.items())


def content_parts(latest, model):
    result = {}
    for name in SECTORS:
        row = latest["sectors"][name]
        d = row["details"]
        n, new, h, spam, total = (d[k] for k in ("valid_posts", "newbie_posts", "pure_newbie",
                                                   "spam_posts", "total_posts"))
        if (any(type(v) is not int for v in (n, new, h, spam, total)) or
                not 0 <= h <= new <= n or not n or spam < 0 or spam+n != total):
            raise ValueError("inconsistent proxy counts")
        terms = {0: 1, 8: math.log1p(n), 9: d["avg_sentiment"], 10: d["mom_buy_index"],
                 11: d["mom_sell_index"], 26: spam/total, 27: row["index"], 28: h/n}
        if any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 100
               for v in terms.values()):
            raise ValueError("invalid aggregate field")
        terms.update({j+11: terms[j]**2 for j in range(8, 12)})
        terms.update({j: int(name == s) for j, s in enumerate(SECTORS[1:], 23)})
        result[name] = {arm: dot(model, arm, terms) for arm in ARMS}
    return result


def seal(latest, snapshot, root):
    at = datetime.fromisoformat(snapshot["fetched_at"].replace("Z", "+00:00"))
    stamp = datetime.fromisoformat(snapshot["timestamp"].replace("Z", "+00:00"))
    if at.utcoffset() is None or stamp.utcoffset() is None:
        raise ValueError("timezone required")
    blob = MODEL.read_bytes()
    model = json.loads(blob)
    if stamp > at or at-stamp > timedelta(hours=36):
        raise ValueError("future or stale proxy release")
    file = root / (at.astimezone(SH).date().isoformat()+".json")
    if file.exists():
        return False
    # One release cannot be counted more than once even if the upstream is stale.
    for prev in sorted(root.glob("????-??-??.json"), reverse=True)[:1]:
        prior = json.loads(prev.read_text())
        if snapshot["timestamp"] <= prior["source_at"]:
            return False
    parts = content_parts(latest, model)
    data = {"experiment": model["experiment"], "main_h2_eligible": False,
            "status": "content_sealed_market_inputs_pending",
            "observed_at": snapshot["fetched_at"], "source_at": snapshot["timestamp"],
            "model_sha256": sha(blob), "content_logits_including_intercept": parts}
    root.mkdir(parents=True, exist_ok=True)
    with file.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(data, indent=2, allow_nan=False)+"\n")
    return True


def price_terms(c, v, market):
    """Newest of the 21 aligned closed sessions is the final element."""
    if any(len(seq) != 21 or not all(math.isfinite(a) and a > 0 for a in seq)
           for seq in (c, v, market)):
        raise ValueError("need 21 complete sessions")
    def vol(seq):
        return statistics.pstdev(math.log(b/a) for a, b in zip(seq, seq[1:]))
    x = [c[-1]/c[-1-k]-1 for k in (1, 5, 20)]
    x += [vol(c), v[-1]/statistics.median(v[-20:]), market[-1]/market[-21]-1, vol(market)]
    return {**dict(enumerate(x, 1)), **dict(enumerate([val**2 for val in x], 12))}


def combine(seal_row, series, observed_times, next_open):
    """Replay from contemporaneous private quotes only. No future labels read."""
    raw = MODEL.read_bytes()
    model = json.loads(raw)
    cutoff = datetime.fromisoformat(seal_row["observed_at"].replace("Z", "+00:00"))
    if (seal_row["model_sha256"] != sha(raw) or seal_row["main_h2_eligible"] is not False
            or seal_row["experiment"] != model["experiment"]
            or seal_row["status"] != "content_sealed_market_inputs_pending"):
        raise ValueError("wrong model or study")
    released = datetime.fromisoformat(seal_row["source_at"].replace("Z", "+00:00"))
    if (len(observed_times) != 21 or any(t > cutoff for t in observed_times)
            or not released <= cutoff < next_open <= released+timedelta(hours=36)):
        raise ValueError("unavailable market feature, late receipt or stale release")
    results = {}
    for name in SECTORS:
        x = price_terms(series[name]["close"], series[name]["volume"], series["market"]["close"])
        results[name] = {}
        for arm in ARMS:
            z = dot(model, arm, x) + seal_row["content_logits_including_intercept"][name][arm]
            if not math.isfinite(z):
                raise ValueError("bad logit")
            results[name][arm] = 1/(1+math.exp(-max(-700, min(700, z))))
    return results


def replay(receipts, sessions, quotes, as_of):
    """Match latest valid receipt to a single common open. Return only paired, complete days.

    sessions are sorted (open_at, close_at) pairs. Quotes are indexed by sector and
    local date with adjusted open, close, volume, available_at. Calendar completeness,
    availability and vintage evidence must be independently attested by the holder.
    """
    from bisect import bisect_right
    from collections import Counter

    opens, closes = zip(*sessions)
    if (list(opens) != sorted(set(opens)) or any(o >= c for o, c in sessions)
            or any(a >= b for a, b in zip(closes, opens[1:]))):
        raise ValueError("invalid session schedule")
    ledger, latest, reasons = [], {}, Counter()
    for record in receipts:
        at = datetime.fromisoformat(record["observed_at"].replace("Z", "+00:00"))
        release = datetime.fromisoformat(record["source_at"].replace("Z", "+00:00"))
        i = bisect_right(opens, at)
        k = bisect_right(closes, at)
        if at > as_of or i == len(opens) or k < 21 or i != k or opens[i]-release > timedelta(hours=36):
            reasons["stale_or_unaligned_receipt"] += 1
            continue
        if i in latest:
            reasons["superseded"] += 1
        if i not in latest or at > latest[i][0]:
            latest[i] = at, record
    for i, (at, seal_row) in sorted(latest.items()):
        series, times = {}, []
        try:
            for s in (*SECTORS, "market"):
                bars = [quotes[s][o.astimezone(SH).date()] for o in opens[i-21:i]]
                series[s] = {f: [q[f] for q in bars] for f in ("close", "volume")}
                if any(q["available_at"] < c for q, c in zip(bars, closes[i-21:i])):
                    raise ValueError("premature closing quote")
                times.append([q["available_at"] for q in bars])
        except KeyError:
            reasons["missing_pricing_history"] += 1
            continue
        available = [max(t) for t in zip(*times)]
        if max(available) > at:
            reasons["late_pricing_history"] += 1
            continue
        pp = combine(seal_row, series, available, opens[i])
        if i+20 > len(opens) or closes[i+19] > as_of:
            reasons["pending_outcome"] += 1
            continue
        batch = []
        for s in SECTORS:
            bars = [quotes[s].get(o.astimezone(SH).date()) for o in opens[i:i+20]]
            if any(not q or not c <= q["available_at"] <= as_of or
                   not all(math.isfinite(q[f]) and q[f] > 0 for f in ("open", "close", "volume"))
                   for q, c in zip(bars, closes[i:i+20])):
                break
            y = int(min(q["close"] for q in bars) <= .9*bars[0]["open"])
            batch.append(dict(asset=s, trade_date=opens[i].astimezone(SH).date().isoformat(),
                              y=y, pred_p0=pp[s]["strong"], pred_p2=pp[s]["plus_residual"]))
        if len(batch) == len(SECTORS):
            ledger.extend(batch)
        else:
            reasons["unusable_outcome"] += 1
    return ledger, dict(reasons)
