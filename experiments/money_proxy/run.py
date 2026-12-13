"""Exploratory Money Stack Exchange / S&P 500 study. No raw text is exported."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ARCHIVE_SHA = "ef2621a7c4f0ad5e52a1daef8b53e34033cd805f944787328ce47b6fd3839cc2"
START, TEST, END = date(2011, 1, 1), date(2018, 1, 1), date(2024, 3, 31)
INVEST = set(("stocks investing stock-markets trading options etf mutual-funds index-fund "
              "dividends stock-analysis stock-exchanges shares investment-strategies "
              "starting-out-investing call-options put-options brokerage stock-valuation "
              "futures shorting-securities").split())
NOVICE = re.compile(
    r"\b(?:newbie|beginner|newcomer|novice|noob|inexperienced)\b|"
    r"\b(?:i(?:'m| am)|we(?:'re| are)) (?:still |quite |a bit |very |fairly |relatively |"
    r"completely |pretty |brand |rather )*new (?:to|at|in)\b|"
    r"\b(?:i|we) (?:have )?(?:no|little|very little) (?:experience|knowledge)\b|"
    r"\b(?:i|we)(?:'ve| have)? (?:only )?just (?:started|begun)\b|"
    r"\b(?:my|our) first (?:time|ever|investment|stock|trade|brokerage|etf)\b|"
    r"\bhow (?:do|can|should) (?:i|we) (?:get )?start(?:ed)?\b")
PANIC = re.compile(r"\b(?:panic|crash|collapse|crisis|fear|scared|worried|bear market|sell.off|recession)\b")
BULL = re.compile(r"\b(?:bull market|bullish|rally|all.time high|miss out|fomo|soar|surge|skyrocket)\b")
PROMO = re.compile(r"\b(?:my referral|affiliate link|promo code|join my|use my code|dm me)\b")
CONTROLS = ["return_1", "return_5", "return_20", "vol_20", "volume_5_over_20",
            "vix", "vix_change_5", "log_invest_questions", "log_invest_authors",
            "first_seen_share", "panic_share", "bull_share"]


def sha(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def initial_questions(rows):
    """Only original title, body and tags sharing the original revision."""
    parts = defaultdict(dict)
    for row in rows:
        k = row["PostHistoryTypeId"]
        if k in {"1", "2", "3"}:
            key = row["PostId"], row["RevisionGUID"]
            if k in parts[key]:
                raise ValueError("duplicate initial revision part")
            parts[key][k] = row
    seen = set()
    for (pid, _), trio in parts.items():
        if "1" not in trio:   # initial titles identify questions, excluding answers
            continue
        if pid in seen:
            raise ValueError("multiple initial titles")
        seen.add(pid)
        yield (pid, trio)


def extract(xml, marker=NOVICE):
    stats = Counter()
    questions = []

    def rows():
        for _, elem in ET.iterparse(xml):
            if elem.tag == "row":
                yield elem.attrib
            elem.clear()

    for pid, trio in initial_questions(rows()):
        stats["questions"] += 1
        if len(trio) != 3 or any(not r.get("Text") for r in trio.values()):
            stats["missing_parts"] += 1
            continue
        users = {r.get("UserId") for r in trio.values()}
        if len(users) != 1 or not next(iter(users)) or int(next(iter(users))) < 1:
            stats["missing_or_inconsistent_author"] += 1
            continue
        when = max(r["CreationDate"] for r in trio.values())
        if date.fromisoformat(when[:10]) >= END:
            stats["outside_end"] += 1
            continue
        text = " ".join((trio["1"]["Text"] + " " + trio["2"]["Text"]).lower().replace("’", "'").split())
        if PROMO.search(text):
            stats["explicit_promo"] += 1
            continue
        invest = bool(INVEST.intersection(trio["3"]["Text"].strip("|").split("|")))
        flags = tuple(int(bool(pattern.search(text))) for pattern in (marker, PANIC, BULL))
        questions.append((when, int(pid), next(iter(users)), invest, *flags))
        stats["investment" if invest else "other"] += 1
        stats["novice_investment" if invest else "novice_other"] += flags[0]
    seen, out = set(), []
    for when, _, user, invest, *flags in sorted(questions):
        out.append((date.fromisoformat(when[:10]), user, invest, int(user not in seen), *flags))
        seen.add(user)
    return out, dict(stats)


def read_archive(path, marker=NOVICE):
    import py7zr
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("wrong archive hash")
    with tempfile.TemporaryDirectory() as directory:
        with py7zr.SevenZipFile(path) as archive:
            archive.extract(directory, targets=["PostHistory.xml"])
        return extract(Path(directory) / "PostHistory.xml", marker)


def signal(window):
    buckets = [{}, {}]
    count = 0
    for _, user, invest, first, novice, panic, bull in window:
        buckets[int(invest)].setdefault(user, (first, novice, panic, bull))
        count += int(invest)
    other, pool = buckets
    if not pool or not other:
        raise ValueError("empty author pool: do not fabricate a zero")
    first, h, panic, bull = map(sum, zip(*pool.values()))
    n = len(pool)
    return [np.log1p(count), np.log1p(n), first/n, panic/n, bull/n,
            (h + .5)/(n + 1), (sum(v[1] for v in other.values()) + .5)/(len(other) + 1)], n


def market(path):
    with (path / "vix.csv").open(encoding="utf-8-sig") as f:
        vix = {}
        for r in csv.DictReader(f):
            d = datetime.strptime(r["DATE"], "%m/%d/%Y").date()
            if d in vix:
                raise ValueError("duplicate VIX date")
            vix[d] = float(r["CLOSE"])
    j = json.loads((path / "price.json").read_text())["chart"]["result"][0]
    if j["meta"]["symbol"] != "^GSPC":
        raise ValueError("wrong asset")
    q = j["indicators"]["quote"][0]
    ds, vals = [], []
    for i, stamp in enumerate(j["timestamp"]):
        d = datetime.fromtimestamp(stamp, timezone.utc).date()
        if date(2010, 10, 1) <= d < date(2024, 5, 1):
            ds.append(d)
            vals.append([q["open"][i], q["close"][i], q["volume"][i], vix[d]])
    prices = np.array(vals, dtype=float)
    if ds != sorted(set(ds)) or not np.isfinite(prices).all() or prices[:, [0, 1, 3]].min() <= 0 or prices[:, 2].min() < 0:
        raise ValueError("invalid market data")
    return ds, prices


def label(entry, closes):
    if len(closes) != 20:
        raise ValueError("incomplete outcome")
    return int(np.min(closes) <= .90 * entry)


def mean_volume(v):
    # One Yahoo ^GSPC session (2023-05-24) has a zero volume placeholder.
    valid = v[v > 0]
    if len(valid) < len(v)-1:
        raise ValueError("too many missing volumes")
    return valid.mean()


def build(questions, sessions, prices):
    op, close, vol, vix = prices.T
    qdays = [x[0] for x in questions]
    days, rows, y, sizes = [], [], [], []
    for i, d in enumerate(sessions):
        if not START <= d <= END:
            continue
        if i < 21:
            raise ValueError("insufficient prior sessions")
        left = bisect_left(qdays, d - timedelta(days=28))
        right = bisect_left(qdays, d)
        features, n = signal(questions[left:right])
        prior = [close[i-1]/close[i-1-k]-1 for k in (1, 5, 20)]
        prior += [np.std(np.diff(np.log(close[i-21:i]))), mean_volume(vol[i-5:i])/mean_volume(vol[i-20:i]),
                  vix[i-1], vix[i-1]-vix[i-6]]
        rows.append(prior + features)
        sizes.append(n)
        y.append(label(op[i], close[i:i+20]))
        days.append(d)
    return days, np.array(rows), np.array(y), np.array(sizes)


def folds(days):
    i = bisect_left(days, TEST)
    while i < len(days):
        end = i + 1
        while end < len(days) and days[end].month == days[i].month and days[end].year == days[i].year:
            end += 1
        if i-20 < 4*240:
            raise ValueError("less than four years of training")
        yield slice(0, i-20), slice(i, end)
        i = end


def forecasts(days, x, y, strong=True):
    forecasts = []
    for train, test in folds(days):
        controls = x[:, :len(CONTROLS) - (0 if strong else 2)]
        scale = StandardScaler().fit(controls[train])
        z = scale.transform(controls[:test.stop])

        def fit(a):
            clf = LogisticRegression(C=1., max_iter=2000, tol=1e-8).fit(a[train], y[train])
            return clf.predict_proba(a[test])[:, 1]

        preds = [fit(z)]
        for series in ([-2, -1] if strong else [-2]):
            s = x[:test.stop, series]
            res = s - Ridge(alpha=1.).fit(z[train], s[train]).predict(z)
            r = StandardScaler().fit(res[train, None]).transform(res[:, None])
            preds.append(fit(np.column_stack((z, r))))
        forecasts.append(np.column_stack(preds))
    return np.vstack(forecasts)


def intervals(diff, width, draws=5000):
    rng = np.random.default_rng(20261213 + width)
    n = len(diff)
    starts = rng.integers(n, size=(draws, (n + width-1)//width))
    # Circular block bootstrap, conditioning on the observed forecasts.
    rolled = np.r_[0., np.cumsum(np.r_[diff, diff])]
    lengths = np.full(starts.shape[1], width)
    lengths[-1] = n - width*(len(lengths)-1)
    means = (rolled[starts+lengths] - rolled[starts]).sum(axis=1)/n
    return np.quantile(means, [.025, .975]).tolist()


def events(y):
    total, last = 0, -20
    for i in np.flatnonzero(y):
        if i >= last + 20:
            total += 1
            last = i
    return total


def summary(y, p):
    return {"brier": float(np.mean((y-p)**2)), "log_loss": float(log_loss(y, p)),
            "roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p))}


def compare(y, p, q):
    diff = (y-p)**2-(y-q)**2
    return {"delta_brier": float(diff.mean()), "ci95_by_block": {
        str(width): intervals(diff, width) for width in [20, 63, 126]}}


def run(path, marker=NOVICE):
    questions, stats = read_archive(path / "dump.7z", marker)
    ds, prices = market(path)
    days, x, y, n = build(questions, ds, prices)
    i = bisect_left(days, TEST)
    p, q, placebo = forecasts(days, x, y).T
    wp, wq = forecasts(days, x, y, False).T
    dt, actual = days[i:], y[i:]
    diff = (actual-p)**2 - (actual-q)**2
    # Diagnostic, not used for model selection: unconditional frequency
    # estimated from exactly the same purged training rows as each model.
    rate = np.concatenate([np.full(test.stop-test.start, y[train].mean())
                           for train, test in folds(days)])
    year = np.array([d.year for d in dt])
    by_year = {}
    for k in np.unique(year):
        keep = year == k
        by_year[str(k)] = {"n": int(keep.sum()), "positives": int(actual[keep].sum()),
                           "delta_brier": float(diff[keep].mean()),
                           "without_year": float(diff[~keep].mean())}
    best = max(by_year, key=lambda key: diff[year == int(key)].sum())
    block = int(np.argmax(np.convolve(diff, np.ones(63), mode="valid")))
    return {
        "scope": "historical exploratory US mechanism proxy only; no CN H2, investment or causal claims",
        "archive_sha256": ARCHIVE_SHA, "market_sha256": sha([[str(d) for d in ds], prices.tolist()]),
        "panel_sha256": sha([[str(d) for d in days], x.tolist(), y.tolist()]),
        "zero_volume_dates": [str(d) for d, v in zip(ds, prices[:, 2]) if not v],
        "extraction": stats, "control_names": CONTROLS,
        "min_investment_authors": int(n.min()), "median_investment_authors": float(np.median(n)),
        "oos_below_30_authors": int(np.sum(n[i:] < 30)),
        "first_training_day": str(days[0]), "initial_train_n": i-20,
        "first_oos_day": str(dt[0]), "last_oos_day": str(dt[-1]), "n_folds": len(list(folds(days))),
        "n_oos": len(dt), "oos_positives": int(actual.sum()), "nonoverlapping_positive_windows": events(actual),
        "M0": summary(actual, p), "M_plus_novice": summary(actual, q),
        "primary": compare(actual, p, q), "negative_control_other_topics": compare(actual, p, placebo),
        "without_semantic_controls": compare(actual, wp, wq), "yearly": by_year,
        "best_contributing_year": best, "exclude_2020": by_year["2020"]["without_year"],
        "best_63_sessions": [str(dt[block]), str(dt[block+62])],
        "exclude_best_63": float(np.delete(diff, np.s_[block:block+63]).mean()),
        "post_hoc_diagnostics": {
            "expanding_base_rate": summary(actual, rate),
            "mean_probability": {"M0": float(p.mean()), "M_plus_novice": float(q.mean()),
                                 "actual": float(actual.mean())},
            "delta_brier_with_30_or_more_authors": float(diff[n[i:] >= 30].mean()),
            "delta_brier_positives": float(diff[actual == 1].mean()),
            "delta_brier_negatives": float(diff[actual == 0].mean())
        },
        "exclusions_are_scoring_only": True,
        "status": "exploratory_only"
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("private", type=Path)
    parser.add_argument("--verify", type=Path, help="Match archived input and panel hashes before reporting")
    args = parser.parse_args()
    report = run(args.private)
    if args.verify:
        reference = json.loads(args.verify.read_text())
        for field in ["archive_sha256", "market_sha256", "panel_sha256"]:
            if reference[field] != report[field]:
                raise ValueError(f"{field} changed; separate reproduction required")
    print(json.dumps(report, indent=2, allow_nan=False))
