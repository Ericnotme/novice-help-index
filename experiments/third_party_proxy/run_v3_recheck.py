"""Exploratory reanalysis of the already inspected CN proxy split. No H2 inference."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "reports/2026-12-10-third-party-proxy.json"
SECTORS = ("nasdaq", "gold", "cpo", "semiconductor")
SH = ZoneInfo("Asia/Shanghai")
HORIZON = 20
CUT = "2026-10-19"


def snapshot(directory):
    ref = json.loads(REFERENCE.read_text(encoding="utf8"))
    inputs = {}
    for filename in ("mom_public_aggregates.csv", "proxy_prices.csv"):
        path = directory / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != ref["input_sha256"][filename]:
            raise ValueError(f"Changed snapshot: {filename}. Do not attribute to the old split.")
        with path.open(encoding="utf8", newline="") as stream:
            inputs[filename] = list(csv.DictReader(stream))
    return ref, inputs["mom_public_aggregates.csv"], inputs["proxy_prices.csv"]


def build_panel(records, quotes):
    """Independently reconstruct v2's next-open mapping and previously seen sample."""
    prices = defaultdict(dict)
    for q in quotes:
        prices[q["sector"]][q["date"]] = [float(q[c]) for c in
                                          ("adjusted_open", "adjusted_close", "volume")]
    days = sorted(prices["market"])
    if any(sorted(prices[s]) != days for s in SECTORS):
        raise ValueError("Misaligned trading calendars")
    market = np.array([prices["market"][d][1] for d in days])
    opens = [datetime.fromisoformat(d + "T09:30").replace(tzinfo=SH) for d in days]
    closes = [o.replace(hour=15, minute=0) for o in opens]
    latest = {}
    for rec in records:
        if rec["date"] < "2026-08-03" or not rec["timestamp"] or rec["sector"] not in SECTORS:
            continue
        ts = datetime.fromisoformat(rec["timestamp"])
        if ts.date().isoformat() != rec["date"]:
            continue
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)  # upstream deployment convention
        i = bisect_right(opens, ts)
        k = bisect_right(closes, ts) - 1
        if i + HORIZON > len(days) or k < 20:
            continue
        if k >= i:
            raise ValueError("Non-causal price feature")
        key = (rec["sector"], i)
        if key not in latest or ts > latest[key][0]:
            latest[key] = (ts, k, rec)

    sectors, sessions, labels, x, ratios, observed = [], [], [], [], [], []
    for (sector, i), (ts, k, rec) in sorted(latest.items()):
        o, c, vol = np.array([prices[sector][d] for d in days]).T
        n, h, spam, total = (int(rec[q]) for q in ("valid_posts", "pure_newbie",
                                                    "spam_posts", "total_posts"))
        if not (0 <= h <= int(rec["newbie_posts"]) <= n and n > 0 and
                total == n + spam and spam >= 0):
            raise ValueError("Bad post counts")
        base = [c[k]/c[k-lag]-1 for lag in (1, 5, 20)]
        base += [np.std(np.diff(np.log(c[k-20:k+1]))), vol[k]/np.median(vol[k-19:k+1]),
                 market[k]/market[k-20]-1, np.std(np.diff(np.log(market[k-20:k+1]))),
                 np.log1p(n), float(rec["avg_sentiment"]), float(rec["mom_buy_index"]),
                 float(rec["mom_sell_index"])]
        x.append(base + [v*v for v in base] + [float(sector == s) for s in SECTORS[1:]]
                 + [spam/total, float(rec["index"])])
        ratios.append(h/n)
        sectors.append(sector)
        sessions.append(i)
        labels.append(int(np.min(c[i:i+HORIZON])/o[i]-1 <= -.10))
        observed.append(ts)
    split = days.index(CUT)
    if max(closes[i+HORIZON-1] for i in sessions if i < split-HORIZON) >= min(
            ts for i, ts in zip(sessions, observed) if i >= split):
        raise ValueError("A training outcome is unavailable at the first test decision")
    return (np.array(x), np.array(labels), np.array(ratios), np.array(sectors),
            np.array(sessions), split, days)


def lagged(values, sectors, sessions, test):
    """Shift every sector by the same 20 sessions. No wrap, imputation or future values."""
    lookup = dict(zip(zip(sectors, sessions), values))
    return np.array([lookup[(s, t-HORIZON)] for s, t in zip(sectors[test], sessions[test])])


def circular_shifts(values, sectors, sessions):
    """Training-only post hoc control. Keep the daily cross-section intact."""
    days = sorted(set(sessions))
    lookup = dict(zip(zip(sectors, sessions), values))
    if len(lookup) != len(values) or len(lookup) != len(days)*len(set(sectors)):
        raise ValueError("Require one residual for each sector and training date")
    for offset in range(1, len(days)):
        source = {day: days[i-offset] for i, day in enumerate(days)}
        yield np.array([lookup[(s, source[t])] for s, t in zip(sectors, sessions)])


def fit(x, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=.1, solver="lbfgs", max_iter=1000))
    model.fit(x, y)
    if max(model[-1].n_iter_) == 1000:
        raise RuntimeError("Logistic regression did not converge")
    return model


def predict(model, x):
    return model.predict_proba(x)[:, 1]


def metrics(y, pred):
    return {"brier": float(np.mean((y-pred)**2)),
            "log_loss": float(log_loss(y, pred, labels=[0, 1])),
            "mean_probability": float(np.mean(pred))}


def paired(y, base, added):
    b, a = metrics(y, base), metrics(y, added)
    return {"n": len(y), "delta_brier": b["brier"]-a["brier"],
            "delta_log_loss": b["log_loss"]-a["log_loss"]}


def evaluate(directory):
    ref, raw, quotes = snapshot(directory)
    x, y, r, groups, dates, cut, days = build_panel(raw, quotes)
    train, test = dates < cut-HORIZON, dates >= cut
    for name, mask in (("train", train), ("purge", ~(train | test)), ("test", test)):
        d = dates[mask]
        summary = dict(n=len(d), session_dates=len(set(d)), first=days[d.min()], last=days[d.max()],
                       positives=int(sum(y[mask])), positive_dates=len(set(d[y[mask] == 1])),
                       by_sector={s: int(sum(groups[mask] == s)) for s in SECTORS})
        if ref[name] != summary:
            raise ValueError(f"Split drift in {name}")
    # Use the original two Briers as independent reconstruction checks.
    checks = {}
    for name, cols in (("M0", list(range(11))), ("M1", [*range(11), -1])):
        sub = x[:, cols]
        prob = predict(fit(sub[train], y[train]), sub[test])
        checks[name] = metrics(y[test], prob)["brier"]
        if abs(checks[name] - ref["models"][name]["brier"]) > 1e-8:
            raise ValueError(f"Old {name} Brier not reproduced")

    nuisance = make_pipeline(StandardScaler(), Ridge(alpha=1.)).fit(x[train], r[train])
    resid = r - nuisance.predict(x)
    residual_model = fit(np.column_stack((x[train], resid[train])), y[train])
    raw_model = fit(np.column_stack((x[train], r[train])), y[train])
    base = predict(fit(x[train], y[train]), x[test])
    added = predict(residual_model, np.column_stack((x[test], resid[test])))
    preds = {"strong": base, "plus_residual": added,
             "plus_ratio": predict(raw_model, np.column_stack((x[test], r[test]))),
             "residual_lag20": predict(residual_model, np.column_stack(
                 (x[test], lagged(resid, groups, dates, test))))}
    yt, gt = y[test], groups[test]
    sectors = {s: paired(yt[gt == s], base[gt == s], added[gt == s]) for s in SECTORS}
    largest = max(SECTORS, key=lambda s: sectors[s]["n"]*sectors[s]["delta_brier"])
    keep = gt != largest
    # Refit only the augmented logistic model. Never shuffle the test panel.
    shifts = []
    for shifted in circular_shifts(resid[train], groups[train], dates[train]):
        placebo = fit(np.column_stack((x[train], shifted)), y[train])
        prob = predict(placebo, np.column_stack((x[test], resid[test])))
        shifts.append(paired(yt, base, prob)["delta_brier"])
    observed_delta = paired(yt, base, added)["delta_brier"]
    return {
        "status": "previously_inspected_proxy_split_only", "main_h2_eligible": False,
        "new_blind_test": False, "confidence_interval": None, "p_value": None,
        "limits": ["18 test dates, less than one 20-session block; overlapping outcomes",
                   "Mutable aggregate history and retrospective prices, first availability unverified",
                   "Pooled third-party post scores, no author cap or validated operation-help label",
                   "Train 28 dates, 19 positive rows, 27 baseline columns. High estimation risk."],
        "input_sha256": ref["input_sha256"], "v2_brier_recheck": checks,
        "risk_event": ref["risk_event"], "split": {k: ref[k] for k in ("train", "purge", "test")},
        "baseline": ref["features"] + [f"{f}^2" for f in ref["features"]] +
                    [f"sector={s}" for s in SECTORS[1:]] + ["spam_posts/total_posts", "composite"],
        "candidate": "pure_newbie/valid_posts minus training-only Ridge prediction",
        "logistic_C": .1, "ridge_alpha": 1., "delta_convention": "strong loss minus added loss",
        "metrics": {name: metrics(yt, prob) for name, prob in preds.items()},
        "paired": {name: paired(yt, base, p) for name, p in preds.items() if name != "strong"},
        "residual_by_sector": sectors,
        "post_hoc_diagnostics_only": {
            "training_residual_synchronized_circular_shifts": {
                "nonzero_shifts": len(shifts), "test_residuals_unchanged": True,
                "at_least_observed_delta_brier": sum(v >= observed_delta for v in shifts),
                "min": min(shifts), "median": float(np.median(shifts)), "max": max(shifts),
                "interpretation": "Descriptive sensitivity only. Shifts are dependent, not a p-value."},
            "log_odds_per_training_sd_of_residual": float(residual_model[-1].coef_[0, -1]),
            "test_positives_by_sector": {s: int(sum(yt[gt == s])) for s in SECTORS},
            "always_half": metrics(yt, np.full(len(yt), .5)),
            "constant_training_frequency": metrics(yt, np.full(len(yt), y[train].mean()))},
        "delete_highest_contributor_without_refit": {
            "excluded": largest, **paired(yt[keep], base[keep], added[keep])}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("."))
    args = parser.parse_args()
    print(json.dumps(evaluate(args.inputs), ensure_ascii=False, allow_nan=False, indent=2))
