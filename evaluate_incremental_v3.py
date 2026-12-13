"""Development-only, paired, time-forward tests of incremental downside forecasts.

The same outcome rows are used for every comparison within a specification.
Neither passing a unit test nor a favorable historical contrast certifies H2.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from evaluate_incremental import (Config, _beta_prior, _bootstrap_delta, _fit_logistic,
                                  _independent_count, _metrics, _smooth, _x, prepare_rows)

NET = "same_source_net_sentiment"
MIN_EFFECT = 0.001
SQUARE = frozenset(("return1", "return5", "return20", "volatility20", "turnover20",
                    "volume_ratio5_15", "etf_net_flow", "etf_premium", "market_breadth",
                    "put_call", "market_volatility", "search_attention", "news_attention"))
ARMS = ("p0", "raw", "smoothed", "p2", "strong", "strong_r", "novel", "placebo", "lagged")
PAIRS = {"primary": ("p0", "p2"), "raw": ("p0", "raw"),
         "smooth": ("p0", "smoothed"), "strong": ("strong", "strong_r"),
         "orthogonal": ("strong", "novel"), "conditional_null": ("p0", "placebo"), "lag20": ("p0", "lagged")}


def matrices(rows, levels, names):
    """NET is always last in x. Only the stronger baseline sees NET and window mix."""
    x = _x(rows, levels)
    i = len(names) - 1
    basic = np.delete(x, i, axis=1)
    sq = [j for j, k in enumerate(names) if k in SQUARE or k == NET]
    counts = np.array([[r.n_early, r.n_late] for r in rows])
    return basic, np.column_stack([x, counts, x[:, sq] ** 2])


def innovations(history, target, levels, names, cfg):
    """Target labels never enter the prior or the conditional mean."""
    a, _ = matrices(history, levels, names)
    b, _ = matrices(target, levels, names)
    priors = {w: _beta_prior(history, w, cfg) for w in ("early", "late")}
    scaler = StandardScaler().fit(a)
    model = Ridge(alpha=cfg.residual_ridge).fit(scaler.transform(a), _smooth(history, priors))
    mean = model.predict(scaler.transform(b))
    smooth = _smooth(target, priors)
    return smooth, smooth - mean, mean, priors


def conditional_null(rows, means, priors, rng):
    """One pre-seeded falsification, not a permutation p-value."""
    sums = np.zeros(len(rows))
    for w in ("early", "late"):
        n = np.array([getattr(r, "n_" + w) for r in rows])
        h = rng.binomial(n, np.clip(means, 0, 1))
        a, b = priors[w]
        sums += .5 * (h + a) / (n + a + b)
    return sums - means


def lag_values(rows, residuals, universe, cfg):
    # Same calendar shift for every asset. Missing pairs are flagged, never filled.
    days = sorted({r.trade_date for r in universe})
    at = {d: i for i, d in enumerate(days)}
    return np.array([residuals.get((r.asset, days[at[r.trade_date] - cfg.horizon]), np.nan)
                     if at[r.trade_date] >= cfg.horizon else np.nan for r in rows])


def fit_fold(train, test, names, cfg, fold, *, crossfit=False, history_rows=None):
    """Cross-fit sensitivity drops the identical warm-up rows for both models."""
    levels = sorted({r.asset for r in train})
    ds = sorted({r.trade_date for r in train})
    if crossfit:
        kept, residual = [], []
        for j in range(cfg.test_days, len(ds), cfg.test_days):
            past = [r for r in train if r.trade_date < ds[j]]
            seen = {r.asset for r in past}
            block = set(ds[j:j + cfg.test_days])
            sub = [r for r in train if r.trade_date in block and r.asset in seen]
            if sub:
                kept.extend(sub)
                residual.extend(innovations(past, sub, levels, names, cfg)[1])
        if not enough(kept, cfg) or {r.asset for r in test} - {r.asset for r in kept}:
            return None
        rt = np.asarray(residual)
        fitted = kept
    else:
        sm, rt, mt, pr = innovations(train, train, levels, names, cfg)
        fitted = train
    sq, rq, mq, pq = innovations(train, test, levels, names, cfg)
    x, strong = matrices(fitted, levels, names)
    z, challenge = matrices(test, levels, names)
    y = np.array([r.y for r in fitted], dtype=int)
    predictions, thresholds = {}, {}

    def pair(name, a, b):
        model = _fit_logistic(a, y, cfg)
        predictions[name] = model(b)
        thresholds[name] = float(np.quantile(model(a), 1 - cfg.alert_budget))

    pair("p0", x, z)
    pair("p2", np.column_stack([x, rt]), np.column_stack([z, rq]))
    pair("strong", strong, challenge)
    pair("strong_r", np.column_stack([strong, rt]), np.column_stack([challenge, rq]))
    # Guard against changing the effective penalty by duplicating a baseline feature.
    # All coefficients below are estimated on training rows. Exact duplicates supply
    # no new dimension, so the nested model must return the same forecast.
    scaler = StandardScaler().fit(strong)
    sx = np.column_stack([np.ones(len(strong)), scaler.transform(strong)])
    sz = np.column_stack([np.ones(len(challenge)), scaler.transform(challenge)])
    projection = np.linalg.lstsq(sx, rt, rcond=1e-10)[0]
    u = rt - sx @ projection
    if np.std(u) <= 1e-9:
        predictions["novel"] = predictions["strong"].copy()
    else:
        pair("novel", np.column_stack([strong, u]), np.column_stack([challenge, rq - sz @ projection]))
    if not crossfit:
        pair("raw", np.column_stack([x, [r.purity for r in fitted]]),
             np.column_stack([z, [r.purity for r in test]]))
        pair("smoothed", np.column_stack([x, sm]), np.column_stack([z, sq]))
        rng = np.random.default_rng(cfg.seed + fold)
        pair("placebo", np.column_stack([x, conditional_null(train, mt, pr, rng)]),
             np.column_stack([z, conditional_null(test, mq, pq, rng)]))
        # Score the same locked model on a 20-date stale residual. No future rotation.
        universe = history_rows if history_rows is not None else train + test
        all_r = innovations(train, universe, levels, names, cfg)[1]
        mapping = {(r.asset, r.trade_date): val for r, val in zip(universe, all_r)}
        lag = lag_values(test, mapping, universe, cfg)
        ok = np.isfinite(lag)
        lp = np.full(len(test), np.nan)
        if ok.any():
            model = _fit_logistic(np.column_stack([x, rt]), y, cfg)
            lp[ok] = model(np.column_stack([z[ok], lag[ok]]))
        predictions["lagged"] = lp
    return predictions, thresholds, rq, len(fitted)


def enough(rows, cfg):
    counts = Counter(r.y for r in rows)
    return (len({r.trade_date for r in rows}) >= cfg.min_train_days
            and len(rows) >= cfg.min_train_rows
            and min(counts[0], counts[1]) >= cfg.min_train_class)


def walk(rows, names, cfg, *, crossfit=False):
    by_date = defaultdict(list)
    for r in rows:
        by_date[r.trade_date].append(r)
    days = sorted(by_date)
    predictions, folds = [], []
    for i in range(cfg.min_train_days + cfg.embargo_days, len(days), cfg.test_days):
        test = [r for d in days[i:i + cfg.test_days] for r in by_date[d]]
        cutoff = min(r.decision_at for r in test)
        past = [r for d in days[:i - cfg.embargo_days] for r in by_date[d]
                if r.y is not None and r.label_due_at < cutoff]
        fold = {"fold": len(folds), "cutoff": cutoff.isoformat(), "training_n": len(past),
                "eligible_test_n": len(test), "status": "insufficient_training"}
        folds.append(fold)
        if not enough(past, cfg):
            continue
        seen = {r.asset for r in past}
        test = [r for r in test if r.asset in seen]
        if not test:
            fold["status"] = "unseen_assets"
            continue
        all_rows = [r for d in days[:i+cfg.test_days] for r in by_date[d]]
        res = fit_fold(past, test, names, cfg, fold["fold"], crossfit=crossfit,
                       history_rows=all_rows)
        if res is None:
            fold["status"] = "insufficient_after_common_warmup"
            continue
        p, thresholds, residual, n = res
        latest = max(r.label_due_at for r in past).isoformat()
        fold.update(status="scored", fitted_n=n, test_n=len(test),
                    last_train_label_at=latest, thresholds=thresholds)
        for j, r in enumerate(test):
            pred = {"fold": fold["fold"], "trade_date": r.trade_date.isoformat(),
                    "asset": r.asset, "decision_at": r.decision_at.isoformat(),
                    "label_due_at": r.label_due_at.isoformat() if r.label_due_at else None,
                    "y": r.y, "label_reason": r.label_reason, "R": float(residual[j]),
                    "fit_cutoff": fold["cutoff"], "last_train_label_at": latest}
            for arm, values in p.items():
                pred["pred_"+arm] = float(values[j]) if np.isfinite(values[j]) else None
            for arm in ("p0", "p2"):
                pred["alert_"+arm] = int(p[arm][j] >= thresholds[arm])
            predictions.append(pred)
    return predictions, folds


def contrast(rows, base, plus, cfg):
    pairs = [dict(trade_date=p["trade_date"], asset=p["asset"], y=p["y"],
                  pred_p0=p["pred_"+base], pred_p2=p["pred_"+plus])
             for p in rows if p["y"] is not None and p.get("pred_"+plus) is not None
             and p.get("pred_"+base) is not None]
    if not pairs:
        return {"n": 0, "delta_brier": None, "intervals": []}
    diff = np.array([(p["y"]-p["pred_p0"])**2 - (p["y"]-p["pred_p2"])**2 for p in pairs])
    days = sorted({p["trade_date"] for p in pairs})
    at = {d: i for i, d in enumerate(days)}
    slots = np.array([at[p["trade_date"]] for p in pairs])
    sums = np.bincount(slots, weights=diff)
    counts = np.bincount(slots)
    daily = {}
    if len(days) > cfg.horizon:
        # Drop the most favorable contiguous 20-date block, including all assets.
        rolling = np.convolve(sums, np.ones(cfg.horizon), "valid")
        start = int(rolling.argmax())
        remaining = len(diff) - int(counts[start:start+cfg.horizon].sum())
        daily = {"start": days[start], "end": days[start+cfg.horizon-1],
                 "delta_without_best_block": float((diff.sum()-rolling[start])/remaining)}
    exclude = {}
    for a in sorted({p["asset"] for p in pairs}):
        other = [v for p, v in zip(pairs, diff) if p["asset"] != a]
        exclude[a] = float(np.mean(other)) if other else None
    return {"n": len(pairs), "dates": len(days), "delta_brier": float(diff.mean()),
            "intervals": [_bootstrap_delta(pairs, cfg, k*cfg.block_days) for k in (1, 2, 3)],
            "block_influence": daily, "leave_one_asset_out": exclude}


def summarize(predictions, cfg):
    mature = [r for r in predictions if r["y"] is not None]
    days = sorted({p["trade_date"] for p in mature})
    contrasts = {k: contrast(mature, b, a, cfg) for k, (b, a) in PAIRS.items()
                 if not predictions or "pred_"+a in predictions[0]}
    metrics, alerts = {}, {}
    for arm in ARMS:
        common = [p for p in mature if p.get("pred_"+arm) is not None]
        if not common:
            continue
        y = np.array([p["y"] for p in common])
        prob = np.array([p["pred_"+arm] for p in common])
        metrics[arm] = _metrics(y, prob, cfg.alert_budget)
        if arm in ("p0", "p2"):
            flagged = [p for p in common if p["alert_"+arm]]
            tp = sum(p["y"] for p in flagged)
            alerts[arm] = {"n": len(flagged), "true_positives": tp,
                          "precision": tp/len(flagged) if flagged else None,
                          "recall": tp/int(y.sum()) if y.sum() else None,
                          "false_positives_per_252": 252*(len(flagged)-tp)/len(common),
                          "nonoverlap": _independent_count(mature, "alert_"+arm, cfg.horizon, days)}
    return {"predicted_n": len(predictions), "matured_n": len(mature), "dates": len(days),
            "pending_or_censored": len(predictions)-len(mature),
            "events_nonoverlap": _independent_count(mature, "y", cfg.horizon, days),
            "metrics": metrics, "training_threshold_alerts": alerts, "contrasts": contrasts}


def research_check(summary):
    """Diagnostics only. No automatic acceptance, including for a planted signal."""
    def positive(row):
        return bool(row["intervals"]) and all(
            b["lower_95"] is not None and b["lower_95"] > 0 for b in row["intervals"])
    pairs = summary["contrasts"]
    flags = {"adequate_events": summary["events_nonoverlap"] >= 30}
    for key in ("primary", "strong", "orthogonal"):
        row = pairs[key]
        flags[key + "_robust"] = (positive(row) and row["delta_brier"] >= MIN_EFFECT
            and (row["block_influence"].get("delta_without_best_block") or 0) > 0
            and all((v or 0) > 0 for v in row["leave_one_asset_out"].values()))
    for key in ("conditional_null", "lag20"):
        if key in pairs:
            row = pairs[key]
            flags[key+"_clear"] = (row["n"] == summary["matured_n"] and bool(row["intervals"])
                and all(b["lower_95"] is not None for b in row["intervals"]) and not positive(row))
    return flags


def evaluate(raw, names, *, as_of: datetime, cfg=Config()):
    cfg.validate()
    if names[-1] != NET:
        raise ValueError("strong same-source sentiment must be the last control")
    rows, audit = prepare_rows(raw, names, cfg, as_of)
    if any(abs(r.x[-1]) > 1 for r in rows):
        raise ValueError("net sentiment outside [-1,1]")
    report = {"status": "development_only", "row_audit": dict(audit),
              "independent_value_established": False, "trading_enabled": False}
    ledgers = {}
    for key in ("standard", "forward_crossfit"):
        p, folds = walk(rows, names, cfg, crossfit=key != "standard")
        stats = summarize(p, cfg)
        report[key] = {**stats, "diagnostics": research_check(stats), "folds": folds}
        ledgers[key] = p
    if not report["standard"]["matured_n"]:
        report["status"] = "insufficient_development_data"
    return report, ledgers
