"""Frozen expanding-window tests. Sessions are exchange-calendar indices, not row numbers."""
from collections import defaultdict
from datetime import datetime
from math import isfinite, log1p
from statistics import fmean

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from v3_stats import infer, holm15

MODELS = ("base", "level", "growth", "divergence")


def instant(value):
    t = datetime.fromisoformat(value)
    if t.utcoffset() is None:
        raise ValueError("Use timezone-aware timestamps")
    return t


def design(rows):
    """Three consecutive decisions, both count and ratio. Exclude both closes from old high."""
    index, sessions = {}, {}
    for r in rows:
        key = r["asset"], r["i"]
        if key in index or sessions.setdefault(r["i"], r["date"]) != r["date"]:
            raise ValueError("Duplicate entry or inconsistent calendar")
        if (len(r["closes"]) != 22 or not all(isfinite(x) and x > 0 for x in r["closes"])
                or not 0 <= r["ratio"] <= 1 or type(r["count"]) is not int or r["count"] < 0
                or not all(isfinite(x) for x in r["controls"].values())):
            raise ValueError("Invalid v3 feature inputs")
        index[key] = r
    features = []
    for (asset, i), r in sorted(index.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        a, b = index.get((asset, i-2)), index.get((asset, i-1))
        if a is None or b is None:
            continue
        if not instant(a["decision"]) < instant(b["decision"]) < instant(r["decision"]):
            raise ValueError("Non-chronological decision times")
        c = r["closes"]
        prior = max(c[:-2])
        no_high = int(max(c[-2:]) <= prior)
        slope = r["ratio"] - b["ratio"]
        prev_slope = b["ratio"] - a["ratio"]
        rising = int(min(slope, prev_slope) > 0 and a["count"] < b["count"] < r["count"])
        base = {**r["controls"], "no_high": no_high, "distance": c[-1]/prior-1,
                "best_distance": max(c[-2:])/prior-1}
        features.append({**r, "base": base, "slope": slope, "acceleration": slope-prev_slope,
                         "count_change": log1p(r["count"])-log1p(b["count"]),
                         "rise": rising, "no_high": no_high, "divergence": rising*no_high})
    return features


def cells(rows):
    return {f"rise{x}_nohigh{z}": sum(r["rise"] == x and r["no_high"] == z for r in rows)
            for x in (0, 1) for z in (0, 1)}


def matrices(train, test, alpha):
    """Residualize the level against training controls, including fixed asset effects."""
    columns = sorted(train[0]["base"])
    assets = sorted({r["asset"] for r in train})
    combined = train + test
    if any(set(r["base"]) != set(columns) or r["asset"] not in assets for r in combined):
        raise ValueError("Mismatched control set or unseen asset")
    x = np.array([[r["base"][k] for k in columns] + [int(r["asset"] == a) for a in assets[1:]]
                  for r in combined], dtype=float)
    n = len(train)
    base = StandardScaler().fit(x[:n]).transform(x)
    ratio = np.array([r["ratio"] for r in combined])
    residual = ratio - Ridge(alpha=alpha).fit(base[:n], ratio[:n]).predict(base)
    extra = np.array([[r[k] for k in ("slope", "acceleration", "count_change", "rise", "divergence")]
                      for r in combined], dtype=float)
    extra = np.column_stack([residual, extra])
    extra = StandardScaler().fit(extra[:n]).transform(extra)
    x = np.column_stack([base, extra])
    widths = (0, 1, 5, 6)
    return {name: (x[:n, :base.shape[1]+w], x[n:, :base.shape[1]+w])
            for name, w in zip(MODELS, widths)}


def label(r, h, cfg):
    return int(r["outcomes"][h]["adverse"] <= -cfg["loss"] + 1e-12)


def fit(train, test, h, cfg):
    opts = cfg["model"]
    mats = matrices(train, test, opts["ridge_alpha"])
    y = [label(r, h, cfg) for r in train]
    returns = [r["outcomes"][h]["ret"] for r in train]
    # If the interaction is not identified, never let duplicating a regressor
    # change the ridge penalty. Abstain from the fourth contrast on this fold.
    supported = all(cells(train).values())
    scores = {}
    for name, (x, z) in mats.items():
        if name == "divergence" and not supported:
            scores["p_" + name] = scores["r_" + name] = [None] * len(test)
            continue
        scores["r_" + name] = Ridge(alpha=opts["ridge_alpha"]).fit(x, returns).predict(z).tolist()
        scores["p_" + name] = [None] * len(test)
        if len(set(y)) > 1:
            reg = LogisticRegression(C=opts["C"], solver="lbfgs", max_iter=3000,
                                     random_state=opts["seed"]).fit(x, y)
            if reg.n_iter_.max() >= reg.max_iter:
                raise RuntimeError("Model did not converge")
            scores["p_" + name] = reg.predict_proba(z)[:, 1].tolist()
    return [{k: v[j] for k, v in scores.items()} for j in range(len(test))]


def walk(rows, h, cfg, formal):
    opts = cfg["formal" if formal else "proxy"]
    test_days = sorted({r["i"] for r in rows if formal or r["date"] >= opts["first_test"]})
    preds, folds = [], []
    if not test_days:
        return preds, folds
    step = opts["refit_every"]
    groups = defaultdict(list)
    if formal:
        # A day becomes trainable after the embargo and after a label arrives.
        # Maintain availability by session instead of rescanning the panel per date.
        import heapq
        pending, known, cursor = [], set(), 0
        earliest = {}
        for r in rows:
            i, t = r["i"], instant(r["decision"])
            earliest[i] = min(t, earliest.get(i, t))
        for first in test_days:
            cutoff = earliest[first]
            while cursor < len(rows) and rows[cursor]["i"] < first-h:
                r = rows[cursor]
                if h in r["outcomes"]:
                    heapq.heappush(pending, (instant(r["outcomes"][h]["due"]), r["i"]))
                cursor += 1
            while pending and pending[0][0] < cutoff:
                known.add(heapq.heappop(pending)[1])
            if len(known) >= opts["min_train_dates"]:
                break
        else:
            return [], []
    else:
        first = test_days[0]
    for i in test_days:
        if i >= first:
            groups[(i-first)//step].append(i)
    for days in groups.values():
        start = days[0]
        batch = [r for r in rows if r["i"] in days]
        cutoff = min(instant(r["decision"]) for r in batch)
        train = [r for r in rows if r["i"] < start-h and h in r["outcomes"]
                 and instant(r["outcomes"][h]["due"]) < cutoff]
        seen = {r["asset"] for r in train}
        # Horizon availability is not used to select what we predict.
        test = [r for r in batch if r["asset"] in seen]
        train_days = len({r["i"] for r in train})
        fold = dict(start=batch[0]["date"], end=batch[-1]["date"], cutoff=cutoff.isoformat(),
                    train_n=len(train), train_dates=train_days, train_cells=cells(train),
                    latest_train_entry=train[-1]["date"] if train else None,
                    latest_label=max((instant(r["outcomes"][h]["due"]) for r in train),
                                     default=None),
                    train_down=sum(label(r, h, cfg) for r in train),
                    purge=h, unseen_asset=len(batch)-len(test), candidate_n=len(batch))
        if fold["latest_label"] is not None:
            fold["latest_label"] = fold["latest_label"].isoformat()
        folds.append(fold)
        if train_days < opts["min_train_dates"] or not test:
            fold["status"] = "insufficient_purged_train"
            continue
        scores = fit(train, test, h, cfg)
        fold["status"] = "fit"
        fold["interaction_supported"] = all(fold["train_cells"].values())
        fold["risk_fit"] = scores[0]["p_base"] is not None
        for r, score in zip(test, scores):
            outcome = r["outcomes"].get(h)
            if outcome and instant(outcome["due"]) <= instant(r["decision"]):
                raise ValueError("Outcome cannot predate prediction")
            preds.append({k: r[k] for k in ("asset", "i", "date", "decision", "rise",
                                            "no_high", "divergence")} |
                         dict(h=h, fold=fold["start"], **score,
                              y=label(r, h, cfg) if outcome else None,
                              ret=outcome["ret"] if outcome else None,
                              adverse=outcome["adverse"] if outcome else None,
                              due=outcome["due"] if outcome else None))
    return preds, folds


def avg(values):
    a = list(values)
    return fmean(a) if a else None


def events(mature, h, cfg):
    """Mechanical 25% cash overlay on nonoverlapping events. No assumed shorting."""
    last, chosen, paired, records = {}, [], [], []
    by_day = defaultdict(list)
    for r in mature:
        by_day[r["i"]].append(r)
    f = cfg["risk_overlay"]["reduce_by"]
    for r in mature:
        if not r["divergence"] or r["i"] < last.get(r["asset"], -h)+h:
            continue
        chosen.append(r)
        last[r["asset"]] = r["i"]
        control = avg(c["ret"] for c in by_day[r["i"]] if not c["divergence"])
        if control is not None:
            paired.append(r["ret"] - control)
        records.append({k: r[k] for k in ("asset","date","ret","adverse","due")} |
                       {"non_signal_mean_return_same_day":control})
    # Buy-back is priced at exit. Cash earns zero. Both trades incur fees.
    market_n, last_i = 0, -h
    for row in mature:
        if row["divergence"] and row["i"] >= last_i+h:
            market_n += 1
            last_i = row["i"]
    return dict(raw_n=sum(r["divergence"] for r in mature), per_asset_nonoverlap=len(chosen),
                market_nonoverlap=market_n,
                mean_return=avg(r["ret"] for r in chosen), losses=sum(r["ret"] < 0 for r in chosen),
                downside_n=sum(r["y"] for r in chosen), matched_n=len(paired),
                mean_minus_same_day=avg(paired), paired_control_return=avg(
                    r["non_signal_mean_return_same_day"] for r in records
                    if r["non_signal_mean_return_same_day"] is not None),
                mean_overlay_excess_by_one_way_bps={
                    str(b):avg(f*(-r["ret"] - b/10000*(2+r["ret"])) for r in chosen)
                    for b in cfg["risk_overlay"]["one_way_bps"]}, records=records)


def diagnostics(rows, folds, preds, h, cfg, formal):
    mature = [r for r in preds if r["ret"] is not None]
    # Growth and level remain testable even when the interaction is collinear.
    paired = [r for r in mature if r["p_divergence"] is not None]
    comparisons = infer(paired, h, cfg, formal)
    if len(paired) != sum(r["p_base"] is not None for r in mature):
        comparisons.update(infer(mature, h, cfg, formal, lower_only=True))
    for before, after in zip(MODELS, MODELS[1:]):
        valid = [r for r in mature if r["r_"+after] is not None]
        mse0, mse1 = (avg((r["ret"] - r["r_"+m])**2 for r in valid) for m in (before, after))
        comparisons[after].update(return_n=len(valid), return_mse_before=mse0, return_mse_after=mse1,
                                  delta_return_mse=mse0-mse1 if valid else None)
    count = len({r["i"] for r in mature})
    active = [r for r in mature if r["divergence"]]
    per_asset = {}
    for a in sorted({r["asset"] for r in paired}):
        subset = [r for r in paired if r["asset"] == a]
        per_asset[a] = dict(n=len(subset), divergence=sum(r["divergence"] for r in subset),
                             delta_excluding_asset_without_refit=avg(
                                 (r["p_growth"]-r["y"])**2 - (r["p_divergence"]-r["y"])**2
                                 for r in paired if r["asset"] != a),
                             delta_brier=avg((r["p_growth"]-r["y"])**2 -
                                             (r["p_divergence"]-r["y"])**2 for r in subset))
    attribution = {}
    for flag in (0, 1):
        sub = [r for r in paired if r["divergence"] == flag]
        attribution["trigger" if flag else "other"] = dict(
            n=len(sub), downside_n=sum(r["y"] for r in sub),
            mean_ret=avg(r["ret"] for r in sub),
            risk_revised_down=sum(r["p_divergence"] < r["p_growth"] for r in sub),
            delta_brier=avg((r["p_growth"]-r["y"])**2 - (r["p_divergence"]-r["y"])**2 for r in sub),
            change_in_predicted_risk=avg(r["p_divergence"]-r["p_growth"] for r in sub))
    return dict(attribution=attribution, available_labels=sum(h in r["outcomes"] for r in rows),
                first_mature_test=mature[0]["date"] if mature else None,
                last_mature_test=mature[-1]["date"] if mature else None,
                n_forecasts=len(preds), mature_n=len(mature), mature_dates=count,
                pending_or_censored=len(preds)-len(mature), downside_n=sum(r["y"] for r in mature),
                mature_cells=cells(mature), active_n=len(active),
                status=("no_mature_holdout" if not mature else
                        "no_identifiable_risk_interaction" if not paired else "descriptive_scores"),
                folds=folds, comparisons=comparisons, per_asset=per_asset,
                events=events(mature, h, cfg))


def run(raw, cfg, formal=False):
    rows = design(raw)
    report = dict(source_rows=len(raw), usable_rows=len(rows), feature_gaps=len(raw)-len(rows),
                  controls=sorted(rows[0]["base"]) if rows else [], horizons={})
    tests, forecasts = [], []
    for h in cfg["horizons"]:
        preds, folds = walk(rows, h, cfg, formal)
        summary = diagnostics(rows, folds, preds, h, cfg, formal)
        tests.extend(summary["comparisons"].values())
        report["horizons"][str(h)] = summary
        forecasts.extend(preds)
    for test, p in zip(tests, holm15([t["p_raw"] for t in tests])):
        test["p_holm"] = p
    main = report["horizons"][str(cfg["primary_horizon"])]["comparisons"]["divergence"]
    report["primary_delta_brier"] = main["delta_brier"]
    report["status"] = ("exploratory_proxy_only" if not formal else
                        "inconclusive" if main["p_holm"] is None else
                        "candidate_requires_replication" if main["p_holm"] < cfg["inference"]["alpha"]
                        and main["delta_brier"] > 0 else "no_confirmed_improvement")
    return report, forecasts
