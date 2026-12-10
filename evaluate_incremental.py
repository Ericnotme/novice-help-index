"""Point-in-time incremental prediction, v2 research protocol.

The panel must have been prepared with fixed-window coverage and as-of checks.
Never use an OOS result without verifying the source provenance separately.
No trading/deployment functionality is provided.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

PROTOCOL = "novice-help-index-incremental-v2"
REQUIRED = {
    "asset", "market", "date", "decision_at", "features_available_at",
    "earliest_trade_at", "label_due_at", "y", "purity",
    "n_early", "n_late", "h_early", "h_late", "label_reason", "quality_state",
}
# Never allow identifiers, labels, timestamps, score itself, or outcome fields in M0.
EXPECTED_CN_CONTROLS = {"return1", "return5", "return20", "volatility20",
    "turnover20", "volume_ratio5_15", "discussion_count", "marketing_share",
    "coverage_rate28", "weekday", "holiday_or_non_session", "etf_net_flow",
    "etf_premium", "market_breadth", "put_call", "market_volatility",
    "news_attention", "search_attention", "first_seen_share"}
NON_CONTROL = REQUIRED | {"raw_score", "residual", "score_percentile",
    "future_return", "realized_return", "label", "model_version", "event_id"}


@dataclass(frozen=True)
class Config:
    horizon: int = 20
    embargo_days: int = 20
    min_train_days: int = 252
    test_days: int = 63
    min_score_history: int = 252
    min_pool_authors: int = 30
    min_train_rows: int = 100
    min_train_class: int = 5
    classifier_C: float = 1.0
    residual_ridge: float = 1.0
    prior_strength_floor: float = 2.0
    prior_strength_ceiling: float = 100.0
    residual_scale_floor: float = 0.01
    alert_budget: float = 0.05
    bootstrap_draws: int = 2000
    block_days: int = 20
    seed: int = 20261210
    min_independent_events: int = 30
    min_independent_alerts: int = 30

    def validate(self) -> None:
        integers = ("horizon", "embargo_days", "min_train_days", "test_days",
                    "min_score_history", "min_pool_authors", "min_train_rows",
                    "min_train_class", "bootstrap_draws", "block_days",
                    "min_independent_events", "min_independent_alerts")
        for key in integers:
            if not isinstance(getattr(self, key), int) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if self.embargo_days < self.horizon or self.block_days < self.horizon:
            raise ValueError("embargo and bootstrap block must be at least the label horizon")
        if self.min_train_days < self.horizon or self.min_score_history < 1:
            raise ValueError("insufficient configured minimum history")
        if not 0 < self.alert_budget < 1:
            raise ValueError("alert_budget must be in (0, 1)")
        for key in ("classifier_C", "residual_ridge", "prior_strength_floor",
                    "prior_strength_ceiling", "residual_scale_floor"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if self.prior_strength_floor > self.prior_strength_ceiling:
            raise ValueError("prior strength floor exceeds ceiling")


@dataclass(frozen=True)
class Row:
    asset: str
    market: str
    date: date
    decision_at: datetime
    features_available_at: datetime
    earliest_trade_at: datetime
    label_due_at: datetime | None
    y: int | None
    purity: float
    h_early: int
    n_early: int
    h_late: int
    n_late: int
    x: tuple[float, ...]
    label_reason: str

    @property
    def trade_date(self) -> date:
        # Prepared timestamps carry the market-local offset, even if decisions
        # take place in another timezone. Group by first eligible market date.
        return self.earliest_trade_at.date()


def _timestamp(value: Any, field: str, allow_blank: bool = False) -> datetime | None:
    if value in ("", None) and allow_blank:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field} must include timezone offset")
    return parsed


def _finite(value: Any, field: str) -> float:
    try:
        result = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid {field}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _count(value: Any, field: str) -> int:
    n = _finite(value, field)
    if n != math.floor(n) or n < 0:
        raise ValueError(f"{field} must be nonnegative integer")
    return int(n)


def _controls(controls: Sequence[str]) -> tuple[str, ...]:
    names = tuple(controls)
    if not names or any(not isinstance(x, str) or not x for x in names):
        raise ValueError("explicit nonempty controls required; cannot test 'independence' vs empty baseline")
    if len(set(names)) != len(names) or set(names) & NON_CONTROL:
        raise ValueError("duplicate or forbidden control column")
    if any(x.lower().startswith(("future_", "target_", "label_", "pred_", "realized_"))
           for x in names):
        raise ValueError("outcome/prediction-like control name rejected")
    return names


def prepare_rows(raw: Iterable[Mapping[str, Any]], controls: Sequence[str],
                 cfg: Config, as_of: datetime) -> tuple[list[Row], Counter]:
    """Strictly reject integrity violations; omit unscorable rows with explicit counts."""
    names = _controls(controls)
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must contain timezone")
    audit = Counter()
    rows: list[Row] = []
    seen = set()
    markets = set()
    for record in raw:
        audit["input_rows"] += 1
        absent = (REQUIRED | set(names)) - set(record)
        if absent:
            raise ValueError(f"missing panel fields: {sorted(absent)}")
        asset = str(record["asset"]).strip()
        market = str(record["market"]).strip()
        if not asset or not market:
            raise ValueError("asset and market required")
        obs_date = date.fromisoformat(str(record["date"]))
        decision = _timestamp(record["decision_at"], "decision_at")
        available = _timestamp(record["features_available_at"], "features_available_at")
        if available > decision:
            raise ValueError("future feature availability after decision_at")
        if decision > as_of:
            raise ValueError("decision_at later than evaluation as_of")
        key = (market, asset, obs_date)
        if key in seen:
            raise ValueError(f"duplicate row: {key}")
        seen.add(key)
        markets.add(market)
        trade = _timestamp(record["earliest_trade_at"], "earliest_trade_at", True)
        due = _timestamp(record["label_due_at"], "label_due_at", True)
        y = None if record["y"] in ("", None) else _count(record["y"], "y")
        if y not in (None, 0, 1):
            raise ValueError("y must be 0/1 or blank")
        if trade is not None and trade <= decision:
            raise ValueError("earliest_trade_at must be after decision_at")
        if due is not None and (trade is None or due < trade):
            raise ValueError("label_due_at cannot precede earliest_trade_at")
        if y is not None and (due is None or due > as_of):
            raise ValueError("observed label must be fully due by as_of")
        reason = str(record["label_reason"])
        if y is not None and reason != "observed":
            raise ValueError("non-observed label_reason cannot have y")
        if y is None and reason == "observed":
            raise ValueError("observed label_reason must have y")
        if record["quality_state"] != "pass":
            audit["excluded_quality_state"] += 1
            continue
        if trade is None:
            audit["excluded_no_trade_date"] += 1
            continue
        h0, n0, h1, n1 = (_count(record[x], x) for x in
                          ("h_early", "n_early", "h_late", "n_late"))
        if h0 > n0 or h1 > n1:
            raise ValueError("help count exceeds eligible count")
        if min(n0, n1) < cfg.min_pool_authors:
            audit["excluded_small_pool"] += 1
            continue
        purity = _finite(record["purity"], "purity")
        expected = 0.5 * (h0/n0 + h1/n1)
        if not 0 <= purity <= 1 or abs(purity-expected) > 1e-6:
            raise ValueError("purity inconsistent with equal-window help counts")
        try:
            x = tuple(_finite(record[name], name) for name in names)
        except ValueError:
            audit["excluded_missing_or_nonfinite_controls"] += 1
            continue
        rows.append(Row(asset, market, obs_date, decision, available, trade,
                        due, y, purity, h0, n0, h1, n1, x, reason))
        audit["complete_predictors"] += 1
        if y is None:
            audit[f"unlabeled_{reason}"] += 1
    if len(markets) > 1:
        raise ValueError("evaluate a single market/calendar per run")
    # Multiple weekend decisions may target the same next tradable opening.
    # Keep latest decision available at that opening, never count the same
    # asset/opening multiple times across the evaluation.
    unique: dict[tuple[str, date], Row] = {}
    for row in sorted(rows, key=lambda r: (r.decision_at, r.date, r.asset)):
        k = (row.asset, row.trade_date)
        if k in unique:
            audit["excluded_same_asset_trade_date"] += 1
        unique[k] = row
    return sorted(unique.values(), key=lambda r: (r.trade_date, r.asset)), audit


def _beta_prior(train: Sequence[Row], slot: str, cfg: Config) -> tuple[float, float]:
    """Empirical-Bayes moment estimate, accounting for finite binomial counts."""
    h = np.array([getattr(r, f"h_{slot}") for r in train], dtype=float)
    n = np.array([getattr(r, f"n_{slot}") for r in train], dtype=float)
    props = h / n
    # Clip only prior parameters to ensure proper beta distribution.
    mean = float(np.clip(np.mean(props), 1e-3, 1-1e-3))
    inv_n = float(np.mean(1 / n))
    var = float(np.var(props, ddof=1)) if len(train) > 1 else 0.0
    rho = ((var / (mean*(1-mean))) - inv_n) / max(1-inv_n, 1e-9)
    strength = float(np.clip(1 / max(rho, 1e-6) - 1,
                             cfg.prior_strength_floor, cfg.prior_strength_ceiling))
    return mean * strength, (1-mean) * strength


def _smooth(rows: Sequence[Row], priors: Mapping[str, tuple[float, float]]) -> np.ndarray:
    a0, b0 = priors["early"]
    a1, b1 = priors["late"]
    return np.array([0.5*((r.h_early+a0)/(r.n_early+a0+b0) +
                         (r.h_late+a1)/(r.n_late+a1+b1)) for r in rows])


def _x(rows: Sequence[Row], asset_levels: Sequence[str]) -> np.ndarray:
    # Fixed effects: first trained asset is reference category. Novel assets
    # are excluded before scoring; no assumption they behave like reference.
    return np.array([list(r.x) + [float(r.asset == a) for a in asset_levels[1:]]
                     for r in rows], dtype=float)


def _fit_logistic(x: np.ndarray, y: np.ndarray, cfg: Config):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=cfg.classifier_C, solver="lbfgs", max_iter=3000,
                               random_state=cfg.seed).fit(scaler.transform(x), y)
    if max(model.n_iter_) >= model.max_iter:
        raise RuntimeError("logistic training did not converge")
    return lambda xx: model.predict_proba(scaler.transform(xx))[:, 1]


def _percentile(value: float, history: np.ndarray) -> float:
    return float(100*(np.count_nonzero(history < value) +
                      0.5*np.count_nonzero(history == value))/len(history))


def _metrics(y: np.ndarray, p: np.ndarray, budget: float) -> dict[str, Any]:
    if len(y) == 0:
        return {"n": 0, "brier": None, "log_loss": None, "roc_auc": None,
                "pr_auc": None, "base_rate": None, "calibration_bins": []}
    p_clip = np.clip(p, 1e-12, 1-1e-12)
    y_bool = y.astype(bool)
    k = max(1, int(math.floor(budget*len(y))))
    # Retrospective equal budget rank metric, NOT a feasible live alert rule.
    selected = np.argsort(-p, kind="stable")[:k]
    tp = int(np.sum(y[selected]))
    bins = []
    for lo in range(10):
        left, right = lo/10, (lo+1)/10
        mask = (p >= left) & ((p < right) if lo < 9 else (p <= right))
        if np.any(mask):
            bins.append({"lower": left, "upper": right, "n": int(np.sum(mask)),
                         "mean_pred": float(np.mean(p[mask])), "event_rate": float(np.mean(y[mask]))})
    return {"n": len(y), "event_n": int(np.sum(y)), "base_rate": float(np.mean(y)),
            "brier": float(np.mean((y-p)**2)),
            "log_loss": float(-np.mean(np.where(y_bool, np.log(p_clip), np.log(1-p_clip)))),
            "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else None,
            "pr_auc": float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else None,
            "calibration_bins": bins,
            "equal_budget_retrospective": {
                "alert_n": k, "tp": tp, "fp": k-tp, "precision": tp/k,
                "recall": tp/int(np.sum(y)) if np.sum(y) else None,
                "note": "retrospective score ranking; not a deployable alert threshold"
            }}


def _bootstrap_delta(predictions: Sequence[Mapping[str, Any]], cfg: Config,
                     block: int | None = None) -> dict[str, Any]:
    """Moving-block bootstrap, preserving each entire market-date cross-section."""
    days: defaultdict[str, list[float]] = defaultdict(list)
    for p in predictions:
        if p["y"] is not None:
            days[p["trade_date"]].append((p["y"]-p["pred_p0"])**2-(p["y"]-p["pred_p2"])**2)
    ordered = sorted(days)
    block = block or cfg.block_days
    if len(ordered) < 2*block:
        return {"lower_95": None, "upper_95": None, "block_days": block,
                "day_count": len(ordered), "reason": "fewer_than_two_blocks"}
    sums = np.array([sum(days[d]) for d in ordered])
    ns = np.array([len(days[d]) for d in ordered])
    n = len(ordered)
    rng = np.random.default_rng(cfg.seed + block)
    samples = []
    for _ in range(cfg.bootstrap_draws):
        starts = rng.integers(0, n-block+1, size=math.ceil(n/block))
        indices = (starts[:, None]+np.arange(block)).ravel()[:n]
        samples.append(float(np.sum(sums[indices])/np.sum(ns[indices])))
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return {"lower_95": float(lo), "upper_95": float(hi), "block_days": block,
            "day_count": len(ordered), "draws": cfg.bootstrap_draws}


def _independent_count(predictions: Sequence[Mapping[str, Any]], flag: str, horizon: int,
                       all_dates: Sequence[str]) -> int:
    """Conservative market episode count: suppress co-occurring asset outcomes."""
    where = {d:i for i,d in enumerate(all_dates)}
    dates = sorted({p["trade_date"] for p in predictions if p.get(flag) == 1})
    last = -horizon
    count = 0
    for d in dates:
        i = where[d]
        if i-last >= horizon:
            count += 1
            last = i
    return count


def evaluate(raw: Iterable[Mapping[str, Any]], controls: Sequence[str], *,
             cfg: Config = Config(), as_of: datetime,
             dataset_type: str, blockers: Sequence[str] = ()) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return frozen-date report and time-forward prediction ledger."""
    cfg.validate()
    names = _controls(controls)
    if dataset_type not in ("real", "synthetic", "unavailable"):
        raise ValueError("invalid dataset_type")
    if not isinstance(blockers, (tuple, list)) or not all(isinstance(b, str) for b in blockers):
        raise ValueError("blockers must be a list of reason strings")
    rows, audit = prepare_rows(raw, names, cfg, as_of)
    if dataset_type == "unavailable" and (audit["input_rows"] or not blockers):
        raise ValueError("unavailable data must have zero rows and explicit blockers")
    # Never generate publishable predictions from real input that failed source audit.
    source_blocked = dataset_type != "synthetic" and bool(blockers)
    market_names = sorted({r.market for r in rows})
    if source_blocked:
        audit["source_blocked_rows"] = len(rows)
        rows = []
    dates = sorted({r.trade_date for r in rows})
    by_date: defaultdict[date, list[Row]] = defaultdict(list)
    for row in rows:
        by_date[row.trade_date].append(row)
    predictions = []
    folds = []
    for start in range(cfg.min_train_days + cfg.embargo_days, len(dates), cfg.test_days):
        fold = len(folds)
        test_dates = dates[start:start+cfg.test_days]
        test_pre = [r for d in test_dates for r in by_date[d]]
        test_cutoff = min(r.decision_at for r in test_pre)
        # Conservative date embargo, plus actual label-known cutoff.
        train_dates = dates[:start-cfg.embargo_days]
        train = [r for d in train_dates for r in by_date[d] if
                 r.decision_at < test_cutoff and r.y is not None and
                 r.label_due_at is not None and r.label_due_at < test_cutoff]
        train_days = len({r.trade_date for r in train})
        classes = Counter(r.y for r in train)
        result = {"fold_id": fold, "train_n": len(train), "train_days": train_days,
                  "train_events": classes[1], "train_non_events": classes[0],
                  "test_start_trade_date": test_dates[0].isoformat(),
                  "test_end_trade_date": test_dates[-1].isoformat(),
                  "fit_cutoff": test_cutoff.isoformat(),
                  "purged_date_groups": cfg.embargo_days,
                  "test_n_before_unseen_asset": len(test_pre)}
        if (train_days < cfg.min_train_days or len(train) < cfg.min_train_rows or
                min(classes[0], classes[1]) < cfg.min_train_class):
            result["status"] = "insufficient_train_data"
            folds.append(result)
            continue
        assets = sorted({r.asset for r in train})
        test = [r for r in test_pre if r.asset in assets]
        audit["excluded_unseen_asset"] += len(test_pre)-len(test)
        if not test:
            result["status"] = "no_seen_assets"
            folds.append(result)
            continue
        xtrain, xtest = _x(train, assets), _x(test, assets)
        ytrain = np.array([r.y for r in train], dtype=int)
        priors = {w:_beta_prior(train, w, cfg) for w in ("early", "late")}
        strans, stest = _smooth(train, priors), _smooth(test, priors)
        residual_scaler = StandardScaler().fit(xtrain)
        residual_model = Ridge(alpha=cfg.residual_ridge).fit(
            residual_scaler.transform(xtrain), strans)
        rtrain = strans-residual_model.predict(residual_scaler.transform(xtrain))
        rtest = stest-residual_model.predict(residual_scaler.transform(xtest))
        rawtrain = np.array([r.purity for r in train])
        rawtest = np.array([r.purity for r in test])
        fit0 = _fit_logistic(xtrain, ytrain, cfg)
        fit1 = _fit_logistic(np.column_stack([xtrain, rawtrain]), ytrain, cfg)
        fit2 = _fit_logistic(np.column_stack([xtrain, rtrain]), ytrain, cfg)
        p0, p1, p2 = fit0(xtest), fit1(np.column_stack([xtest, rawtest])), fit2(np.column_stack([xtest, rtest]))
        # Fit alert thresholds ONLY using training prediction scores.
        threshold0 = float(np.quantile(fit0(xtrain), 1-cfg.alert_budget))
        threshold2 = float(np.quantile(fit2(np.column_stack([xtrain, rtrain])),
                                       1-cfg.alert_budget))
        histories = {asset: np.array([rtrain[i] for i, r in enumerate(train)
                                     if r.asset == asset])[-cfg.min_score_history:]
                     for asset in assets}
        result.update({"status": "scored", "test_n": len(test),
                       "train_last_decision_at": max(r.decision_at for r in train).isoformat(),
                       "train_latest_label_due_at": max(r.label_due_at for r in train).isoformat(),
                       "priors": {w: [float(a), float(b)] for w, (a,b) in priors.items()},
                       "threshold_p0": threshold0, "threshold_p2": threshold2})
        current = []
        for i,r in enumerate(test):
            hist = histories[r.asset]
            residual = float(rtest[i])
            score_pct = None
            z_r = None
            if len(hist) >= cfg.min_score_history:
                score_pct = _percentile(residual, hist)
                center = float(np.median(hist))
                mad = float(np.median(np.abs(hist-center)))
                z_r = (residual-center)/max(cfg.residual_scale_floor, 1.4826*mad)
            pred = {"fold_id": fold, "market": r.market, "asset": r.asset,
                    "date": r.date.isoformat(), "trade_date": r.trade_date.isoformat(),
                    "decision_at": r.decision_at.isoformat(),
                    "earliest_trade_at": r.earliest_trade_at.isoformat(),
                    "label_due_at": r.label_due_at.isoformat() if r.label_due_at else "",
                    "fit_cutoff": test_cutoff.isoformat(),
                    "train_latest_label_due_at": result["train_latest_label_due_at"],
                    "y": r.y, "label_reason": r.label_reason, "purity": r.purity,
                    "smoothed_purity": float(stest[i]), "residual": residual,
                    "score_percentile": score_pct, "residual_z": z_r,
                    "pred_p0": float(p0[i]), "pred_p1": float(p1[i]), "pred_p2": float(p2[i]),
                    "threshold_p0": threshold0, "threshold_p2": threshold2,
                    "alert_p0": int(p0[i] >= threshold0), "alert_p2": int(p2[i] >= threshold2),
                    "dataset_type": dataset_type}
            predictions.append(pred)
            current.append(pred)
        matured = [p for p in current if p["y"] is not None]
        result["test_matured_n"] = len(matured)
        result["delta_brier"] = float(np.mean([(p["y"]-p["pred_p0"])**2-
                                                (p["y"]-p["pred_p2"])**2
                                                for p in matured])) if matured else None
        folds.append(result)
    matured = [p for p in predictions if p["y"] is not None]
    y = np.array([p["y"] for p in matured], dtype=int)
    metrics = {m:_metrics(y, np.array([p[f"pred_{m}"] for p in matured]), cfg.alert_budget)
               for m in ("p0", "p1", "p2")}
    delta = (metrics["p0"]["brier"]-metrics["p2"]["brier"]) if matured else None
    ci = _bootstrap_delta(matured, cfg)
    date_strings = [d.isoformat() for d in dates]
    independent_events = _independent_count(matured, "y", cfg.horizon, date_strings)
    independent_alerts = _independent_count(matured, "alert_p2", cfg.horizon, date_strings)
    alert_metrics = {}
    for m in ("p0", "p2"):
        flagged = [p for p in matured if p[f"alert_{m}"]]
        tp = sum(p["y"] for p in flagged)
        alert_metrics[m] = {"alert_n": len(flagged), "tp": tp, "fp": len(flagged)-tp,
                            "precision": tp/len(flagged) if flagged else None,
                            "recall": tp/int(np.sum(y)) if np.sum(y) else None,
                            "false_positives_per_252_asset_observations":
                                252*(len(flagged)-tp)/len(matured) if matured else None}
    budget0 = metrics["p0"].get("equal_budget_retrospective", {}).get("precision")
    budget2 = metrics["p2"].get("equal_budget_retrospective", {}).get("precision")
    gates = {
        "real": dataset_type == "real",
        "formal_cn_controls": market_names == ["CN_EQUITY_ETF_CNY"] and EXPECTED_CN_CONTROLS <= set(names),
        "default_config": cfg == Config(),
        "fixed_budget_precision_improvement": budget0 is not None and budget2 is not None and budget2 > budget0,
        "no_source_blockers": not blockers,
        "matured_predictions": bool(matured),
        "independent_event_count_at_least_min": independent_events >= cfg.min_independent_events,
        "independent_alert_count_at_least_min": independent_alerts >= cfg.min_independent_alerts,
        "positive_delta_and_ci": delta is not None and delta > 0 and ci["lower_95"] is not None and ci["lower_95"] > 0,
        "two_positive_folds_descriptive": sum((f.get("delta_brier") or 0) > 0 for f in folds) >= 2,
    }
    # Fold consistency is NOT independent replication. Even all gates passing
    # cannot upgrade to validated or trade-ready without independent evidence.
    if dataset_type == "synthetic":
        status = "synthetic_only"
    elif blockers:
        status = "source_blocked"
    elif not all(gates[k] for k in ("matured_predictions", "independent_event_count_at_least_min",
                                    "independent_alert_count_at_least_min")) or ci["lower_95"] is None:
        status = "not_evaluable_insufficient_data"
    elif not gates["formal_cn_controls"] or not gates["default_config"]:
        status = "exploratory_modified_protocol"
    elif not gates["positive_delta_and_ci"]:
        status = "no_supported_increment"
    elif not gates["two_positive_folds_descriptive"]:
        status = "inconsistent_increment"
    elif not gates["fixed_budget_precision_improvement"]:
        status = "candidate_increment_without_alert_improvement"
    else:
        status = "candidate_requires_independent_replication"
    report = {"protocol": PROTOCOL, "status": status, "dataset_type": dataset_type,
              "as_of": as_of.isoformat(), "controls": list(names), "config": asdict(cfg),
              "market_names": market_names,
              "missing_formal_cn_controls": sorted(EXPECTED_CN_CONTROLS-set(names)),
              "row_audit": dict(audit), "source_blockers": list(blockers),
              "trade_date_count": len(dates), "folds": folds,
              "prediction_n": len(predictions), "matured_n": len(matured),
              "unmatured_or_censored_n": len(predictions)-len(matured),
              "metrics": metrics, "primary_delta_brier_m0_minus_m2": delta,
              "paired_block_bootstrap": ci,
              "block_sensitivity": [_bootstrap_delta(matured, cfg, block=b)
                                    for b in (2*cfg.block_days, 3*cfg.block_days)],
              "train_threshold_alert_metrics": alert_metrics,
              "independent_downside_episodes_conservative": independent_events,
              "independent_alert_episodes_conservative": independent_alerts,
              "gates": gates,
              "limitations": ["A manifest and hashes bind inputs, not the reliability of upstream source claims.",
                    "Synthetic results are software checks only.",
                    "No independent external replication, power preregistration, classification audit, "
                    "or fee-after-opportunity-cost economic gate is established by this evaluation alone.",
                    "Even positive held-out Brier improvement is prediction, not causation or a trading signal."]}
    return report, predictions


PREDICTION_COLUMNS = ["fold_id", "market", "asset", "date", "trade_date",
                      "decision_at", "earliest_trade_at", "label_due_at",
                      "fit_cutoff", "train_latest_label_due_at", "y", "label_reason",
                      "purity", "smoothed_purity", "residual", "score_percentile", "residual_z",
                      "pred_p0", "pred_p1", "pred_p2", "threshold_p0", "threshold_p2",
                      "alert_p0", "alert_p2", "dataset_type"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--audit", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--controls", help="comma-separated; if supplied must equal auditor list")
    parser.add_argument("--horizon", type=int, default=Config.horizon)
    parser.add_argument("--embargo-days", type=int, default=Config.embargo_days)
    parser.add_argument("--min-train-days", type=int, default=Config.min_train_days)
    parser.add_argument("--test-days", type=int, default=Config.test_days)
    parser.add_argument("--min-pool-authors", type=int, default=Config.min_pool_authors)
    parser.add_argument("--bootstrap-draws", type=int, default=Config.bootstrap_draws)
    args = parser.parse_args(argv)
    panel_bytes = args.panel.read_bytes()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    digest = hashlib.sha256(panel_bytes).hexdigest()
    if digest != audit.get("panel_sha256"):
        raise ValueError("panel_sha256 does not match audit; regenerate the as-of panel")
    controls = _controls(audit.get("controls", []))
    if args.controls is not None and tuple(args.controls.split(",")) != controls:
        raise ValueError("CLI controls do not match panel audit controls")
    as_of = _timestamp(audit.get("as_of"), "audit.as_of")
    cfg = Config(horizon=args.horizon, embargo_days=args.embargo_days,
                 min_train_days=args.min_train_days, test_days=args.test_days,
                 min_pool_authors=args.min_pool_authors, bootstrap_draws=args.bootstrap_draws,
                 block_days=args.horizon)
    if "horizon" in audit and int(audit["horizon"]) != cfg.horizon:
        raise ValueError("horizon differs from panel label horizon")
    if audit.get("dataset_type") == "real" and audit.get("status") == "prepared":
        if audit.get("horizon") != cfg.horizon or audit.get("loss_threshold") != 0.10:
            raise ValueError("real prepared labels must match declared 20-session, 10% loss contract")
    if audit.get("status") == "blocked" and not audit.get("blockers"):
        raise ValueError("blocked audit requires blocker reasons")
    with args.panel.open(newline="", encoding="utf-8-sig") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None or not (REQUIRED | set(controls)) <= set(reader.fieldnames):
            raise ValueError("prepared panel is missing required fields")
        report, predictions = evaluate(reader, controls, cfg=cfg, as_of=as_of,
                                       dataset_type=audit.get("dataset_type"),
                                       blockers=audit.get("blockers", []))
    report["input_panel_sha256"] = digest
    report["input_audit_sha256"] = hashlib.sha256(args.audit.read_bytes()).hexdigest()
    outputs = [args.out_dir / "predictions.csv", args.out_dir / "evaluation.json"]
    if any(p.resolve() in {args.panel.resolve(), args.audit.resolve()} for p in outputs):
        raise ValueError("output would overwrite input")
    if any(p.exists() for p in outputs):
        raise ValueError("result directory already contains evaluation artifacts; freeze a new run directory")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=PREDICTION_COLUMNS)
        writer.writeheader()
        writer.writerows(predictions)
    report["predictions_sha256"] = hashlib.sha256((args.out_dir / "predictions.csv").read_bytes()).hexdigest()
    (args.out_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
    print(f"{report['status']}: {report['matured_n']} matured out-of-sample predictions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
