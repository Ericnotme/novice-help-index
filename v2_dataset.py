"""Build an auditable point-in-time panel for novice-help v2 (stdlib only).

Input text stays private. The index must use the classifier named by its manifest.
This module verifies hashes, declared provenance, count identities and timestamps;
declarations are not independent verification of a provider's capture completeness.
"""
import argparse
import csv
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from pathlib import Path
from statistics import fmean, pstdev
from zoneinfo import ZoneInfo

DAY = timedelta(days=1)
BASE = ("asset", "market", "date", "decision_at", "features_available_at",
        "earliest_trade_at", "label_due_at", "y", "label_reason", "quality_state",
        "purity", "h_early", "n_early", "h_late", "n_late",
        "fomo_share", "panic_share", "mixed_share")
BUILT_IN = {"return1", "return5", "return20", "volatility20", "turnover20",
            "volume_ratio5_15", "discussion_count", "marketing_share",
            "coverage_rate28", "weekday", "holiday_or_non_session", "first_seen_share"}

REAL_REQUIRED_CONTROLS = BUILT_IN | {"etf_net_flow", "etf_premium", "market_breadth",
    "put_call", "market_volatility", "news_attention", "search_attention", "first_seen_share"}

def day(v):
    d = date.fromisoformat(v)
    if d.isoformat() != v:
        raise ValueError(f"Expected ISO date: {v!r}")
    return d

def stamp(v):
    s = datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    if s.tzinfo is None or s.utcoffset() is None:
        raise ValueError("Timestamp must include UTC offset")
    return s

def finite(v, positive=False):
    f = float(v)
    if not math.isfinite(f) or (positive and f <= 0):
        raise ValueError(f"Invalid numeric value: {v!r}")
    return f

def count(v):
    if isinstance(v, bool) or int(v) != v or v < 0:
        raise ValueError(f"Invalid count: {v!r}")
    return int(v)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_csv(path, fields):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if set(fields) - set(r.fieldnames or ()):
            raise ValueError(f"{path}: missing columns {sorted(set(fields)-set(r.fieldnames or ()))}")
        rows = list(r)
        if any(None in row for row in rows):
            raise ValueError(f"{path}: excess CSV columns")
        return rows

def controls_config(config):
    controls = config["controls"]
    if not isinstance(controls, dict) or not controls or set(controls) & set(BASE):
        raise ValueError("controls must be a nonempty feature->max_age_days mapping with no reserved names")
    ages = {}
    for k, v in controls.items():
        v = v.get("max_age_days") if isinstance(v, dict) else v
        if type(v) is not int or v < 0:
            raise ValueError(f"Invalid max_age_days for {k}")
        ages[k] = v
    return ages

def config_values(cfg):
    assets = cfg["assets"]
    pools = cfg["pools"]
    if not isinstance(assets, dict) or not assets or not all(assets.values()):
        raise ValueError("assets requires asset:market mapping")
    if not isinstance(pools, list) or len(pools) != 2 or len(set(pools)) != 2:
        raise ValueError("pools must identify early and late windows in order")
    tz = ZoneInfo(cfg.get("timezone", "Asia/Shanghai"))
    deadline = time.fromisoformat(cfg.get("decision_time", "23:59:59"))
    if deadline.tzinfo:
        raise ValueError("decision_time must be a local wall-clock time")
    windows = {}
    for pool in pools:
        start, end = [time.fromisoformat(x) for x in cfg["windows"][pool]]
        if start.tzinfo or end.tzinfo or not start < end <= deadline:
            raise ValueError("Invalid fixed capture window")
        windows[pool] = start, end
    if windows[pools[0]][1] > windows[pools[1]][0]:
        raise ValueError("Early and late windows overlap or are out of order")
    return assets, pools, tz, deadline, windows, controls_config(cfg)

def validate_inputs(manifest, paths, config):
    """Validate immutable input digests and required provider attestations."""
    kind = manifest.get("dataset_type")
    if kind not in {"real", "synthetic"}:
        raise ValueError("manifest.dataset_type must be real or synthetic")
    as_of = stamp(manifest["as_of"])
    if manifest.get("classifier_version") != config.get("classifier_version"):
        raise ValueError("manifest classifier_version must equal frozen protocol")
    meta = manifest.get("files", {})
    for key, path in paths.items():
        info = meta.get(key)
        if not isinstance(info, dict) or not str(info.get("source", "")).strip():
            raise ValueError(f"Missing source provenance for {key}")
        if info.get("sha256") != sha(path):
            raise ValueError(f"Input digest mismatch for {key}")
        if kind == "real" and (info.get("authorized") is not True or
                                info.get("point_in_time") is not True or
                                not str(info.get("evidence", "")).strip()):
            raise ValueError(f"Real {key} requires authorization, point-in-time evidence and source")
    if kind == "real":
        if "label_audit" not in paths:
            raise ValueError("Real runs need an independent held-out label audit")
        for key in ("index", "captures"):
            if meta[key].get("fixed_window") is not True:
                raise ValueError(f"{key}: real fixed-window capture declaration absent")
        if meta["index"].get("classifier_version") != config["classifier_version"]:
            raise ValueError("Index provenance classifier version differs from protocol")
        if meta["prices"].get("point_in_time_adjustment") is not True:
            raise ValueError("Real price input requires consistent point-in-time adjustment evidence")
        if meta["calendar"].get("full_market_sessions") is not True:
            raise ValueError("Real calendar input must attest full sessions (including suspended assets)")
    return kind, as_of

def prepared_captures(captures, cfg, as_of):
    assets, pools, tz, deadline, windows, _ = config_values(cfg)
    cells = {}
    for r in captures:
        d, a, p = day(r["date"]), r["asset"], r["pool"]
        key = d, a, p
        if a not in assets or p not in pools or key in cells or r["complete"] not in ("0", "1"):
            raise ValueError(f"Unknown or duplicate capture key: {key}")
        finish = None
        if r["complete"] == "1":
            candidate = stamp(r["finished_at"]).astimezone(tz)
            if (candidate.date() == d and windows[p][1] <= candidate.time() <= deadline
                    and candidate <= as_of):
                finish = candidate
        cells[key] = finish
    return cells

def make_calendar(rows, assets):
    sessions = defaultdict(list)
    seen = set()
    for r in rows:
        market, d = r["market"], day(r["date"])
        if market not in assets.values():
            raise ValueError(f"Unexpected market {market}")
        op, cl = stamp(r["open_at"]), stamp(r["close_at"])
        if op >= cl or (market, d) in seen:
            raise ValueError("Invalid or duplicate calendar session")
        seen.add((market, d))
        sessions[market].append((d, op, cl))
    for market in set(assets.values()):
        entries = sorted(sessions[market])
        if any(b[1] <= a[2] for a, b in zip(entries, entries[1:])):
            raise ValueError(f"Calendar sessions overlap or are not chronological: {market}")
        sessions[market] = entries
    return sessions

def prepare_prices(rows, calendars, assets, as_of):
    session_by_market = {m: {s[0]: s for s in entries} for m, entries in calendars.items()}
    quotes = defaultdict(dict)
    seen = set()
    for r in rows:
        a, d = r["asset"], day(r["date"])
        if a not in assets or (a,d) in seen or d not in session_by_market[assets[a]]:
            raise ValueError(f"Quote outside calendar or duplicate {a} {d}")
        seen.add((a,d))
        available = stamp(r["available_at"])
        if available < session_by_market[assets[a]][d][2]:
            raise ValueError("Complete daily bar available before market close")
        if available > as_of:
            continue
        bar = (finite(r["open"], True) if r["open"] else None,
               finite(r["close"], True) if r["close"] else None,
               finite(r["volume"]) if r["volume"] else None,
               finite(r["turnover"]) if r["turnover"] else None,
               available)
        if any(v is not None and v < 0 for v in bar[2:4]):
            raise ValueError("Negative volume/turnover")
        quotes[a][d] = bar
    return quotes

def prepare_controls(rows, assets, features, as_of, tz):
    history = defaultdict(lambda: defaultdict(list))
    seen = set()
    for r in rows:
        a, f, d = r["asset"], r["feature"], day(r["date"])
        if a not in assets or f not in features or f in BUILT_IN:
            raise ValueError(f"Unexpected or built-in control key {a} {f}")
        avail = stamp(r["available_at"])
        if avail.astimezone(tz).date() < d or not r["source"].strip():
            raise ValueError("Control availability precedes observation or lacks source")
        if r.get("published_at") and stamp(r["published_at"]) > avail:
            raise ValueError("Control available before published")
        if r.get("ingested_at") and stamp(r["ingested_at"]) > as_of:
            raise ValueError("Control ingestion after research cutoff")
        if r.get("ingested_at"):
            # An earlier publication cannot make a late local observation tradable.
            avail = max(avail, stamp(r["ingested_at"]))
        key = a, f, d, avail
        if key in seen:
            raise ValueError("Duplicate control date/revision availability")
        seen.add(key)
        if avail <= as_of:
            history[a, f][d].append((avail, finite(r["value"]) if r["value"] != "" else None))
    for dates in history.values():
        for versions in dates.values():
            versions.sort()
    return history

def get_control(history, asset, feature, d, decision, max_age):
    dates = history.get((asset, feature), {})
    # Do not skip to older nonmissing values if the latest available observation is missing.
    for dt in sorted(dates, reverse=True):
        if dt > d:
            continue
        if (d-dt).days > max_age:
            break
        for avail, v in reversed(dates[dt]):
            if avail <= decision:
                return v, avail
    return None, None

def price_features(asset, d, decision, sessions, quotes):
    """Latest fully available scheduled session, no skipping a missing latest bar."""
    closes = [s[2] for s in sessions]
    cutoff = bisect_right(closes, decision)
    by_day = quotes.get(asset, {})
    window = [by_day.get(s[0]) for s in sessions[max(0, cutoff-21):cutoff]]
    # Preserve exact market sessions (in particular missing/suspended bars).
    if any(b is None or b[-1] > decision for b in window) or not window:
        return {}, None
    out = {}
    if window[-1][1] is not None:
        for n in (1, 5, 20):
            if len(window) > n and all(b[1] is not None for b in window[-(n+1):]):
                out[f"return{n}"] = window[-1][1]/window[-(n+1)][1]-1
    if len(window) == 21 and all(b[1] is not None for b in window):
        out["volatility20"] = pstdev([math.log(b[1]/a[1]) for a,b in zip(window,window[1:])])*math.sqrt(252)
    if len(window) >= 20:
        w = window[-20:]
        if all(b[3] is not None for b in w):
            out["turnover20"] = fmean(b[3] for b in w)
        if all(b[2] is not None for b in w):
            ref = fmean(b[2] for b in w[:15])
            if ref > 0:
                out["volume_ratio5_15"] = fmean(b[2] for b in w[15:])/ref
    return out, max(b[-1] for b in window)

def outcome(asset, decision, sessions, quotes, as_of, horizon, loss):
    """20-session close-to-entry-open max adverse return, not peak-to-trough."""
    i = bisect_right([s[1] for s in sessions], decision)
    if i >= len(sessions):
        return "", "", "", "calendar_horizon_unknown"
    e = sessions[i][1].isoformat()
    if i+horizon > len(sessions):
        return e, "", "", "calendar_horizon_unknown"
    future = sessions[i:i+horizon]
    due = future[-1][2]
    if due > as_of:
        return e, due.isoformat(), "", "pending_horizon"
    by_day = quotes.get(asset, {})
    entry = by_day.get(future[0][0])
    if entry is not None and (not entry[0] or not entry[2]):
        return e, due.isoformat(), "", "untradable_entry"
    bars = [by_day.get(s[0]) for s in future]
    if any(b is None or b[1] is None or not b[2] for b in bars):
        return e, due.isoformat(), "", "missing_or_unconfirmed_bar"
    if not bars[0][0]:
        return e, due.isoformat(), "", "untradable_entry"
    due = max(due, *(b[-1] for b in bars))
    if due > as_of:
        return e, due.isoformat(), "", "pending_horizon"
    y = int(min(b[1]/bars[0][0]-1.0 for b in bars) <= -loss+1e-12)
    return e, due.isoformat(), y, "observed"

def verified_pool_counts(row, pools):
    detail = json.loads(row["pool_audit"])
    if set(detail) != set(pools):
        raise ValueError("Unexpected pool audit keys")
    vals = []
    for p in pools:
        stats = detail[p]
        numbers = {k: count(v) for k,v in stats.items()}
        h, n = numbers.get("novice", 0), numbers.get("eligible", 0)
        if h > n or numbers.get("complete", 0) not in (0,1):
            raise ValueError("Invalid pool audit numerator/denominator")
        if n != sum(numbers.get(x, 0) for x in ("novice", "ordinary", "ambiguous")):
            raise ValueError("Pool numerator/denominator not consistent with label counts")
        if n > numbers.get("received", 0):
            raise ValueError("Eligible count exceeds received")
        reported_categories = {"novice","ordinary","ambiguous","professional","promotion",
                               "tutorial","off_topic","uncertain","duplicate","author_cap","late"}
        if sum(numbers.get(x,0) for x in reported_categories) != numbers.get("received",0):
            raise ValueError("Pool received count not reconciled with categories/exclusions")
        vals.append(numbers)
    if any(row.get(k,"") != "" and int(row[k]) != sum(v.get(k,0) for v in vals)
           for k in ("novice","eligible","received")):
        raise ValueError("Daily aggregate disagrees with pool audit counts")
    if row["purity"] != "":
        if not all(v.get("eligible") and v.get("complete") == 1 for v in vals):
            raise ValueError("Reported purity requires both complete, nonempty pools")
        reconstructed = fmean(v.get("novice",0)/v["eligible"] for v in vals)
        if not math.isclose(finite(row["purity"]), reconstructed, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("v1 purity disagrees with fixed equal-weight denominator")
    return vals

def verified_v2_extras(row, vals, classifier_version, kind, d, a, pools, cells):
    """Validate optional direction and observation-pool-new-author aggregates.

    A first-seen proxy is computed from accepted authors by v2_index, never
    accepted from a purchaser, third party, or an external feature file.
    """
    matching = row.get("classifier_version") == classifier_version
    if kind == "real" and not matching:
        raise ValueError("Real aggregate row classifier_version is missing or mismatched")
    blank_directions = {k:"" for k in ("fomo_share","panic_share","mixed_share")}
    if not matching:
        return None, blank_directions
    directions = {}
    for k in blank_directions:
        raw = row.get(k,"")
        if raw is None or raw == "":
            directions[k] = ""
        else:
            value = finite(raw)
            if not 0 <= value <= 1:
                raise ValueError(f"Invalid {k} outside [0,1]")
            directions[k] = value
    if sum(v for v in directions.values() if v != "") > 1+1e-12:
        raise ValueError("Exclusive direction shares sum above 1")
    complete = str(row.get("first_seen_history_complete",""))
    if complete not in {"", "0", "1"}:
        raise ValueError("Invalid first_seen_history_complete flag")
    raw = row.get("first_seen_share","")
    if complete != "1":
        if raw not in ("",None):
            raise ValueError("First-seen share reported without complete 90-day history")
        return None, directions
    # Verify the claim against the independent capture ledger, not simply
    # whatever flags the aggregate carries. All prior 90 days must be complete.
    if not all(cells.get((d-i*DAY,a,p)) is not None for i in range(91) for p in pools):
        raise ValueError("First-seen complete history conflicts with capture ledger")
    if raw in ("",None):
        return None, directions
    share = finite(raw)
    if not 0 <= share <= 1:
        raise ValueError("First-seen share must be in [0,1]")
    unique, new = row.get("unique_authors"), row.get("first_seen_authors")
    if kind == "real" or (unique not in (None,"") and new not in (None,"")):
        unique, new = int(unique), int(new)
        ns = [v.get("eligible",0) for v in vals]
        if (not max(ns) <= unique <= sum(ns) or not 0 <= new <= unique or unique == 0
                or not math.isclose(new/unique,share,rel_tol=1e-9,abs_tol=1e-9)):
            raise ValueError("First-seen aggregate counts disagree with eligible authors/share")
    return share,directions


def percentile_rank_threshold(values, pct):
    return sorted(values)[max(0, math.ceil(len(values)*pct)-1)]

def label_review_pass(audits, config, d):
    # Latest earlier independent audit must match the actual scoring classifier.
    possible = [a for a in audits if a.get("review_date") and day(a["review_date"]) < d
                and a.get("classifier_version") == config["classifier_version"]]
    if not possible:
        return False
    latest = max(possible,key=lambda a: day(a["review_date"]))
    return (latest.get("eligible_for_real_gate") is True
            and latest.get("dataset_kind") == "real"
            and (d-day(latest["review_date"])).days <= config.get("label_audit_max_age_days",35))

def build_dataset(cfg, index, captures, controls, prices, calendar, manifest, label_audit=None):
    assets,pools,tz,deadline,windows,control_names = config_values(cfg)
    kind, as_of = manifest["dataset_type"], stamp(manifest["as_of"])
    if kind not in {"real","synthetic"} or manifest.get("classifier_version") != cfg.get("classifier_version"):
        raise ValueError("Dataset/source classifier provenance mismatch")
    min_authors = cfg.get("min_authors",30)
    coverage_days = cfg.get("coverage_days",28)
    min_coverage_rate = cfg.get("min_coverage_rate",.9)
    horizon = cfg.get("label_horizon",20)
    loss = cfg.get("label_loss_threshold",.1)
    baseline_min = cfg.get("marketing_baseline_min",28)
    baseline_days = cfg.get("marketing_baseline_days",252)
    duplicate_max = cfg.get("duplicate_share_max",.30)
    if (not all(type(v) is int and v >= 1 for v in (min_authors,coverage_days,horizon,baseline_min,baseline_days))
        or not 0 < min_coverage_rate <= 1 or not 0 < loss < 1
        or not 0 < duplicate_max <= 1 or baseline_min > baseline_days):
        raise ValueError("Invalid quality/label settings")
    if kind == "real" and (min_authors < 30 or coverage_days < 28 or min_coverage_rate < .9
                           or horizon != 20 or loss != .10 or baseline_min < 28 or duplicate_max > .30):
        raise ValueError("Real main protocol may not relax the registered quality/label settings")
    if kind == "real" and REAL_REQUIRED_CONTROLS - set(control_names):
        raise ValueError("Real main protocol requires all registered controls; do not silently weaken baseline")
    audits = [] if label_audit is None else label_audit.get("audits",[label_audit])
    cells = prepared_captures(captures, cfg, as_of)
    sessions = make_calendar(calendar,assets)
    quotes = prepare_prices(prices,sessions,assets,as_of)
    external = prepare_controls(controls,assets,control_names,as_of,tz)
    indexed = {}
    blockers = []
    for r in index:
        a, d = r["asset"], day(r["date"])
        if a not in assets or r["market"] != assets[a] or (a,d) in indexed:
            raise ValueError("Unknown or duplicate index row")
        vals = verified_pool_counts(r,pools)
        first_seen, directions = verified_v2_extras(r,vals,cfg["classifier_version"],kind,d,a,pools,cells)
        indexed[a,d] = r,vals,first_seen,directions
    days = sorted({d for a,d in indexed} | {d for d,a,p in cells})
    if not days:
        blockers.append("no_fixed_window_observations")
    if kind == "real" and not audits:
        blockers.append("no_independent_label_audit")
    # Include missing rows in planned denominator; bound malformed timestamps.
    if days and (days[-1]-days[0]).days > 36525:
        raise ValueError("Index date span over 100 years")
    results, skipped = [], Counter()
    label_counts = Counter()
    missing_by_asset = defaultdict(Counter)
    marketing_history = defaultdict(dict)
    planned = 0
    for d in (days[0]+i*DAY for i in range((days[-1]-days[0]).days+1)) if days else ():
        decision = datetime.combine(d,deadline,tzinfo=tz)
        if decision > as_of:
            continue
        for a, market in sorted(assets.items()):
            planned += 1
            reasons = []
            obj = indexed.get((a,d))
            if obj is None:
                reasons.append("missing_index_row")
            captures_today = [cells.get((d,a,p)) for p in pools]
            if not all(captures_today):
                reasons.append("incomplete_capture")
            coverage = sum(cells.get((d-i*DAY,a,p)) is not None
                           for i in range(coverage_days) for p in pools)/(coverage_days*2)
            if coverage < min_coverage_rate:
                reasons.append("insufficient_recent_capture_coverage")
            if kind == "real" and not label_review_pass(audits,cfg,d):
                reasons.append("label_audit_not_current_or_not_passed")
            if obj:
                row, vals, first_seen, directions = obj
                n0,n1 = [v.get("eligible",0) for v in vals]
                h0,h1 = [v.get("novice",0) for v in vals]
                n = n0+n1
                if min(n0,n1) < min_authors:
                    reasons.append("too_few_eligible_authors")
                if any(v.get("complete",0) != int(bool(c)) for v,c in zip(vals,captures_today)):
                    reasons.append("capture_index_disagreement")
                if any(v.get("late",0) for v in vals):
                    reasons.append("late_post_in_index_input")
                if not row["purity"]:
                    reasons.append("missing_purity")
                total_received = sum(v.get("received",0) for v in vals)
                m = sum(v.get("promotion",0) for v in vals)
                tut = sum(v.get("tutorial",0) for v in vals)
                relevant = sum(sum(v.get(k,0) for k in ("novice","ordinary","ambiguous","professional","promotion","tutorial","author_cap")) for v in vals)
                marketing = m/relevant if relevant else None
                promotion_tutorial = (m+tut)/relevant if relevant else None
                dup_share = sum(v.get("duplicate",0) for v in vals)/total_received if total_received else None
                if dup_share is None or dup_share >= duplicate_max:
                    # Total duplicate fraction is conservative upper bound, not observed largest cluster.
                    reasons.append("duplicate_pollution_upper_bound")
                if not relevant:
                    reasons.append("no_relevant_discussion")
                if all(captures_today) and promotion_tutorial is not None:
                    hist = marketing_history[a]
                    past = [v for dt,v in hist.items() if d-baseline_days*DAY <= dt < d]
                    hist[d] = promotion_tutorial
                    if len(past) < baseline_min:
                        reasons.append("insufficient_marketing_baseline")
                    elif promotion_tutorial > percentile_rank_threshold(past,.95)+1e-12:
                        reasons.append("marketing_or_tutorial_pollution")
            if reasons:
                for reason in set(reasons):
                    skipped[reason] += 1
                    missing_by_asset[a][reason] += 1
                continue
            # No label/outcome is consulted by feature gating.
            px, px_av = price_features(a,d,decision,sessions[market],quotes)
            built = {**px,"discussion_count":n,"marketing_share":marketing,
                     "coverage_rate28":coverage,"first_seen_share":first_seen,"weekday":d.weekday(),
                     "holiday_or_non_session":int(d not in {s[0] for s in sessions[market]})}
            feature_times = [*captures_today]
            x = {}
            for f, age in control_names.items():
                if f in BUILT_IN:
                    value = built.get(f)
                    av = px_av if f in px else max(captures_today)
                else:
                    value, av = get_control(external,a,f,d,decision,age)
                if value is None or av is None or av > decision:
                    reason = f"missing_or_stale_control:{f}"
                    skipped[reason] += 1
                    missing_by_asset[a][reason] += 1
                    reasons.append(reason)
                else:
                    x[f] = value
                    feature_times.append(av)
            if reasons:
                continue
            e, due, y, lr = outcome(a,decision,sessions[market],quotes,as_of,horizon,loss)
            results.append(dict(asset=a,market=market,date=d.isoformat(),
                                decision_at=decision.isoformat(),features_available_at=max(feature_times).isoformat(),
                                earliest_trade_at=e,label_due_at=due,y=y,label_reason=lr,quality_state="pass",
                                purity=finite(row["purity"]),h_early=h0,n_early=n0,h_late=h1,n_late=n1,**directions,**x))
            label_counts[lr] += 1
    # For non-trading days sharing an entry, retain the last verified decision before that entry.
    latest = {}
    no_entry = []
    for r in results:
        if not r["earliest_trade_at"]:
            no_entry.append(r)
        else:
            key = r["asset"],stamp(r["earliest_trade_at"])
            if key in latest:
                skipped["same_entry_superseded"] += 1
                missing_by_asset[r["asset"]]["same_entry_superseded"] += 1
            latest[key] = r
    results = sorted(list(latest.values())+no_entry,key=lambda r:(r["decision_at"],r["asset"]))
    if not results:
        blockers.append("no_quality_passing_common_feature_rows")
    if not any(r["label_reason"]=="observed" for r in results):
        blockers.append("no_mature_observed_labels")
    audit = {"schema_version":2,"dataset_type":kind,"as_of":as_of.isoformat(),
             "classifier_version":cfg.get("classifier_version"),"controls":list(control_names),
             "horizon":horizon,"loss_threshold":loss,
             "planned_asset_days":planned,"passing_rows":len(results),
             "skipped_by_reason":dict(sorted(skipped.items())),
             "skipped_by_asset":{a:dict(sorted(v.items())) for a,v in sorted(missing_by_asset.items())},
             "passing_labels":dict(Counter(r["label_reason"] for r in results)),
             "labels_before_same_entry_deduplication":dict(label_counts),
             "blockers":blockers,"status":"blocked" if blockers else "prepared",
             "provider_attestations_independently_verified":False,
             "label_contract":f"next {horizon} scheduled opens/closes; min(close/entry_open-1)<=-{loss}",
             "duplicate_gate":"total duplicate fraction is conservative upper bound of largest duplicate cluster"}
    return results,audit

def write_result(out, cfg, rows, audit):
    out.mkdir(parents=True,exist_ok=True)
    dest = out/"panel.csv"
    with dest.open("w",newline="",encoding="utf-8") as f:
        writer = csv.DictWriter(f,fieldnames=[*BASE,*controls_config(cfg)])
        writer.writeheader()
        writer.writerows(rows)
    audit["panel_sha256"] = sha(dest)
    (out/"audit.json").write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    return audit

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("config","manifest","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    for k in ("index","captures","controls","prices","calendar","label-audit"):
        parser.add_argument("--"+k,type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text(encoding="utf-8"))
    manifest=json.loads(args.manifest.read_text(encoding="utf-8"))
    paths={k:getattr(args,k) for k in ("index","captures","controls","prices","calendar","label_audit")
           if getattr(args,k) is not None}
    required={"index","captures","controls","prices","calendar"}
    if manifest.get("dataset_type") == "real":
        required.add("label_audit")
    # Even a blocked run must not overwrite any supplied source path.
    all_inputs={p.resolve() for p in [args.config,args.manifest,*paths.values()]}
    if any((args.out/name).resolve() in all_inputs for name in ("panel.csv","audit.json")):
        parser.error("Output must not overwrite input")
    # Blocked data manifests can be explicitly used for honest status-only runs.
    missing=sorted((required-set(paths)) | {k for k,p in paths.items() if not p.is_file()})
    if missing:
        audit={"schema_version":2,"dataset_type":manifest.get("dataset_type","unavailable"),
               "as_of":stamp(manifest["as_of"]).isoformat(),"controls":list(controls_config(cfg)),
               "horizon":cfg.get("label_horizon",20),"loss_threshold":cfg.get("label_loss_threshold",.1),
               "status":"blocked","blockers":["missing_inputs:"+",".join(missing)],
               "passing_rows":0,"passing_labels":{},"provider_attestations_independently_verified":False}
        write_result(args.out,cfg,[],audit)
        print(json.dumps({"status":"blocked","blockers":audit["blockers"]}))
        return 0
    try:
        validate_inputs(manifest,paths,cfg)
        label_audit=json.loads(args.label_audit.read_text(encoding="utf-8")) if args.label_audit else None
        rows,audit=build_dataset(cfg,
            read_csv(args.index,("asset","market","date","purity","pool_audit")),
            read_csv(args.captures,("date","asset","pool","complete","finished_at")),
            read_csv(args.controls,("asset","feature","date","value","available_at","source")),
            read_csv(args.prices,("asset","date","open","close","volume","turnover","available_at")),
            read_csv(args.calendar,("market","date","open_at","close_at")),manifest,label_audit)
    except (ValueError,KeyError,TypeError,OverflowError) as exc:
        # Do not persist potentially identifying source metadata or raw text in error reports.
        audit={"schema_version":2,"dataset_type":manifest.get("dataset_type","unavailable"),
               "as_of":stamp(manifest["as_of"]).isoformat(),"controls":list(controls_config(cfg)),
               "horizon":cfg.get("label_horizon",20),"loss_threshold":cfg.get("label_loss_threshold",.1),
               "status":"blocked","blockers":[f"validation_failed:{type(exc).__name__}"],
               "passing_rows":0,"passing_labels":{},"provider_attestations_independently_verified":False}
        write_result(args.out,cfg,[],audit)
        print(f"Validation blocked: {exc}")
        return 2
    # Only validated digests/source labels, not full potentially personal source records.
    audit["input_sha256"]={k:sha(p) for k,p in paths.items()}
    audit["config_sha256"]=sha(args.config)
    audit["manifest_sha256"]=sha(args.manifest)
    write_result(args.out,cfg,rows,audit)
    print(json.dumps({"status":audit["status"],"passing_rows":audit["passing_rows"],
                      "blockers":audit["blockers"]},ensure_ascii=False))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
