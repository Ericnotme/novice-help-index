"""Research-only extreme-emotion shadow states; never an order or trade signal.

Replays a full immutable evaluator run. Missing or unverified CI/confirmation
suppresses alerts; no inference from future outcome labels or probabilities.
External source attestations are contracts, not independent proof.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict, deque
from datetime import date, datetime, timedelta
from pathlib import Path

PREDICTION_REQUIRED = {"market", "asset", "date", "trade_date", "decision_at",
    "earliest_trade_at", "fit_cutoff", "train_latest_label_due_at", "purity",
    "residual", "score_percentile", "dataset_type"}
INDEX_REQUIRED = {"market", "asset", "date", "purity", "classifier_version",
    "fomo_share", "panic_share", "mixed_share"}
CALENDAR_REQUIRED = {"market", "date", "open_at", "close_at"}
CI_REQUIRED = {"market", "asset", "date", "fit_cutoff", "residual_lower_95",
    "residual_upper_95", "method", "validation_ref", "validated_at",
    "available_at", "validated", "dataset_type"}
CONFIRM_REQUIRED = {"market", "asset", "date", "kind", "direction",
    "observation_at", "available_at", "source", "evidence_ref", "rule",
    "independent_verified", "dataset_type"}
OUTPUT = ["market", "asset", "date", "trade_date", "decision_at", "dataset_type",
    "state", "reason", "research_alert", "shadow_state", "score_percentile",
    "residual", "residual_lower_95", "fomo_share", "panic_share", "mixed_share",
    "fomo_q90", "panic_q90", "history_n", "direction", "streak",
    "confirmation_kind", "last_alert_trade_date"]

SCORE = 95
DIRECTION_WINDOW = 252
MIN_HISTORY = 90
COOLDOWN = 20
CONFIRM_KINDS = {"price", "funding", "settled_reversal"}


def day(value):
    d = date.fromisoformat(str(value))
    if d.isoformat() != str(value):
        raise ValueError("Expected ISO date")
    return d


def stamp(value):
    d = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if d.tzinfo is None or d.utcoffset() is None:
        raise ValueError("Timestamp needs timezone")
    return d


def finite(value, lower=None, upper=None):
    try:
        f = float(value)
        if not math.isfinite(f) or (lower is not None and f < lower) or (upper is not None and f > upper):
            return None
        return f
    except (TypeError, ValueError):
        return None


def verified(v):
    return v is True or str(v).strip().lower() in {"true", "1"}


def key(row):
    market, asset = str(row["market"]).strip(), str(row["asset"]).strip()
    if not market or not asset:
        raise ValueError("Missing market or asset")
    return market, asset, day(row["date"])


def unique(rows):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError("Duplicate asset/decision row")
        out[k] = row
    return out


def q90(values):
    ordered = sorted(values)
    return ordered[math.ceil(0.9 * len(ordered)) - 1]


def make_sessions(calendar):
    groups = defaultdict(dict)
    for row in calendar:
        market, dt = str(row["market"]).strip(), day(row["date"])
        start, end = stamp(row["open_at"]), stamp(row["close_at"])
        if not start < end or dt in groups[market] or not market:
            raise ValueError("Invalid or duplicate market calendar session")
        groups[market][dt] = start
    return {m:{dt:(i, groups[m][dt]) for i,dt in enumerate(sorted(groups[m]))}
            for m in groups}


def check_ci(row, pred, decision, fit, residual):
    """Explicit external, model-bound, as-of validation is necessary, not proof."""
    if row is None:
        return None, "missing_residual_ci"
    try:
        lower = finite(row["residual_lower_95"])
        upper = finite(row["residual_upper_95"])
        if lower is None or upper is None or not lower <= residual <= upper:
            return None, "invalid_residual_ci"
        if (row["dataset_type"] != pred["dataset_type"] or not verified(row["validated"]) or
                not str(row["method"]).strip() or not str(row["validation_ref"]).strip() or
                stamp(row["fit_cutoff"]) != fit or
                stamp(row["validated_at"]) > decision or
                not fit <= stamp(row["available_at"]) <= decision):
            return None, "unverified_or_future_residual_ci"
        return lower, None
    except (KeyError, TypeError, ValueError):
        return None, "invalid_residual_ci"


def check_confirmation(row, decision, direction, dataset_type):
    if row is None:
        return None, "missing_independent_confirmation"
    try:
        obs, avail = stamp(row["observation_at"]), stamp(row["available_at"])
        if (row["dataset_type"] != dataset_type or not verified(row["independent_verified"]) or row["kind"] not in CONFIRM_KINDS
                or row["direction"] != direction or
                not decision - timedelta(days=3) <= obs <= avail <= decision
                or any(not str(row[k]).strip() for k in ("source", "evidence_ref", "rule"))):
            return None, "unverified_stale_future_or_opposite_confirmation"
        return row["kind"], None
    except (KeyError, TypeError, ValueError):
        return None, "invalid_independent_confirmation"


def classify_alerts(predictions, aggregates, calendar, intervals=(), confirmations=(),
                    *, dataset_type, trusted_inputs=False, classifier_version=None):
    """One row per evaluator prediction; gaps in market-session ranks reset persistence.

    `trusted_inputs` is a caller attestation; CLI derives it from frozen hashes
    and evaluator audit. A research alert still requires separately validated
    external CI and independent contemporaneous evidence. Synthetic rows can
    demonstrate the shadow state but can never emit a real research alert.
    """
    if dataset_type not in {"real", "synthetic"}:
        raise ValueError("Explicit real or synthetic dataset_type required")
    predictions, index = unique(predictions), unique(aggregates)
    ci, confirm = unique(intervals), unique(confirmations)
    sessions = make_sessions(calendar)
    ordered = []
    seen = set()
    for (market, asset, dt), p in predictions.items():
        if p["dataset_type"] != dataset_type:
            raise ValueError("Dataset type mismatch")
        entry = day(p["trade_date"])
        session = sessions.get(market, {}).get(entry)
        if (market, asset, entry) in seen or session is None:
            raise ValueError("Duplicate trade date or missing market session")
        seen.add((market, asset, entry))
        rank, opening = session
        if stamp(p["earliest_trade_at"]) != opening:
            raise ValueError("Prediction opening does not equal calendar opening")
        ordered.append((market, asset, rank, dt, p))
    ordered.sort()
    history = defaultdict(deque)
    prev = {}
    last_alert = {}
    out = []
    for market, asset, rank, dt, p in ordered:
        group = market, asset
        k = market, asset, dt
        decision, fit = stamp(p["decision_at"]), stamp(p["fit_cutoff"])
        due = stamp(p["train_latest_label_due_at"])
        if not due < fit <= decision < stamp(p["earliest_trade_at"]) or decision.date() != dt:
            raise ValueError("Prediction breaks point-in-time chronology")
        last = prev.get(group)
        if last and not last[1] < dt:
            raise ValueError("Non-increasing decision dates for successive trades")
        old = history[group]
        while old and old[0][0] < rank-DIRECTION_WINDOW:
            old.popleft()
        past_f = [r[1] for r in old]
        past_p = [r[2] for r in old]
        fq = q90(past_f) if len(old) >= MIN_HISTORY else None
        pq = q90(past_p) if len(old) >= MIN_HISTORY else None
        row = index.get(k)
        score, residual = finite(p["score_percentile"], 0, 100), finite(p["residual"])
        f = finite(row.get("fomo_share"), 0, 1) if row else None
        pn = finite(row.get("panic_share"), 0, 1) if row else None
        mix = finite(row.get("mixed_share"), 0, 1) if row else None
        purity = finite(p["purity"], 0, 1)
        index_purity = finite(row.get("purity"), 0, 1) if row else None
        aggregate_valid = (row is not None and classifier_version is not None and
            row.get("classifier_version") == classifier_version and
            purity is not None and index_purity is not None and abs(purity-index_purity) < 1e-10 and
            f is not None and pn is not None and mix is not None and f+pn+mix <= 1+1e-10)
        direction = "undetermined"
        if aggregate_valid and fq is not None and pq is not None:
            # Strictly positive exceedance prevents all-zero history/current from qualifying.
            high_f, high_p = f > fq, pn > pq
            if high_f and not high_p and f > max(pn, mix):
                direction = "fomo"
            elif high_p and not high_f and pn > max(f, mix):
                direction = "panic"
            elif high_f or high_p or mix > 0:
                direction = "mixed_or_ambiguous"
            else:
                direction = "neutral"
        lower = None
        streak = 0
        ckind = None
        if not trusted_inputs:
            state, reason = "descriptive_only", "unbound_or_blocked_source"
        elif not aggregate_valid or score is None or residual is None:
            state, reason = "descriptive_only", "missing_or_invalid_score_or_direction"
        elif score < SCORE:
            state, reason = "normal", "score_below_95"
        else:
            lower, ci_reason = check_ci(ci.get(k), p, decision, fit, residual)
            if ci_reason or lower <= 0:
                state, reason = "descriptive_only", ci_reason or "residual_ci_lower_not_positive"
            else:
                streak = (last[2]+1 if last and last[0]+1 == rank else 1)
                if streak < 2:
                    state, reason = "anomaly_watch", "needs_two_contiguous_valid_decision_days"
                elif fq is None or pq is None:
                    state, reason = "anomaly_watch", "insufficient_prior_direction_history"
                elif direction not in {"fomo", "panic"}:
                    state, reason = "anomaly_watch", "no_unambiguous_extreme_direction"
                elif last and last[3] in {"fomo","panic"} and last[3] != direction:
                    state, reason = "anomaly_watch", "direction_reversal"
                else:
                    ckind, error = check_confirmation(confirm.get(k), decision, direction, dataset_type)
                    if error:
                        state, reason = "anomaly_watch", error
                    elif group in last_alert and rank-last_alert[group][0] <= COOLDOWN:
                        state, reason = "cooldown", "within_20_market_sessions"
                    else:
                        state, reason = "research_extreme_"+direction, "all_shadow_rules_passed"
                        last_alert[group] = rank, p["trade_date"]
        if aggregate_valid and trusted_inputs:
            old.append((rank, f, pn))
        prev[group] = (rank, dt, streak, direction)
        alert = dataset_type == "real" and state.startswith("research_extreme_")
        out.append(dict(market=market, asset=asset, date=p["date"], trade_date=p["trade_date"],
            decision_at=p["decision_at"], dataset_type=dataset_type,
            state=state if dataset_type=="real" else "synthetic_demo",
            reason=reason, research_alert=int(alert), shadow_state=state, score_percentile=score,
            residual=residual, residual_lower_95=lower, fomo_share=f, panic_share=pn, mixed_share=mix,
            fomo_q90=fq, panic_q90=pq, history_n=len(past_f), direction=direction, streak=streak,
            confirmation_kind=ckind, last_alert_trade_date=last_alert.get(group,(None,None))[1]))
    return out


def read_csv(path, columns):
    if path is None:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames is None or not columns <= set(r.fieldnames):
            raise ValueError("Missing required CSV columns")
        rows = list(r)
        if any(None in row for row in rows):
            raise ValueError("Oversized CSV row")
        return rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def trusted_run(audit, evaluation, args, dataset_type):
    source_hash = audit.get("input_sha256", {})
    valid = (audit.get("dataset_type") == dataset_type and audit.get("status") == "prepared" and not audit.get("blockers") and
        not evaluation.get("source_blockers") and evaluation.get("dataset_type") == dataset_type and
        evaluation.get("input_audit_sha256") == sha(args.audit) and
        evaluation.get("input_panel_sha256") == audit.get("panel_sha256") and
        source_hash.get("index") == sha(args.index) and
        source_hash.get("calendar") == sha(args.calendar) and
        evaluation.get("predictions_sha256") == sha(args.predictions))
    if dataset_type == "real":
        valid = valid and bool(evaluation.get("gates",{}).get("default_config")) and bool(evaluation.get("gates",{}).get("formal_cn_controls"))
    return valid


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions","evaluation","index","audit","calendar","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--residual-ci",type=Path)
    p.add_argument("--confirmations",type=Path)
    args = p.parse_args(argv)
    if args.out.exists():
        p.error("Output already exists; use new immutable run file")
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    kind = evaluation.get("dataset_type")
    predictions = read_csv(args.predictions,PREDICTION_REQUIRED)
    if len(predictions) != evaluation.get("prediction_n"):
        raise ValueError("Prediction row count mismatches evaluation report")
    rows = classify_alerts(predictions, read_csv(args.index,INDEX_REQUIRED),
        read_csv(args.calendar,CALENDAR_REQUIRED), read_csv(args.residual_ci,CI_REQUIRED),
        read_csv(args.confirmations,CONFIRM_REQUIRED), dataset_type=kind,
        trusted_inputs=trusted_run(audit,evaluation,args,kind),
        classifier_version=audit.get("classifier_version"))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=OUTPUT)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({"dataset_type":kind,"rows":len(rows),
        "research_alert_count":sum(r["research_alert"] for r in rows),
        "note":"Research only; external CI and confirmations need independently verified provenance."}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
