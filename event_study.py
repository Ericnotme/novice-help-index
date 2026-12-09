"""Pair point-in-time novice-help spikes with quiet peers. Uses only Python's standard library."""
import argparse
import csv
import json
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import fmean, median

HORIZON = 20
MOMENTUM_LIMIT = 0.05
TURNOVER_LIMIT = math.log(2)
VOLUME_LIMIT = math.log(1.5)
FEATURES = ("prior_return20", "mean_turnover20", "volume_ratio5_15")
PAIR_FIELDS = ["signal_date", "market", "asset", "control", "purity", "control_purity",
               "entry_session", "exit_session", "distance",
               *FEATURES, *["control_" + key for key in FEATURES],
               "asset_return", "control_return", "difference", "status"]
EVENT_FIELDS = ["signal_date", "market", "asset", "status", "control"]


def read_rows(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        return list(reader)


def iso_day(raw):
    parsed = date.fromisoformat(raw)
    if parsed.isoformat() != raw:
        raise ValueError(f"Expected YYYY-MM-DD: {raw!r}")
    return raw


def number(raw, positive=False):
    value = float(raw)
    if not math.isfinite(value) or (value <= 0 if positive else value < 0):
        raise ValueError(f"Invalid unsigned price or volume: {raw!r}")
    return value


def prepare(index, prices, calendar):
    by_date = defaultdict(dict)
    markets = {}
    for row in index:
        day, asset, market = iso_day(row["date"]), row["asset"], row["market"]
        if not asset or not market or markets.setdefault(asset, market) != market:
            raise ValueError(f"Missing or changing market for {asset!r}")
        if asset in by_date[day]:
            raise ValueError(f"Repeated index row {day} {asset}")
        state, flag = row["signal_state"], row["spike"]
        if flag not in {"0", "1", ""} or (state == "spike") != (flag == "1") or (state == "quiet" and flag != "0"):
            raise ValueError(f"Inconsistent signal flags for {day} {asset}")
        if state in {"spike", "quiet"} and not 0 <= number(row["purity"]) <= 1:
            raise ValueError(f"Invalid purity for {day} {asset}")
        by_date[day][asset] = row

    quotes = defaultdict(dict)
    observed = defaultdict(set)
    for row in prices:
        asset = row["asset"]
        if asset not in markets:
            continue
        day = iso_day(row["date"])
        if day in quotes[asset]:
            raise ValueError(f"Repeated price row {day} {asset}")
        op = number(row["open"], True) if row["open"] else None
        close = number(row["close"], True) if row["close"] else None
        volume = number(row["volume"]) if row["volume"] else None
        if "turnover" in row:
            turnover = number(row["turnover"]) if row["turnover"] else None
        else:
            turnover = close * volume if close is not None and volume is not None else None
        quotes[asset][day] = (op, close, volume, turnover)
        observed[markets[asset]].add(day)

    if calendar is None:
        sessions = observed
    else:
        sessions = defaultdict(set)
        for row in calendar:
            market, day = row["market"], iso_day(row["date"])
            if day in sessions[market]:
                raise ValueError(f"Repeated calendar session {market} {day}")
            sessions[market].add(day)
        for market in set(markets.values()):
            if not sessions[market] or observed[market] - sessions[market]:
                raise ValueError(f"Calendar missing dates for {market}")
    return by_date, quotes, {m: sorted(sessions[m]) for m in set(markets.values())}


def features(asset_quotes, sessions, signal_day):
    # Strictly earlier dates avoid using a foreign session's as-yet-unclosed bar.
    cutoff = bisect_left(sessions, signal_day)
    if cutoff < 21:
        return None
    window = [asset_quotes.get(day) for day in sessions[cutoff - 21:cutoff]]
    if any(bar is None or bar[1] is None for bar in window):
        return None
    recent = window[1:]
    if any(b[2] is None or b[3] is None for b in recent):
        return None
    base = fmean(b[2] for b in recent[:15])
    last = fmean(b[2] for b in recent[15:])
    turnover = fmean(b[3] for b in recent)
    if min(base, last, turnover) <= 0:
        return None
    return window[-1][1] / window[0][1] - 1, turnover, last / base


def match_distance(left, right):
    gap = (abs(left[0] - right[0]) / MOMENTUM_LIMIT,
           abs(math.log(left[1] / right[1])) / TURNOVER_LIMIT,
           abs(math.log(left[2] / right[2])) / VOLUME_LIMIT)
    return math.sqrt(sum(v * v for v in gap)) if max(gap) <= 1 + 1e-12 else None


def holding_return(asset_quotes, entry, exit_day):
    if not entry:
        return None, "entry_outside_calendar"
    entry_bar = asset_quotes.get(entry)
    if entry_bar is None or entry_bar[0] is None:
        return None, "missing_entry"
    if not entry_bar[2]:
        return None, "unconfirmed_entry_volume"
    op = entry_bar[0]
    if not exit_day:
        return None, "horizon_outside_calendar"
    exit_bar = asset_quotes.get(exit_day)
    if exit_bar is None or exit_bar[1] is None:
        return None, "missing_exit"
    if not exit_bar[2]:
        return None, "unconfirmed_exit_volume"
    return exit_bar[1] / op - 1, ""


def describe(pairs):
    settled = [p for p in pairs if p["status"] == "observed"]
    diff = [p["difference"] for p in settled]
    count = len(diff)
    summary = {"matched_pairs": len(pairs), "settled_pairs": count, "censored_pairs": len(pairs) - count,
               "settled_signal_dates": len({p["signal_date"] for p in settled}),
               "mean_difference": None, "median_difference": None, "underperform_share": None,
               "mean_asset_return": None, "mean_control_return": None,
               "asset_loss_share": None, "control_loss_share": None}
    if count:
        summary.update(mean_difference=fmean(diff), median_difference=median(diff),
                       underperform_share=fmean(d < 0 for d in diff),
                       mean_asset_return=fmean(p["asset_return"] for p in settled),
                       mean_control_return=fmean(p["control_return"] for p in settled),
                       asset_loss_share=fmean(p["asset_return"] < 0 for p in settled),
                       control_loss_share=fmean(p["control_return"] < 0 for p in settled))
    return summary


def study(index, prices, calendar=None):
    by_date, quotes, trading_days = prepare(index, prices, calendar)
    pairs, events, locked_until = [], [], {}
    for day, day_rows in sorted(by_date.items()):
        feature_cache = {}
        for asset, row in sorted(day_rows.items()):
            if row["signal_state"] != "spike":
                continue
            market = row["market"]
            sessions = trading_days[market]
            entry_i = bisect_right(sessions, day)
            exit_i = entry_i + HORIZON - 1
            audit = dict(signal_date=day, market=market, asset=asset, control="")
            events.append(audit)
            if locked_until.get(asset, -1) >= entry_i:
                audit["status"] = "reserved_asset"
                continue

            def feature(symbol):
                if symbol not in feature_cache:
                    feature_cache[symbol] = features(quotes[symbol], sessions, day)
                return feature_cache[symbol]

            event_x = feature(asset)
            if event_x is None:
                audit["status"] = "insufficient_prior_history"
                continue
            eligible = [c for c, r in day_rows.items() if r["market"] == market
                        and r["signal_state"] == "quiet" and locked_until.get(c, -1) < entry_i]
            if not eligible:
                audit["status"] = "no_available_quiet_peer"
                continue
            matches = []
            for c in eligible:
                x = feature(c)
                if x is not None:
                    distance = match_distance(event_x, x)
                    if distance is not None:
                        matches.append((distance, c))
            if not matches:
                audit["status"] = "no_peer_with_history_within_calipers"
                continue
            distance, control = min(matches)
            audit.update(status="matched", control=control)
            locked_until[asset] = locked_until[control] = exit_i
            entry = sessions[entry_i] if entry_i < len(sessions) else ""
            exit_day = sessions[exit_i] if exit_i < len(sessions) else ""
            pair = dict(signal_date=day, market=market, asset=asset, control=control,
                        purity=row["purity"], control_purity=day_rows[control]["purity"],
                        entry_session=entry, exit_session=exit_day, distance=distance,
                        **dict(zip(FEATURES, event_x)),
                        **{"control_" + key: v for key, v in zip(FEATURES, feature(control))})
            # Accept and reserve the match before observing either future return.
            er, e_status = holding_return(quotes[asset], entry, exit_day)
            cr, c_status = holding_return(quotes[control], entry, exit_day)
            observed = er is not None and cr is not None
            reasons = [f"{leg}:{reason}" for leg, reason in (("asset", e_status), ("control", c_status)) if reason]
            pair.update(asset_return=er, control_return=cr, difference=er - cr if observed else None,
                        status="observed" if observed else "|".join(reasons))
            pairs.append(pair)
    summary = describe(pairs)
    summary.update(spike_rows=len(events), horizon_sessions=HORIZON, return_unit="decimal",
                   calendar_source="provided" if calendar is not None else "observed_market_date_union",
                   effect="asset minus matched quiet control, next open to 20th close",
                   unmatched_by_reason={s: sum(e["status"] == s for e in events)
                                        for s in sorted({e["status"] for e in events} - {"matched"})},
                   by_market={m: describe([p for p in pairs if p["market"] == m]) for m in sorted(trading_days)})
    return pairs, events, summary


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("index", "prices", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--calendar", type=Path, help="Full market sessions CSV with market,date")
    args = parser.parse_args()
    index = read_rows(args.index, ("date", "asset", "market", "purity", "spike", "signal_state"))
    prices = read_rows(args.prices, ("date", "asset", "open", "close", "volume"))
    calendar = read_rows(args.calendar, ("market", "date")) if args.calendar else None
    pairs, events, summary = study(index, prices, calendar)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "pairs.csv", PAIR_FIELDS, pairs)
    write_csv(args.out / "events.csv", EVENT_FIELDS, events)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("spike_rows", "matched_pairs", "settled_pairs", "mean_difference")}))


if __name__ == "__main__":
    main()
