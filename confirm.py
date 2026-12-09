"""As-of research flags for a recent attention spike, price/volume and crowding."""

import argparse
import bisect
import csv
import math
from collections import defaultdict
from datetime import date
from pathlib import Path
from statistics import median

KINDS = {"cn_etf_premium", "perpetual_funding_8h"}
FIELDS = [
    "date", "asset", "market", "signal_state", "recent_spike_date", "price_asof",
    "price_state", "break_20d_low", "high_volume_stall", "volume_ratio",
    "friction_kind", "friction_asof", "friction_state", "friction_value",
    "friction_prior_p95", "assessment",
]


def records(path, cols):
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        missing = set(cols) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        for row in reader:
            if any(not (row[c] or "").strip() for c in cols):
                raise ValueError(f"{path}:{reader.line_num}: empty required field")
            yield row


def finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Expected a finite number, got {value!r}")
    return number


def unique(mapping, key, value):
    if key in mapping:
        raise ValueError(f"Duplicate observation: {key}")
    mapping[key] = value


def load_quotes(path):
    histories = defaultdict(dict)
    for row in records(path, ["date", "asset", "close", "volume"]):
        day = date.fromisoformat(row["date"])
        close, volume = finite(row["close"]), finite(row["volume"])
        if close <= 0 or volume < 0:
            raise ValueError(f"Invalid close/volume: {row['asset']} {day}")
        unique(histories[row["asset"]], day, (close, volume))
    # Synthetic zero-volume suspension rows cannot confirm a price break.
    return {asset: ([d for d, _ in pairs], [q for _, q in pairs])
            for asset, rows in histories.items()
            if (pairs := sorted((d, q) for d, q in rows.items() if q[1] > 0))}


def price_check(history, day):
    result = {"price_state": "insufficient_history"}
    if history is None:
        return result
    days, observations = history
    ix = bisect.bisect_left(days, day) - 1
    if ix < 0:
        return result
    result["price_asof"] = days[ix].isoformat()
    if (day - days[ix]).days > 7:
        return dict(result, price_state="stale")
    if ix < 20:
        return result
    close, volume = observations[ix]
    prior = observations[ix - 20:ix]
    ratio = volume / median(v for _, v in prior)
    broke_low = close < min(p for p, _ in prior)
    stalled = abs(close / prior[-1][0] - 1) <= 0.005 and ratio >= 1.5
    return dict(result, price_state="confirmed" if broke_low or stalled else "neutral",
                break_20d_low=int(broke_low), high_volume_stall=int(stalled),
                volume_ratio=round(ratio, 6))


def load_friction(path):
    data = defaultdict(dict)
    if path:
        for row in records(path, ["asset", "kind", "date", "available_date", "value"]):
            kind = row["kind"]
            if kind not in KINDS:
                raise ValueError(f"Unsupported friction kind: {kind}")
            observed = date.fromisoformat(row["date"])
            known = date.fromisoformat(row["available_date"])
            if known < observed:
                raise ValueError(f"{row['asset']} {observed}: publication predates observation")
            unique(data[(row["asset"], kind)], observed, (known, finite(row["value"])))
    return {key: sorted((obs, known, val) for obs, (known, val) in rows.items())
            for key, rows in data.items()}


def load_scopes(path):
    scopes = {}
    if path:
        for row in records(path, ["asset", "kind"]):
            if row["kind"] not in KINDS:
                raise ValueError(f"Unsupported friction kind: {row['kind']}")
            unique(scopes, row["asset"], row["kind"])
    return scopes


def friction_check(day, asset, series, scopes, has_feed):
    kind = scopes.get(asset)
    result = {"friction_kind": kind or "", "friction_state": "no_feed"}
    if not has_feed:
        return result
    if not kind:
        return dict(result, friction_state="unverified_scope")
    # Use a single daily observation per instrument. Disallow values published
    # later on the cut-off date (the input has no time-of-day precision).
    known = [(obs, val) for obs, available, val in series.get((asset, kind), [])
             if available < day]
    if not known:
        return dict(result, friction_state="no_asof_observation")
    obs, value = known[-1]
    result.update(friction_asof=obs.isoformat(), friction_value=value)
    if (day - obs).days > 7:
        return dict(result, friction_state="stale")
    prior = sorted(x for d, x in known[:-1] if (obs - d).days <= 90)
    if len(prior) < 20:
        return dict(result, friction_state="insufficient_history")
    threshold = prior[math.ceil(.95 * len(prior)) - 1]
    return dict(result, friction_prior_p95=threshold,
                friction_state="high" if value > max(threshold, 0) else "neutral")


def run(index, prices, out, friction=None, instruments=None):
    prices_by_asset = load_quotes(prices)
    observed_friction = load_friction(friction)
    scopes = load_scopes(instruments)
    signals = {}
    for row in records(index, ["date", "asset", "market", "signal_state"]):
        day, asset = date.fromisoformat(row["date"]), row["asset"]
        unique(signals, (day, asset), row)
    output = []
    last_spike = {}
    for (day, asset), data in sorted(signals.items()):
        state = data["signal_state"]
        if state == "spike":
            last_spike[asset] = day
        recent = last_spike.get(asset)
        if recent and (day - recent).days > 5:
            recent = None
        px = price_check(prices_by_asset.get(asset), day)
        fr = friction_check(day, asset, observed_friction, scopes, bool(friction))
        assessment = "no_observed_spike"
        if recent:
            quote_day = px.get("price_asof")
            if quote_day and date.fromisoformat(quote_day) <= recent:
                assessment = "await_post_spike_quote"
            else:
                assessment = {"confirmed": "spike_and_price", "neutral": "spike_only"}.get(
                    px["price_state"], "price_unknown")
            if assessment == "spike_and_price" and fr["friction_state"] == "high":
                assessment = "spike_price_and_friction"
        elif state not in {"quiet", "elevated"}:
            assessment = "signal_unknown"
        output.append(dict(date=day.isoformat(), asset=asset, market=data["market"],
                           signal_state=state, recent_spike_date=recent.isoformat() if recent else "",
                           assessment=assessment, **px, **fr))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ["index", "prices", "out", "friction", "instruments"]:
        parser.add_argument("--" + k, required=k in {"index", "prices", "out"})
    run(**vars(parser.parse_args()))
