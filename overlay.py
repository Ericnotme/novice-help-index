"""Single-asset risk rule and its two buy-and-hold comparisons."""

import argparse
import csv
import json
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from confirm import finite, records

REDUCED_WEIGHT = 0.75
HOLD_SESSIONS = 20
TRIGGER = "spike_price_and_friction"


@dataclass
class Account:
    shares: float = 0.0
    cash: float = 1.0
    fees: float = 0.0

    def nav(self, price):
        return self.cash + self.shares * price

    def rebalance(self, price, weight, cost):
        """Set a fraction of post-fee wealth at the opening price."""
        current_value = self.shares * price
        gap = weight * self.nav(price) - current_value
        direction = 1 if gap >= 0 else -1
        traded = gap / (1 + direction * weight * cost)
        fee = abs(traded) * cost
        self.shares += traded / price
        self.cash -= traded + fee
        self.fees += fee
        return abs(traded), fee


def observations(path, asset, benchmark, declared_market):
    history, markets = {}, {}
    required = ["date", "asset", "market", "assessment"]
    for row in records(path, required):
        name = row["asset"]
        if name not in (asset, benchmark):
            continue
        if markets.setdefault(name, row["market"]) != row["market"]:
            raise ValueError(f"Changing market for {name}")
        if name != asset:
            continue
        day = date.fromisoformat(row["date"])
        if day in history:
            raise ValueError(f"Duplicate confirmation for {asset} on {day}")
        spike = None
        if row["assessment"] == TRIGGER:
            spike = date.fromisoformat(row["recent_spike_date"])
            quote = date.fromisoformat(row["price_asof"])
            friction = date.fromisoformat(row["friction_asof"])
            if not (spike < quote < day and friction < day):
                raise ValueError(f"Invalid confirmation timestamps for {asset} on {day}")
        history[day] = row["assessment"], spike
    if not history:
        raise ValueError(f"No confirmation rows for {asset}")
    observed_market = markets.get(benchmark)
    if observed_market and declared_market and observed_market != declared_market:
        raise ValueError(f"--benchmark-market disagrees with {benchmark} confirmation rows")
    if markets[asset] != (observed_market or declared_market):
        raise ValueError("Provide a benchmark from the same market; if absent from confirmations, "
                         "pass its documented market with --benchmark-market")
    return history, markets[asset]


def price_panel(path, asset, benchmark, start):
    prices = {asset: {}, benchmark: {}}
    for row in records(path, ["date", "asset", "open", "close", "volume"]):
        name = row["asset"]
        day = date.fromisoformat(row["date"])
        if name not in prices or day < start:
            continue
        opening, close, volume = (finite(row[key]) for key in ["open", "close", "volume"])
        if min(opening, close, volume) <= 0:
            raise ValueError(f"Untradable or missing quote: {name} {day}")
        if day in prices[name]:
            raise ValueError(f"Duplicate price: {name} {day}")
        prices[name][day] = opening, close
    if not prices[asset] or prices[asset].keys() != prices[benchmark].keys():
        raise ValueError("Need complete identical session calendars for asset and benchmark")
    return prices


def max_drawdown(navs):
    peak, worst = 1.0, 0.0
    for value in navs:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst


def simulate(history, prices, asset, benchmark, start, cost_bps):
    sessions = sorted(prices[asset])
    # Every observation day can affect the next open, including weekends. A
    # vanished input row is different from an outage explicitly recorded by the index.
    for offset in range((sessions[-1] - start).days):
        day = start + timedelta(days=offset)
        if day not in history:
            raise ValueError(f"Missing confirmation date: {day}; record the coverage state")
    by_open = defaultdict(list)
    for day, (state, spike) in sorted(history.items()):
        if start <= day < sessions[-1] and state == TRIGGER and spike >= start:
            by_open[bisect_right(sessions, day)].append((day, spike))
    overlay, holding, broad = Account(), Account(), Account()
    cost = cost_bps / 10000
    reenter, used = None, set()
    previous_close = None
    trades, rows = 0, []
    unknown_count = sum(
        start <= day < sessions[-1] and state in {"signal_unknown", "price_unknown"}
        for day, (state, _) in history.items()
    )
    for ix, day in enumerate(sessions):
        opening, close = prices[asset][day]
        b_open, b_close = prices[benchmark][day]
        overnight = opening / previous_close - 1 if previous_close else 0.0
        before_cash = overlay.cash
        action, trade, fee = "hold", 0.0, 0.0
        triggered = next(((d, s) for d, s in by_open[ix] if s not in used), None)
        used.update(spike for _, spike in by_open[ix])
        source_day = source_spike = ""
        if ix == 0:
            holding.rebalance(opening, 1.0, cost)
            broad.rebalance(b_open, 1.0, cost)
        if ix == reenter:
            action, reenter = "restore", None
            trade, fee = overlay.rebalance(opening, 1.0, cost)
        elif triggered and reenter is None:
            action, reenter = "reduce", ix + HOLD_SESSIONS
            trade, fee = overlay.rebalance(opening, REDUCED_WEIGHT, cost)
            source_day, source_spike = [d.isoformat() for d in triggered]
            trades += 1
        elif ix == 0:
            action = "initial_buy"
            trade, fee = overlay.rebalance(opening, 1.0, cost)
        intraday = close / opening - 1
        # Dollar opportunity per leg, measured on cash actually out of the asset.
        # The legs sum arithmetic dollar changes; this is distinct from NAV attribution.
        cash_start = max(0, before_cash) if previous_close else 0.0
        cash_open = max(0, overlay.cash)
        missed = cash_start * max(0, overnight) + cash_open * max(0, intraday)
        avoided = cash_start * max(0, -overnight) + cash_open * max(0, -intraday)
        nav = overlay.nav(close)
        rows.append(dict(
            date=day.isoformat(), action=action, confirmation_date=source_day,
            recent_spike_date=source_spike, traded_notional=trade, fee=fee,
            close_weight=overlay.shares * close / nav, cash=overlay.cash, nav=nav,
            asset_hold_nav=holding.nav(close), broad_hold_nav=broad.nav(b_close),
            missed_up_moves=missed, avoided_down_moves=avoided,
        ))
        previous_close = close
    last = rows[-1]
    summary = dict(
        dates=[rows[0]["date"], last["date"]], sessions=len(rows), asset=asset,
        benchmark=benchmark, cost_bps_per_side=cost_bps, reduced_weight=REDUCED_WEIGHT,
        held_sessions=HOLD_SESSIONS, reductions=trades, still_reduced_at_end=reenter is not None,
        unknown_signal_or_price_days=unknown_count, cost_in_initial_wealth=overlay.fees,
        asset_hold_cost=holding.fees, broad_hold_cost=broad.fees,
        excess_vs_asset=last["nav"]-last["asset_hold_nav"],
        excess_vs_broad=last["nav"]-last["broad_hold_nav"],
        missed_up_moves=sum(row["missed_up_moves"] for row in rows),
        avoided_down_moves=sum(row["avoided_down_moves"] for row in rows),
        evidence_status="scenario_only; no independently verified OOS or quadrant",
    )
    for column in ("nav", "asset_hold_nav", "broad_hold_nav"):
        summary[column] = dict(
            total_return=last[column]-1, max_drawdown=max_drawdown(r[column] for r in rows),
        )
    return rows, summary


def run(confirmation, prices, out, asset, benchmark, test_start, cost_bps=10,
        benchmark_market=None):
    if asset == benchmark:
        raise ValueError("Asset and broad benchmark must be distinct")
    if not math.isfinite(cost_bps) or not 0 <= cost_bps < 10000:
        raise ValueError("Cost must be finite in [0,10000) basis points")
    start = date.fromisoformat(test_start)
    history, market = observations(confirmation, asset, benchmark, benchmark_market)
    panel = price_panel(prices, asset, benchmark, start)
    rows, summary = simulate(history, panel, asset, benchmark, start, cost_bps)
    provenance_path = Path(prices).parent / "demo_provenance.json"
    data_kind = "unverified_input"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance.get("data_kind") == "synthetic_demo":
            data_kind = "synthetic_demo"
    summary.update(market=market, declared_test_start=start.isoformat(), input_kind=data_kind)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "overlay_daily.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "overlay_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["confirmation", "prices", "out", "asset", "benchmark", "test-start"]:
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--benchmark-market", help="market of external benchmark, if outside index")
    parser.add_argument("--cost-bps", type=float, default=10)
    run(**vars(parser.parse_args()))
