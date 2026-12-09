"""Generate fabricated social observations and prices for an offline integration test."""

import argparse
import csv
import json
import math
from datetime import date, timedelta
from pathlib import Path

CONFIG = Path(__file__).resolve().parent / "config" / "demo.json"
START = date(2025, 1, 1)
DAYS = 228
# Each event gets a different subsequent price path to exercise both outcome signs.
EPISODES = {"DEMO_A": (49, -0.004), "DEMO_B": (111, 0.003), "DEMO_C": (173, -0.0015)}

HELP = (
    "股票怎么开户？", "周六为什么不能交易？", "卖出后几天到账？",
    "在哪里能买纳指ETF？", "怎么买黄金？", "基金最低买多少钱？",
    "新手怎么买基金？", "股票在哪儿开户？", "基金用哪个软件买？",
    "周末能买股票吗？", "怎么开股票账户？", "指数基金在哪里买？",
)
DISCUSSION = (
    "今日基金净值记录", "今天记录指数收盘价", "今天大盘震荡",
    "黄金今天收盘了", "基金今天小涨", "股票持仓记录",
    "指数收盘回落", "大盘午后回升", "今日股票成交平稳",
    "基金定投记录", "指数小幅上涨", "大盘今日收红",
)
POST_FIELDS = ("post_id", "date", "pool", "asset", "text", "author_key", "available_date")
COVERAGE_FIELDS = ("date", "pool", "asset", "complete")
PRICE_FIELDS = ("date", "asset", "open", "close", "volume")


def csv_output(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def observations(days, pools, assets):
    posts, coverage = [], []
    for offset, day in enumerate(days):
        for asset_no, asset in enumerate(assets):
            for pool_no, pool in enumerate(pools):
                # One documented capture failure. No observations from that cell.
                complete = not (offset == 34 and asset == "DEMO_F" and pool_no == 1)
                coverage.append((day, pool, asset, int(complete)))
                if not complete:
                    continue
                help_count = 1 + int((offset + asset_no + pool_no) % 5 == 0)
                if asset in EPISODES:
                    beginning, _ = EPISODES[asset]
                    if beginning <= offset < beginning + 5:
                        help_count = 8
                for row in range(10):
                    messages = HELP if row < help_count else DISCUSSION
                    ix = (offset + 3 * pool_no + 2 * asset_no + row) % len(messages)
                    key = f"fiction-{offset}-{asset_no}-{pool_no}-{row}"
                    posts.append((key, day, pool, asset, messages[ix], key, day))
                if offset % 14 == 0:
                    key = f"fiction-promo-{offset}-{asset_no}-{pool_no}"
                    posts.append((key, day, pool, asset, "加我微信领开户返佣", key, day))
    return posts, coverage


def price_rows(days, assets):
    sessions = [day for day in days if day.weekday() < 5]
    rows = []
    for asset_no, asset in enumerate(assets):
        close = 40.0 + 1.5 * asset_no
        extra_daily_move = {}
        if asset in EPISODES:
            onset, move = EPISODES[asset]
            later_sessions = [d for d in sessions if d > START + timedelta(days=onset + 2)]
            extra_daily_move = dict.fromkeys(later_sessions[:16], move)
        for t, day in enumerate(sessions):
            opening = close * (1 + 0.00045 * math.cos(t * 0.37))
            market_move = 0.0002 + 0.0025 * math.sin(t * 0.17)
            idiosyncratic = 0.0006 * math.sin(t * 0.79 + asset_no)
            close = opening * (1 + market_move + idiosyncratic + extra_daily_move.get(day, 0))
            volume = round(480000 * (1 + 0.13 * math.cos(t * 0.23) + 0.008 * asset_no))
            if asset == "DEMO_A" and day == START + timedelta(days=EPISODES[asset][0] + 1):
                # A synthetic flat, high-volume session after the first spike.
                close = opening
                volume *= 2
            rows.append((day, asset, f"{opening:.6f}", f"{close:.6f}", volume))
    return sorted(rows)


def generate(out):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    days = [START + timedelta(days=n) for n in range(DAYS)]
    assets = list(config["assets"])
    posts, coverage = observations(days, list(config["pools"]), assets)
    prices = price_rows(days, assets)
    out.mkdir(parents=True, exist_ok=True)
    csv_output(out / "posts.csv", POST_FIELDS, posts)
    csv_output(out / "coverage.csv", COVERAGE_FIELDS, coverage)
    csv_output(out / "prices.csv", PRICE_FIELDS, prices)
    sessions = [day for day in days if day.weekday() < 5]
    csv_output(out / "calendar.csv", ("market", "date"),
               ((market, d) for market in sorted(set(config["assets"].values())) for d in sessions))
    # Only A represents a fictional onshore ETF; a missing instrument must not
    # inherit A's premium from the shared market.
    csv_output(out / "instruments.csv", ("asset", "kind"), [("DEMO_A", "cn_etf_premium")])
    premium = []
    onset, _ = EPISODES["DEMO_A"]
    for t, day in enumerate(sessions):
        age = (day - START).days - onset
        value = 0.020 + 0.002 * (age + 2) if -2 <= age <= 5 else 0.002 + 0.0007 * math.sin(t * 0.31)
        premium.append(("DEMO_A", "cn_etf_premium", day, day, f"{value:.6f}"))
    csv_output(out / "friction.csv", ("asset", "kind", "date", "available_date", "value"), premium)
    metadata = {
        "data_kind": "synthetic_demo",
        "description": "本目录所有资产、帖子、价格及热度变化均由代码生成，仅供验证流程。"
                       "生成器预设了三次求助突增与两种方向的后续价格变化。",
        "calendar": "虚构市场，每周一至周五为交易日，不使用真实节假日历。",
        "dates": [days[0].isoformat(), days[-1].isoformat()],
        "rows": {"posts": len(posts), "coverage": len(coverage), "prices": len(prices),
                 "friction": len(premium), "calendar": len(sessions)},
    }
    (out / "demo_provenance.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Generated SYNTHETIC DEMO in {out} ({len(posts):,} posts, {len(prices):,} quotes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Directory for generated synthetic CSV files")
    generate(parser.parse_args().out)
