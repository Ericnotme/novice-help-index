"""Calculate daily novice help purity from a fixed, time-stamped sampling panel."""
import argparse
import csv
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median

DAY = timedelta(days=1)
DEFAULTS = dict(min_authors=5, slope_days=3, baseline_days=28, min_baseline=14,
                z_threshold=3.0, min_jump=0.05, noise_floor=0.01)
POST_FIELDS = {"post_id", "date", "pool", "asset", "text", "author_key"}
COVER_FIELDS = {"date", "pool", "asset", "complete"}
FIELDS = ["date", "asset", "market", "purity", "spike", "signal_state", "slope",
          "baseline_median", "robust_z", "baseline_n", "novice", "eligible",
          "received", "pool_audit"]
ADS = re.compile(r"加我|加微|私聊|私信(?:我|领|发)|扫码|返佣|返现|开户链接|开户福利|跟单群|进群|领资料|开户链接|带单|引流|商务合作|广告合作")
GUIDES = re.compile(r"教程|手把手|保姆级|攻略|一文(?:读懂|看懂)|新手必看|教你|教大家|教学|开课|懒人包|新手指南|FAQ", re.I)
EXPERT = re.compile(r"套利|久期凸性|期现基差|希腊字母|做市商|统计显著|协整|波动率曲面|因子回测|风险平价|对冲比率|delta.?hedg|gamma.?squeez", re.I)
FINANCE = re.compile(r"交易|开户|券商|申购|定投|赎回|涨跌|休市|开盘|收盘|股市|股价|手续费|"
                     r"买入|卖出|持仓|仓位|净值|投资|股票|基金|指数|大盘|行情|黄金|金条|"
                     r"纳指|纳斯达克|标普|沪深|中证|上证|港股|美股|A股|比特币|以太坊|"
                     r"理财|收益率|成交量|黄金积存|ETF|QDII|BTC|ETH", re.I)
ASK = re.compile(r"怎么|怎样|如何|为什么|为啥|哪里|哪[儿个家天里]|多久|几天|几[点号]|多少|"
                 r"什么时候|啥时候|能不能|能否|可不可以|是不是|要不要|可以.*吗|"
                 r"能.*吗|需要.*吗|是什么|什么意思|啥意思|有啥区别|有何区别|吗[？?]?$|[？?]")
BASIC = re.compile(r"开户|开通账户|注册账户|入金|出金|身份证|起投|门槛|最低|最少|一手|到账|"
                   r"手续费|交易时间|开盘时间|休市|周末|周六|周日|周天|节假日|不能交易|"
                   r"怎么买|如何买|怎样买|在哪.{0,5}买|能在.{0,8}买|买.{0,7}(?:软件|平台)|"
                   r"(?:软件|平台|app).{0,4}买|申购|赎回|怎么卖|如何卖|"
                   r"(?:基金|净值|ETF|QDII|成交量|定投|T\+1).{0,4}(?:是什么|什么意思|啥意思)|"
                   r"(?:什么是|什么叫).{0,3}(?:ETF|QDII|定投|净值|基金)", re.I)
SPECULATIVE = re.compile(r"追高|抄底|能涨|会涨|会跌|涨到|跌到|涨多少|跌多少|会不会涨|会不会跌|现在.*(?:该买|该卖|能买吗|能不能买|值得买吗)|目标价|买点")
ELIGIBLE = {"novice", "ordinary", "ambiguous"}


def normalized(text):
    return re.sub(r"[^\w\u4e00-\u9fff]", "", unicodedata.normalize("NFKC", text).casefold())


def classify(text, asset=""):
    """Label the content of a post, never the identity or experience of its author."""
    text = unicodedata.normalize("NFKC", text.strip())
    if ADS.search(text):
        return "promotion"
    if GUIDES.search(text):
        return "tutorial"
    if EXPERT.search(text):
        return "professional"
    ticker = asset and re.search(r"(?<![A-Za-z0-9_])" + re.escape(asset) + r"(?![A-Za-z0-9_])", text, re.I)
    finance = FINANCE.search(text) or ticker
    if not finance:
        return "off_topic"
    if ASK.search(text):
        return "novice" if BASIC.search(text) and not SPECULATIVE.search(text) else "ambiguous"
    return "ordinary"


class Copies:
    """Same-day, same-asset copies across pools. Short generic questions can recur."""
    def __init__(self):
        self.exact = set()
        self.documents = []
        self.by_gram = defaultdict(set)

    def repeated(self, text):
        key = normalized(text)
        if len(key) <= 12:
            return False
        if key in self.exact:
            return True
        self.exact.add(key)
        if len(key) < 24:
            return False
        grams = {key[i:i+4] for i in range(len(key)-3)}
        # Overlap is a necessary condition for the Jaccard similarity threshold.
        overlaps = Counter(doc for gram in grams for doc in self.by_gram.get(gram, ()))
        for doc, common in overlaps.items():
            union_size = len(grams) + self.documents[doc] - common
            if common >= 0.88 * union_size:
                return True
        index = len(self.documents)
        self.documents.append(len(grams))
        for gram in grams:
            self.by_gram[gram].add(index)
        return False


def iso(value):
    result = date.fromisoformat(value)
    if result.isoformat() != value:
        raise ValueError(f"Expected YYYY-MM-DD, got {value!r}")
    return result


def options(config):
    weights = config["pools"]
    assets = config["assets"]
    if not weights or not assets:
        raise ValueError("Define at least one pool and asset")
    if any(not math.isfinite(w) or w <= 0 for w in weights.values()) or not math.isclose(sum(weights.values()), 1.0):
        raise ValueError("Pool weights must be positive, finite, and sum to one")
    settings = {k: config.get(k, v) for k, v in DEFAULTS.items()}
    for key in ("min_authors", "slope_days", "baseline_days", "min_baseline"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 2 <= settings["min_baseline"] <= settings["baseline_days"]:
        raise ValueError("Require 2 <= min_baseline <= baseline_days")
    for key in ("z_threshold", "min_jump", "noise_floor"):
        if not math.isfinite(settings[key]) or settings[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    return weights, assets, settings


def read_csv(path, fields):
    with open(path, newline="", encoding="utf-8-sig") as src:
        rows = csv.DictReader(src)
        missing = fields.difference(rows.fieldnames or ())
        if missing:
            raise ValueError(f"{path} lacks columns: {', '.join(sorted(missing))}")
        return list(rows)


def validate_key(row, pools, assets):
    if row["pool"] not in pools or row["asset"] not in assets:
        raise ValueError(f"Unknown fixed-panel key: {row['pool']!r}, {row['asset']!r}")
    return iso(row["date"]), row["pool"], row["asset"]


def daily_levels(config, posts, coverage, *, classifier=classify, accepted_callback=None):
    pools, assets, settings = options(config)
    complete = {}
    for r in coverage:
        key = validate_key(r, pools, assets)
        if key in complete or str(r["complete"]) not in ("0", "1"):
            raise ValueError(f"Duplicate or invalid coverage at {key}")
        complete[key] = str(r["complete"]) == "1"
    if not complete:
        raise ValueError("Supply a coverage ledger to define the observation window")
    start, end = min(k[0] for k in complete), max(k[0] for k in complete)
    by_day = defaultdict(list)
    for r in posts:
        d, pool, asset = validate_key(r, pools, assets)
        if not start <= d <= end:
            raise ValueError("Post date outside the coverage ledger window")
        if not r["post_id"].strip() or not r["author_key"].strip():
            raise ValueError("post_id and pseudonymous author_key must be nonempty")
        if r.get("available_date"):
            iso(r["available_date"])
        by_day[d, asset].append(r)
    # Appearance in an earlier period wins, even if later data are appended.
    seen_ids = defaultdict(set)
    priority = {name: i for i, name in enumerate(pools)}
    d = start
    while d <= end:
        for asset, market in assets.items():
            stats = {pool: Counter() for pool in pools}
            seen_authors = {pool: set() for pool in pools}
            copies = Copies()
            daily = sorted(by_day[d, asset], key=lambda r: (priority[r["pool"]], r["post_id"], r["text"], r["author_key"]))
            for r in daily:
                pool = r["pool"]
                n = stats[pool]
                n["received"] += 1
                if r.get("available_date") and iso(r["available_date"]) > d:
                    n["late"] += 1
                    continue
                if r["post_id"] in seen_ids[asset]:
                    n["duplicate"] += 1
                    continue
                seen_ids[asset].add(r["post_id"])
                if copies.repeated(r["text"]):
                    n["duplicate"] += 1
                    continue
                kind = classifier(r["text"], asset)
                if kind not in ELIGIBLE:
                    n[kind] += 1
                    continue
                if r["author_key"] in seen_authors[pool]:
                    n["author_cap"] += 1
                    continue
                seen_authors[pool].add(r["author_key"])
                n[kind] += 1
                n["eligible"] += 1
                if accepted_callback is not None:
                    accepted_callback(r, kind)
            enough = True
            total = Counter()
            level = 0.0
            for pool, weight in pools.items():
                n = stats[pool]
                n["complete"] = int(complete.get((d, pool, asset), False))
                enough &= bool(n["complete"] and n["eligible"] >= settings["min_authors"])
                if n["eligible"]:
                    level += weight*n["novice"]/n["eligible"]
                total.update(n)
            yield {"date": d.isoformat(), "asset": asset, "market": market, "purity": level if enough else None,
                   "novice": total["novice"], "eligible": total["eligible"], "received": total["received"],
                   "pool_audit": json.dumps(stats, ensure_ascii=False, separators=(",", ":"))}
        d += DAY


def compute(config, posts, coverage, *, classifier=classify, accepted_callback=None):
    _, _, cfg = options(config)
    lag = cfg["slope_days"]
    values, slopes, last_high = defaultdict(dict), defaultdict(dict), {}
    for row in daily_levels(config, posts, coverage, classifier=classifier, accepted_callback=accepted_callback):
        day = iso(row["date"])
        asset = row["asset"]
        purity = row["purity"]
        history = values[asset]
        history[day] = purity
        span = [history.get(day - i*DAY) for i in range(2*lag)]
        slope = None
        if all(x is not None for x in span):
            slope = (sum(span[:lag]) - sum(span[lag:]))/lag
        past = [slopes[asset].get(day-i*DAY) for i in range(1, cfg["baseline_days"]+1)]
        base = [x for x in past if x is not None]
        slopes[asset][day] = slope
        row.update(slope=slope, baseline_n=len(base), baseline_median=None, robust_z=None, spike=None)
        if purity is None:
            state = "insufficient_coverage"
            last_high.pop(asset, None)
        elif slope is None or len(base) < cfg["min_baseline"]:
            state = "insufficient_history"
            last_high.pop(asset, None)
        else:
            center = median(base)
            scale = max(cfg["noise_floor"], 1.4826 * median(abs(x-center) for x in base))
            z = (slope-center)/scale
            high = slope >= cfg["min_jump"] and z >= cfg["z_threshold"]
            previous = last_high.get(asset)
            if high and previous is None:
                state = "unconfirmed_high"
            elif high and not previous:
                row["spike"], state = 1, "spike"
            elif high:
                row["spike"], state = 0, "elevated"
            else:
                row["spike"], state = 0, "quiet"
            last_high[asset] = high
            row.update(baseline_median=center, robust_z=z)
        row["signal_state"] = state
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "posts", "coverage", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    posts, cover = read_csv(args.posts, POST_FIELDS), read_csv(args.coverage, COVER_FIELDS)
    results = list(compute(config, posts, cover))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()
