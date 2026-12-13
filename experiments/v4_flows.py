"""Collect SSE post-clearing ETF units and Eastmoney unit NAV, without backfilling.

Run from the project root with python -m experiments.v4_flows --out private/flow-cn.
The private cache can be reused with --cache. Neither official feed provides a
verifiable first-release timestamp for every historical observation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

if __package__:
    from .v3_quotes import DAYS, EXCHANGE
else:
    from v3_quotes import DAYS, EXCHANGE

ROOT = Path(__file__).resolve().parents[1]
CN = ZoneInfo("Asia/Shanghai")
CODES = ("513100", "518880", "515880", "512480")
SESSIONS = tuple(d for d in DAYS if "2026-06-30" <= d <= "2026-12-11")
SSE = "https://www.sse.com.cn/market/funddata/volumn/etfvolumn/"
QUERY = "COMMON_SSE_ZQPZ_ETFZL_XXPL_ETFGM_SEARCH_L"
DAILY = f"https://query.sse.com.cn/commonQuery.do?isPagination=false&sqlId={QUERY}&STAT_DATE={{}}"
HISTORY = "https://fund.eastmoney.com/pingzhongdata/{}.js"
# Registration and following ex dates. Never infer a creation from a split.
SPLITS = {"512480": ("2026-07-02", "2026-07-03"), "515880": ("2026-07-03", "2026-07-06")}
# The overseas fund had not published this NAV on the Sunday retrieval date.
# A later rerun must not silently add it to a previously scored snapshot.
UNAVAILABLE = {("513100", "2026-12-11")}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def positive(value):
    x = Decimal(str(value))
    if not x.is_finite() or x <= 0:
        raise ValueError("Expected a positive finite value")
    return x


def cleared(raw, day):
    doc = json.loads(raw)
    if doc.get("actionErrors") or doc.get("fieldErrors") or not doc.get("result"):
        raise ValueError(f"Missing SSE results on {day}")
    result = {}
    for row in doc["result"]:
        if row["STAT_DATE"] != day:
            raise ValueError(f"SSE date mismatch on {day}")
        code = row["SEC_CODE"]
        if code not in CODES:
            continue
        units = positive(row["TOT_VOL"]) * 10000
        if units != int(units) or code in result:
            raise ValueError(f"Duplicate or fractional units: {code} {day}")
        result[code] = int(units)
    if set(result) != set(CODES):
        raise ValueError(f"Incomplete ETF universe on {day}")
    return result


def nav_history(raw, code, sessions=SESSIONS):
    # Parse the two JSON literals only. Never execute the provider's JavaScript.
    src = raw.decode("utf-8-sig")
    decoder = json.JSONDecoder(parse_float=Decimal)
    def literal(name):
        m = re.search(r"\bvar\s+" + name + r"\s*=\s*", src)
        if m is None:
            raise ValueError(f"Missing {name} for {code}")
        return decoder.raw_decode(src, m.end())[0]
    if literal("fS_code") != code:
        raise ValueError("Wrong NAV instrument")
    nav = {}
    marks = []
    for row in literal("Data_netWorthTrend"):
        d = datetime.fromtimestamp(row["x"]/1000, CN).date().isoformat()
        if d not in sessions or (code, d) in UNAVAILABLE:
            continue
        if d in nav:
            raise ValueError(f"Duplicate unit NAV: {code} {d}")
        nav[d] = positive(row["y"])
        if row.get("unitMoney"):
            if "拆分" not in row["unitMoney"]:
                raise ValueError(f"Unreviewed fund action: {code} {d}")
            marks.append(d)
    expected_marks = [ds[0] for c, ds in SPLITS.items() if c == code and ds[0] in sessions]
    if marks != expected_marks:
        raise ValueError(f"Unexpected split schedule for {code}: {marks}")
    if set(sessions) - set(nav) != {d for c, d in UNAVAILABLE if c == code and d in sessions}:
        raise ValueError(f"Missing unit NAV for {code}")
    return nav


def net_flow(code, day, prior_shares, shares, nav):
    """RMB NAV-equivalent creations and relative units, not investor cash orders."""
    if day in SPLITS.get(code, ()) or prior_shares is None or nav is None:
        return None, None
    delta = shares - prior_shares
    rate = Decimal(delta) / positive(prior_shares)
    if abs(rate) > Decimal("0.40"):
        raise ValueError(f"Unexpected units jump: {code} {day}")
    return delta * positive(nav), rate


def get_url(job):
    url, cache_file, is_sse = job
    if cache_file.is_file():
        raw = cache_file.read_bytes()
    else:
        headers = {"Referer": SSE} if is_sse else {}
        for attempt in range(4):
            try:
                with urlopen(Request(url, headers=headers), timeout=40) as response:
                    raw = response.read()
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
        if is_sse:
            cleared(raw, cache_file.stem)
        else:
            nav_history(raw, cache_file.name[:6])
        cache_file.write_bytes(raw)
        time.sleep(1)
    return raw, {"url":url, "sha256":digest(raw),
                 "cached_at_utc":datetime.fromtimestamp(cache_file.stat().st_mtime, timezone.utc).isoformat()}


def private(path):
    path = path.resolve()
    if path == ROOT or (ROOT in path.parents and path.relative_to(ROOT).parts[0] != "private"):
        raise ValueError("Use a private/ directory inside the project")
    return path


def run(out, cache=None, expected=None):
    out = private(out)
    cache = private(cache or out / "raw")
    if any((out / f).exists() for f in ("flows.csv", "manifest.json")):
        raise FileExistsError("Use a new output directory")
    cache.mkdir(parents=True, exist_ok=True)
    sources = [(HISTORY.format(c), cache / f"{c}-nav.js", False) for c in CODES]
    sources += [(DAILY.format(d), cache / f"{d}.json", True) for d in SESSIONS]
    with ThreadPoolExecutor(4) as pool:
        packages = list(pool.map(get_url, sources))
    nav = {c: nav_history(raw, c) for c, (raw, _) in zip(CODES, packages)}
    shares = {d: cleared(raw, d) for d, (raw, _) in zip(SESSIONS, packages[len(CODES):])}
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(["date", "asset", "shares", "nav"])
    counts = {c: Counter() for c in CODES}
    jumps = {c: [] for c in CODES}
    for i, d in enumerate(SESSIONS):
        for c in CODES:
            units = shares[d][c]
            v = nav[c].get(d)
            w.writerow([d, c + ".SH", units, f"{v:.4f}" if v is not None else ""])
            if v is not None and Decimal(f"{v:.4f}") != v:
                raise ValueError("NAV has more than four decimal places")
            prev = shares[SESSIONS[i-1]][c] if i else None
            if prev and abs(units/prev-1) > .40:
                jumps[c].append(d)
            flow, rate = net_flow(c, d, prev, units, v)
            if flow is None:
                counts[c]["excluded"] += 1
            else:
                counts[c]["positive" if rate > 0 else "negative" if rate < 0 else "flat"] += 1
    for c, dates in SPLITS.items():
        if len(jumps[c]) != 1 or jumps[c][0] not in dates:
            raise ValueError(f"Unexpected split / share change alignment: {c}")
    data = stream.getvalue().encode()
    if expected is not None and digest(data) != expected:
        raise ValueError(f"Historical source changed, observed digest {digest(data)}")
    audit = dict(dataset="Chinese ETF primary-market net creations proxy",
                 first=SESSIONS[0], last=SESSIONS[-1], sessions=len(SESSIONS),
                 rows=len(SESSIONS)*len(CODES), csv_sha256=digest(data),
                 exchange_calendar=EXCHANGE, share_definition=SSE, shares="SSE TOT_VOL times 10,000 fund units",
                 nav="Eastmoney Data_netWorthTrend.y, CNY per unit, NAV date Asia/Shanghai",
                 known_missing_nav=sorted(UNAVAILABLE), omitted_split_days=SPLITS,
                 split_checks={c:f"https://fundf10.eastmoney.com/fhsp_{c}.html" for c in SPLITS},
                 observed_large_jumps=jumps, flow_counts=counts, point_in_time_verified=False,
                 timing="Use the clearing date only for contemporaneous association. Historical first-release "
                        "times unavailable, impose a lag for prediction. No NAV forward-fill.",
                 interpretation="NAV times change in cleared shares estimates net creation value, including "
                                "in-kind transfers. It is not secondary-market order imbalance or retail flow.",
                 sources=[m for _,m in packages])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "flows.csv").open("xb") as fp:
        fp.write(data)
    with (out / "manifest.json").open("x") as fp:
        fp.write(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k:v for k,v in audit.items() if k != "sources"}, ensure_ascii=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cache", type=Path)
    cli.add_argument("--expected-sha256")
    a = cli.parse_args()
    run(a.out, a.cache, a.expected_sha256)
