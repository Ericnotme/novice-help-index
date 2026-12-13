"""Fetch, validate and fingerprint the fixed v3 historical proxy quote sample.

Use a fresh ignored directory, e.g. --out private/v3/quotes. The CLI saves
no response bodies. The optional --expected-sha256 pins the normalized CSV,
since Tencent also includes a live quote in the payload and can revise history.
"""
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
COLD = ROOT / "website/novice-help-index/cold-check.zip"
ASSETS = ("513100", "518880", "515880", "512480", "510300")
START = date(2026, 5, 1)
END = date(2026, 12, 11)
EXCHANGE = "https://www.sse.com.cn/disclosure/dealinstruc/closed/c/c_20251222_10802510.shtml"
ENDPOINT = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get"
# Weekday holidays in this exact span, from the SSE's 2026 closure notice.
HOLIDAYS = set("0501 0504 0505 0619 0925 1001 1002 1005 1006 1007".split())
DAYS = tuple(d.isoformat() for i in range((END - START).days + 1)
             if (d := START + timedelta(days=i)).weekday() < 5
             and d.strftime("%m%d") not in HOLIDAYS)
FIELDS = ("open", "close", "high", "low", "volume")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parse_bars(raw, code, key):
    payload = json.loads(raw)
    if payload["code"] != 0:
        raise ValueError(f"{code}: supplier error {payload['code']}")
    symbol = "sh" + code
    data = payload["data"][symbol]
    if data["qt"][symbol][2] != code:
        raise ValueError("Unexpected ETF code")
    bars = {}
    for r in data[key]:
        day = r[0]
        if day in bars:
            raise ValueError(f"{symbol}: duplicate {day}")
        values = tuple(Decimal(str(v)) for v in r[1:6])
        opening, closing, high, low, _ = values
        if (any(not v.is_finite() or v <= 0 for v in values)
                or low > min(opening, closing) or high < max(opening, closing)):
            raise ValueError(f"{symbol}: invalid daily bar {day}")
        bars[day] = values
    if tuple(bars) != DAYS:
        raise ValueError(f"{symbol}: missing, extra or unordered sessions {set(bars) ^ set(DAYS)}")
    return bars


def download(code, adj):
    url = f"{ENDPOINT}?param=sh{code},day,{START},{END},480,{adj}"
    for retry in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "financial-research/1.0"}),
                         timeout=40) as response:
                raw = response.read()
            break
        except OSError:
            if retry == 2:
                raise
            time.sleep(2 ** retry)
    key = adj + "day"
    bars = parse_bars(raw, code, key)
    normalized = [[d, *map(str, row)] for d, row in bars.items()]
    return bars, {
        "source": url, "field": key, "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "response_sha256": digest(raw),
        "ohlcv_sha256": digest(json.dumps(normalized, separators=(",", ":")).encode()),
    }


def fetch(code):
    adjusted, adj_meta = download(code, "qfq")
    original, raw_meta = download(code, "")
    different = [d for d in DAYS if adjusted[d] != original[d]]
    counts = {k: sum(adjusted[d][i] != original[d][i] for d in DAYS)
              for i, k in enumerate(FIELDS)}
    if counts["volume"]:
        raise ValueError(f"{code}: adjusted and unadjusted volumes diverge")
    return code, adjusted, {
        "adjusted": adj_meta, "unadjusted": raw_meta, "field_mismatch_counts": counts,
        "differing_dates": different, "bars": len(adjusted),
        "differences_since_2026_08_04": sum(d >= "2026-08-04" for d in different),
    }


def cold_check(series):
    with zipfile.ZipFile(COLD) as archive:
        prior = archive.read("prices.csv")
    expected = {(c, d) for c in ASSETS[:-1] for d in DAYS if "2026-08-04" <= d <= "2026-12-09"}
    for r in csv.DictReader(io.StringIO(prior.decode("utf-8-sig"))):
        code, day = r["code"], r["day"]
        if ((code, day) not in expected or
                series[code][day][:2] != (Decimal(r["open"]), Decimal(r["close"]))):
            raise ValueError(f"{code} {day}: unexpected or revised cold-check bar")
        expected.remove((code, day))
    if expected:
        raise ValueError(f"Incomplete cold-check reference with {len(expected)} missing bars")
    return {"path": str(COLD.relative_to(ROOT)), "member": "prices.csv",
            "sha256": digest(prior), "matched_open_close_pairs": len(prior.splitlines()) - 1}


def run(out, expected_sha256=None):
    out = out.resolve()
    if out == ROOT or (ROOT in out.parents and (ROOT / "private") not in out.parents):
        raise ValueError("Within the project, use an ignored subdirectory of private/")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use a new empty directory for each quote snapshot")
    series, sources = {}, {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for code, bars, meta in pool.map(fetch, ASSETS):
            series[code] = bars
            sources[code + ".SH"] = meta
    prior = cold_check(series)
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("date", "asset", "open", "close", "volume"))
    for d in DAYS:
        for code in ASSETS:
            op, cl, _, _, vol = series[code][d]
            writer.writerow((d, code + ".SH", op, cl, vol))
    csv_bytes = stream.getvalue().encode()
    sha = digest(csv_bytes)
    if expected_sha256 and expected_sha256.lower() != sha:
        raise ValueError(f"Revised prices.csv, received {sha}")
    manifest = {
        "kind": "v3_exploratory_quotes", "point_in_time_verified": False,
        "timezone": "Asia/Shanghai", "currency": "CNY",
        "calendar": EXCHANGE, "calendar_sessions": len(DAYS), "missing_sessions": 0,
        "first": DAYS[0], "last": DAYS[-1], "rows": len(ASSETS) * len(DAYS),
        "prices_sha256": sha, "cold_check": prior, "series": sources,
        "method": "Tencent qfqday open and close, matching native day volume. No filling.",
        "limits": [
            "Retrospective adjustments or provider revisions are possible. Dividends and splits "
            "have not been individually reconciled. No separate cash dividends added.",
            "SSE scheduled sessions checked. Daily bars and positive volume do not ensure "
            "execution at opening prices or rule out intraday halts.",
            "A complete date grid does not verify historic quote publication time.",
        ],
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "prices.csv").open("xb") as f:
        f.write(csv_bytes)
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")
    print(f"{manifest['rows']} validated prices, SHA-256 {sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    run(args.out, args.expected_sha256)
