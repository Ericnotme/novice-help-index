"""Rebuild historical SPY / IVV share-flow estimates from issuer workbooks.

Only the SPY parser needs openpyxl (3.1.5). The sliced dates are checked against
the SHA256 of the 3,417 S&P sessions in the frozen v3 Money experiment.
Use python experiments/v4_us_flows.py --out private/flow-us
"""
import argparse
import csv
from datetime import datetime, timezone
from decimal import Decimal
from hashlib import sha256
from io import BytesIO, StringIO
import json
from pathlib import Path
from urllib.request import Request, urlopen
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
URL = {
    "SPY": "https://www.ssga.com/library-content/products/fund-data/etfs/us/navhist-us-en-spy.xlsx",
    "IVV": ("https://www.blackrock.com/varnish-api/blk-one01-product-data/product-data/api/v1/"
            "get-fund-document?appType=PRODUCT_PAGE&appSubType=ISHARES&targetSite=us-ishares"
            "&locale=en_US&portfolioId=239726&component=fundDownload&userType=individual"),
}
WARMUP, END = "2010-09-30", "2024-04-30"
CALENDAR_SHA = "25e46f6e251deb6b7ab3c99598e8b794c9dd8a1e4dfb770d1468591c4c81e350"
EXTRA_DAYS = {"SPY": {"2012-10-29", "2012-10-30", "2014-04-18"},
              "IVV": {"2024-03-29", "2024-03-31"}}


def digest(raw):
    return sha256(raw).hexdigest()


def spy_rows(raw):
    import openpyxl
    book = openpyxl.load_workbook(BytesIO(raw), read_only=True, data_only=True)
    try:
        rows = book["navhist"].iter_rows(values_only=True, max_col=4)
        next(rows)
        if next(rows)[1] != "SPY":
            raise ValueError("Wrong SPY product")
        next(rows)
        if next(rows) != ("Date", "NAV", "Shares Outstanding", "Total Net Assets"):
            raise ValueError("Unexpected State Street columns")
        for d, nav, shares, net in rows:
            if nav is not None and shares is not None:
                yield datetime.strptime(d, "%d-%b-%Y").date().isoformat(), shares, nav, net
    finally:
        book.close()


def ivv_rows(raw):
    # The unrelated Holdings sheet contains unescaped ampersands. Parse only
    # the issuer's Historical XML worksheet, never the workbook as executable code.
    if b'iShares Core S&P 500 ETF' not in raw and b'iShares Core S&amp;P 500 ETF' not in raw:
        raise ValueError("Wrong IVV product")
    tag = b'<ss:Worksheet ss:Name="Historical">'
    if raw.count(tag) != 1:
        raise ValueError("IVV historical sheet absent or duplicated")
    data = raw.split(tag)[1].split(b"</ss:Worksheet>")[0]
    xml = ElementTree.fromstring(b'<doc xmlns:ss="urn:schemas-microsoft-com:office:spreadsheet">'
                                 + data + b"</doc>")
    table = ([c.text for c in row.findall(".//{*}Data")] for row in xml.findall(".//{*}Row"))
    if next(table) != ["As Of", "NAV per Share", "Ex-Dividends", "Shares Outstanding"]:
        raise ValueError("Unexpected BlackRock columns")
    for d, nav, _, shares in table:
        yield datetime.strptime(d, "%b %d, %Y").date().isoformat(), shares, nav, None


def normalise(asset, entries):
    bars, excluded, invalid = {}, [], []
    for d, count, price, net in entries:
        if not WARMUP <= d <= END:
            continue
        if d in EXTRA_DAYS[asset]:
            excluded.append(d)
            continue
        if d in bars:
            raise ValueError("Duplicate issuer date " + d)
        shares, nav = map(lambda v: Decimal(str(v)), (count, price))
        if (not shares.is_finite() or not nav.is_finite() or shares <= 0 or nav <= 0
                or shares != int(shares)):
            raise ValueError("Bad shares/NAV on " + d)
        if net is not None and abs(shares * nav / Decimal(str(net)) - 1) > Decimal("0.0001"):
            # Never infer shares by silently replacing a contradicted source value.
            invalid.append(d)
            shares = None
        bars[d] = shares, nav
    return bars, sorted(excluded), sorted(invalid)


def flow_rows(asset, bars):
    prev = None
    for d in sorted(bars):
        shares, nav = bars[d]
        flow, rate = "", ""
        if shares is not None and prev is not None:
            delta = shares - prev
            if delta % 50000 != 0 or abs(delta / prev) > Decimal("0.2"):
                raise ValueError("Review creation-unit change or possible split on " + d)
            flow = format(delta * nav, ".6f")
            rate = format(delta / prev, ".15f")
        if d > WARMUP:
            yield [d, asset, int(shares) if shares is not None else "", format(nav, ".6f"), flow, rate]
        prev = shares


def build(raw_by_asset):
    data, sources = [], {}
    for asset, parse in (("SPY", spy_rows), ("IVV", ivv_rows)):
        raw = raw_by_asset[asset]
        bars, excluded, invalid = normalise(asset, parse(raw))
        days = sorted(bars)
        if not days or days[0] != WARMUP or digest("\n".join(days[1:]).encode()) != CALENDAR_SHA:
            raise ValueError("Wrong calendar for " + asset)
        rows = list(flow_rows(asset, bars))
        data.extend(rows)
        sources[asset] = dict(url=URL[asset], response_sha256=digest(raw),
                              outside_market_sessions=excluded, inconsistent_aum=invalid,
                              missing_flows=[r[0] for r in rows if r[4] == ""],
                              n_sessions=len(rows), positive_flows=sum(float(r[4] or 0) > 0 for r in rows))
    stream = StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["date", "asset", "shares", "nav", "flow_usd", "flow_rate"])
    writer.writerows(sorted(data))
    payload = stream.getvalue().encode()
    manifest = dict(sources=sources, csv_sha256=digest(payload), calendar_sha256=CALENDAR_SHA,
                    computed_utc=datetime.now(timezone.utc).isoformat(),
                    first="2010-10-01", last=END, point_in_time_verified=False,
                    interpretation="Change in issuer shares times same-day NAV in USD. "
                    "Rate is change divided by previous session shares. "
                    "Non-session changes accrue to the next observed session. "
                    "In-kind ETF creations are included. Not investor cash receipts or order timing. "
                    "As-of dates do not certify availability; lag when forecasting.")
    return payload, manifest


def save(out, payload, manifest, expected=None):
    out = out.resolve()
    if out == ROOT or (ROOT in out.parents and ROOT / "private" not in out.parents):
        raise ValueError("Use a folder in private/")
    if expected and digest(payload) != expected:
        raise ValueError("Source changed, inspect revisions. New digest " + digest(payload))
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("flows.csv", "manifest.json")):
        raise FileExistsError("Use a new private folder")
    (out / "flows.csv").write_bytes(payload)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


def download():
    raw = {}
    for asset, url in URL.items():
        with urlopen(Request(url, headers={"User-Agent": "financial-research/1.0"}), timeout=75) as f:
            raw[asset] = f.read()
    return raw


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-sha256")
    args = parser.parse_args()
    save(args.out, *build(download()), expected=args.expected_sha256)
