"""Fetch five public daily ETF series; no credentials or private endpoints; local output only."""
from datetime import datetime, timezone
from urllib.request import urlopen, Request
from urllib.parse import urlencode
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,csv,hashlib,argparse
from zoneinfo import ZoneInfo

MAX_PRICE_DATE='2026-12-08'
SYMBOLS={"nasdaq":"159941.SZ","gold":"518880.SS","cpo":"515880.SS","semiconductor":"512480.SS","market":"510300.SS"}

def get(pair):
    sector, symbol=pair
    start=datetime(2026,4,1,tzinfo=timezone.utc)
    end=datetime(2026,12,10,tzinfo=timezone.utc)
    params={'period1':int(start.timestamp()),'period2':int(end.timestamp()),'interval':'1d','includeAdjustedClose':'true','events':'div,splits'}
    url=f'https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?'+urlencode(params)
    raw=urlopen(Request(url,headers={'User-Agent':'financial-research/1.0'}),timeout=25).read()
    data=json.loads(raw)['chart']['result'][0]
    meta=data['meta']
    if meta['currency']!='CNY' or meta['exchangeTimezoneName']!='Asia/Shanghai' or meta['symbol']!=symbol:
        raise ValueError(f'wrong instrument metadata {sector}')
    q=data['indicators']['quote'][0]
    a=data['indicators']['adjclose'][0]['adjclose']
    out=[]
    for i,t in enumerate(data['timestamp']):
        dt=datetime.fromtimestamp(t,ZoneInfo('Asia/Shanghai')).date().isoformat()
        if dt>MAX_PRICE_DATE:continue
        if any(z is None for z in (q['open'][i],q['close'][i],q['volume'][i],a[i])): continue
        # Adjust open and close with same daily ratio. Future splits/dividends do not affect
        # past intra-window relative returns if factors multiply every past price equally.
        scale=a[i]/q['close'][i]
        out.append({'sector':sector,'symbol':symbol,'date':dt,'open':q['open'][i],'close':q['close'][i],
                    'adjusted_open':q['open'][i]*scale,'adjusted_close':a[i],'volume':q['volume'][i]})
    return out,dict(symbol=symbol,source_url=url,sha256=hashlib.sha256(raw).hexdigest(),rows=len(out),first=out[0]['date'],last=out[-1]['date'],retrieved_at=datetime.now(timezone.utc).isoformat(),events=data.get('events',{}))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-price-sha', help='fail if recreated private CSV differs from snapshot digest')
    args=parser.parse_args()
    out=[]; meta={}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for rows,m in ex.map(get,SYMBOLS.items()):
            out.extend(rows); meta[m['symbol']]=m
            print(m['symbol'],len(rows), rows[0]['date'],rows[-1]['date'])
    with open('proxy_prices.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
    digest=hashlib.sha256(Path('proxy_prices.csv').read_bytes()).hexdigest()
    Path('price_snapshot_meta.json').write_text(json.dumps({'cutoff_date':MAX_PRICE_DATE,'private_csv_sha256':digest,'series':meta},indent=2))
    if args.expected_price_sha and digest!=args.expected_price_sha.lower():
        raise SystemExit('Price snapshot changed: do not present this as exact replication.')
if __name__=='__main__': main()
