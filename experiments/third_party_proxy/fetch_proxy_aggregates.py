"""Read only a published aggregate history snapshot; do not retain/post raw response.
Data file also embeds selected example text/links; intentionally discard all non-numeric
content before writing. Use only as exploratory proxy, never mark as v2/PIT eligible.
"""
from urllib.request import urlopen, Request
from datetime import datetime, timezone
from pathlib import Path
import csv,json,hashlib,argparse
SOURCE='https://sh.gjol.vip/mom/data/history.json'
MAX_SOURCE_DATE='2026-12-09'
SECTORS=('nasdaq','gold','cpo','semiconductor')
KEYS=['total_posts','valid_posts','spam_posts','newbie_posts','pure_newbie','newbie_ratio',
      'avg_newbie_score','avg_sentiment','purity_signal','activity','mom_buy_index',
      'mom_sell_index','buy_sell_ratio','buy_count','sell_count']
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-aggregate-sha', help='fail if recreated numeric snapshot differs from known digest')
    args=parser.parse_args()
    raw=urlopen(Request(SOURCE,headers={'User-Agent':'financial-research/1.0'}),timeout=30).read()
    h=hashlib.sha256(raw).hexdigest()
    records=json.loads(raw)['records']
    del raw
    numeric=[]
    for r in records:
        for sec,s in r['sectors'].items():
            if sec not in SECTORS:continue
            date=r['date']; datetime.fromisoformat(date)
            if date>MAX_SOURCE_DATE: continue
            timestamp=r.get('timestamp','')
            if timestamp: datetime.fromisoformat(timestamp)
            details=s.get('details',{})
            if not isinstance(s.get('index'),(int,float)):continue
            out={k:details.get(k,'') if isinstance(details.get(k),(float,int)) else '' for k in KEYS}
            numeric.append(dict(date=date,timestamp=timestamp,sector=sec,index=s['index'],**out))
    del records
    filename=Path('mom_public_aggregates.csv')
    with filename.open('w',newline='') as f:
        w=csv.DictWriter(f,['date','timestamp','sector','index']+KEYS)
        w.writeheader();w.writerows(numeric)
    digest=hashlib.sha256(filename.read_bytes()).hexdigest()
    metadata=dict(source=SOURCE,snapshot_sha256=h,aggregate_sha256=digest,
                  cutoff_date=MAX_SOURCE_DATE,
                  retrieved_at_utc=datetime.now(timezone.utc).isoformat(),latest_date=max(r['date'] for r in numeric),
                  aggregate_rows=len(numeric),notes='Only numeric aggregate fields retained; response not persisted; historical records are mutable and PIT not verified. Exploratory proxy only.')
    Path('mom_snapshot_meta.json').write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))
    if args.expected_aggregate_sha and digest!=args.expected_aggregate_sha.lower():
        raise SystemExit('Aggregate snapshot changed: do not present this as exact replication.')
if __name__=='__main__':main()
